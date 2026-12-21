"""Request normalization, input bounds, and public error tests."""

import unittest
from pathlib import Path

from imperium_diffusion.contract import DiffusionError, ModelSpec, Request, Settings, parse_request


class RequestContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = ModelSpec("local", Path("private-model"), "sd", Path("private-config"))
        self.settings = Settings((self.spec,))
        self.body = {"model": "local", "prompt": "glowing forest"}

    def test_model_variant_defaults_to_unqualified_weights(self) -> None:
        self.assertIsNone(self.spec.variant)
        spec = ModelSpec("local", Path("private-model"), "sd", variant="fp16")
        self.assertEqual(spec.variant, "fp16")

    def test_imperium_request_defaults(self) -> None:
        request = parse_request(self.body, self.settings)
        self.assertEqual(
            request, Request("local", "glowing forest", 1024, 1024, request.seed)
        )
        self.assertGreaterEqual(request.seed, 0)
        self.assertLess(request.seed, 2**63)

    def test_explicit_options_at_boundaries(self) -> None:
        body = self.body | {
            "size": "2048x512",
            "n": 1,
            "response_format": "b64_json",
            "steps": 100,
            "seed": 2**63 - 1,
            "guidance_scale": 30,
            "negative_prompt": "✨" * 4096,
        }
        request = parse_request(body, self.settings)
        self.assertEqual(
            request,
            Request("local", "glowing forest", 2048, 512, 2**63 - 1, 100, 30.0, "✨" * 4096),
        )

    def test_invalid_body_and_missing_required_fields(self) -> None:
        for body in ([], None, {}, {"model": "local"}, {"prompt": "glowing forest"}):
            with self.subTest(body=body), self.assertRaises(DiffusionError) as caught:
                parse_request(body, self.settings)
            self.assertEqual(caught.exception.status, 400)

    def test_invalid_fields_and_values(self) -> None:
        cases = {
            "extra": [1],
            "variant": ["fp16"],
            "model": [1, "", "\ud800"],
            "n": [True, 1.0, 2, None],
            "response_format": ["url", ["b64_json"], None],
            "size": ["64X64", "６４x64", "63x64", "65x64", "2056x64", "2048x2048"],
            "seed": [True, 1.0, -1, 2**63, None],
            "steps": [False, 1.0, 0, 101],
            "guidance_scale": [True, "7", -1, 31, float("inf"), float("nan"), 10**1000],
            "prompt": [42, "x" * 4097, "\ud800"],
            "negative_prompt": [None, "x" * 4097, "\udfff"],
        }
        for name, values in cases.items():
            for index, value in enumerate(values):
                with self.subTest(field=name, case=index):
                    with self.assertRaises(DiffusionError) as caught:
                        parse_request(self.body | {name: value}, self.settings)
                    self.assertEqual(caught.exception.status, 400)

    def test_configured_pixel_limit_applies_to_default_size(self) -> None:
        settings = Settings((self.spec,), max_pixels=4096)
        with self.assertRaises(DiffusionError):
            parse_request(self.body, settings)
        request = parse_request(self.body | {"size": "64x64"}, settings)
        self.assertEqual((request.width, request.height), (64, 64))

    def test_unknown_model_rejects_without_echoing_input(self) -> None:
        with self.assertRaises(DiffusionError) as caught:
            parse_request(self.body | {"model": "private-request-value"}, self.settings)
        error = caught.exception
        self.assertEqual((error.status, error.code), (404, "model_not_found"))
        self.assertNotIn("private-request-value", str(error))
        self.assertNotIn(self.body["prompt"], str(error))

    def test_repr_hides_model_paths_and_both_prompts(self) -> None:
        request = parse_request(self.body | {"negative_prompt": "private-negative"}, self.settings)
        self.assertNotIn("private-model", repr(self.settings))
        self.assertNotIn("private-config", repr(self.settings))
        self.assertNotIn(self.body["prompt"], repr(request))
        self.assertNotIn("private-negative", repr(request))
