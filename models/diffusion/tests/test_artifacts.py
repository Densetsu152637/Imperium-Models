"""Exercise artifact preflight using synthetic local metadata and tensor headers."""

import json
import tempfile
import unittest
from pathlib import Path

from imperium_diffusion.artifacts import validate_artifact
from imperium_diffusion.contract import DiffusionError, ModelSpec


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _weights(path: Path, tensor_name: str = "weight") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(
        {tensor_name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))


class ArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "operator-private-model"
        self.index = {
            "_class_name": "StableDiffusionPipeline",
            "scheduler": ["diffusers", "EulerDiscreteScheduler"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "safety_checker": [None, None],
            "feature_extractor": [None, None],
        }
        self._write_index()
        _json(
            self.model / "scheduler" / "scheduler_config.json",
            {"_class_name": "EulerDiscreteScheduler"},
        )
        _json(self.model / "tokenizer" / "vocab.json", {"token": 0})
        (self.model / "tokenizer" / "merges.txt").write_text(
            "#version: 0.2\n", encoding="utf-8"
        )
        self._component("unet", "diffusion_pytorch_model.safetensors")
        self._component("vae", "diffusion_pytorch_model.safetensors")
        self._component("text_encoder", "model.safetensors")

    def _component(self, name: str, weights: str) -> None:
        _json(self.model / name / "config.json", {})
        _weights(self.model / name / weights)

    def _write_index(self) -> None:
        _json(self.model / "model_index.json", self.index)

    def _reject(self, code: str, spec: ModelSpec | None = None) -> None:
        with self.assertRaises(DiffusionError) as raised:
            validate_artifact(spec or ModelSpec("local", self.model, "sd"))
        self.assertEqual(raised.exception.code, code)
        self.assertNotIn(str(self.root), raised.exception.message)
        self.assertNotIn(self.model.name, raised.exception.message)

    def test_stock_sd_directory(self) -> None:
        validate_artifact(ModelSpec("local", self.model, "sd"))

    def _fp16_weights(self) -> None:
        for component, stem in {
            "unet": "diffusion_pytorch_model",
            "vae": "diffusion_pytorch_model",
            "text_encoder": "model",
        }.items():
            weights = self.model / component / f"{stem}.safetensors"
            weights.rename(weights.with_name(f"{stem}.fp16.safetensors"))

    def test_explicit_fp16_validates_a_variant_only_directory(self) -> None:
        self._fp16_weights()
        validate_artifact(ModelSpec("local", self.model, "sd", variant="fp16"))

    def test_explicit_fp16_requires_variant_for_each_weighted_component(self) -> None:
        self._fp16_weights()
        encoder = self.model / "text_encoder" / "model.fp16.safetensors"
        encoder.rename(encoder.with_name("model.safetensors"))
        self._reject(
            "artifact_variant_missing",
            ModelSpec("local", self.model, "sd", variant="fp16"),
        )

    def test_explicit_fp16_checks_configured_safety_component(self) -> None:
        self._fp16_weights()
        self.index["safety_checker"] = [
            "stable_diffusion",
            "StableDiffusionSafetyChecker",
        ]
        self.index["feature_extractor"] = ["transformers", "CLIPImageProcessor"]
        self._write_index()
        _json(self.model / "feature_extractor" / "preprocessor_config.json", {})
        self._component("safety_checker", "model.safetensors")
        spec = ModelSpec("local", self.model, "sd", variant="fp16")
        self._reject("artifact_variant_missing", spec)
        _weights(self.model / "safety_checker" / "model.fp16.safetensors")
        validate_artifact(spec)

    def test_explicit_fp16_validates_diffusers_and_transformers_shards(self) -> None:
        self._fp16_weights()
        for component, stem in (
            ("unet", "diffusion_pytorch_model"),
            ("text_encoder", "model"),
        ):
            folder = self.model / component
            (folder / f"{stem}.fp16.safetensors").unlink()
            shard = f"{stem}.fp16-00001-of-00001.safetensors"
            _weights(folder / shard)
            _json(
                folder / f"{stem}.safetensors.index.fp16.json",
                {"metadata": {}, "weight_map": {"weight": shard}},
            )
        validate_artifact(ModelSpec("local", self.model, "sd", variant="fp16"))

    def test_explicit_fp16_index_cannot_reference_canonical_shard(self) -> None:
        self._fp16_weights()
        folder = self.model / "text_encoder"
        (folder / "model.fp16.safetensors").unlink()
        shard = "model-00001-of-00001.safetensors"
        _weights(folder / shard)
        _json(
            folder / "model.safetensors.index.fp16.json",
            {"metadata": {}, "weight_map": {"weight": shard}},
        )
        self._reject(
            "artifact_unsafe_weights",
            ModelSpec("local", self.model, "sd", variant="fp16"),
        )

    def test_legacy_fp16_indexes_are_rejected_in_dotted_paths(self) -> None:
        self._fp16_weights()
        dotted = self.root / "model.v1"
        self.model.rename(dotted)
        self.model = dotted
        folder = self.model / "unet"
        (folder / "diffusion_pytorch_model.fp16.safetensors").unlink()
        shard = "diffusion_pytorch_model-00001-of-00001.fp16.safetensors"
        _weights(folder / shard)
        spec = ModelSpec("local", self.model, "sd", variant="fp16")
        for filename in (
            "diffusion_pytorch_model.safetensors.fp16.index.json",
            "diffusion_pytorch_model.fp16.safetensors.index.json",
        ):
            with self.subTest(index=filename):
                index = folder / filename
                _json(index, {"metadata": {}, "weight_map": {"weight": shard}})
                self._reject("artifact_incompatible", spec)
                index.unlink()

    def test_escaped_legacy_lookup_rejects_standalone_fp16_weights(self) -> None:
        self._fp16_weights()
        nested = self.root / "outer.v1" / "inner.v2" / "model.v3"
        nested.parent.mkdir(parents=True)
        self.model.rename(nested)
        self.model = nested
        self._reject(
            "artifact_incompatible",
            ModelSpec("local", self.model, "sd", variant="fp16"),
        )

    def test_canonical_fp16_indexes_work_in_dotted_ancestor_paths(self) -> None:
        self._fp16_weights()
        nested = self.root / "outer.v1" / "inner.v2" / "model.v3"
        nested.parent.mkdir(parents=True)
        self.model.rename(nested)
        self.model = nested
        folder = self.model / "unet"
        (folder / "diffusion_pytorch_model.fp16.safetensors").unlink()
        shard = "diffusion_pytorch_model.fp16-00001-of-00001.safetensors"
        _weights(folder / shard)
        _json(
            folder / "diffusion_pytorch_model.safetensors.index.fp16.json",
            {"metadata": {}, "weight_map": {"weight": shard}},
        )
        _json(folder / "diffusion_pytorch_model.safetensors.fp16.index.json", {})
        vae = self.model / "vae"
        vae_shard = "diffusion_pytorch_model.fp16-00001-of-00001.safetensors"
        _weights(vae / vae_shard)
        _json(
            vae / "diffusion_pytorch_model.safetensors.index.fp16.json",
            {"metadata": {}, "weight_map": {"weight": vae_shard}},
        )
        validate_artifact(ModelSpec("local", self.model, "sd", variant="fp16"))

    def test_single_checkpoint_has_no_directory_variant(self) -> None:
        checkpoint = self.root / "checkpoint.safetensors"
        _weights(checkpoint)
        self._reject(
            "artifact_incompatible",
            ModelSpec("local", checkpoint, "sd", self.model, variant="fp16"),
        )

    def test_stock_sdxl_directory(self) -> None:
        self.index.pop("safety_checker")
        self.index.update(
            {
                "_class_name": "StableDiffusionXLPipeline",
                "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
                "tokenizer_2": ["transformers", "CLIPTokenizerFast"],
            }
        )
        self._write_index()
        self._component("text_encoder_2", "model.safetensors")
        _json(self.model / "tokenizer_2" / "tokenizer.json", {"version": "1.0"})
        validate_artifact(ModelSpec("local", self.model, "sdxl"))

    def test_family_mismatch_is_rejected(self) -> None:
        self._reject("artifact_incompatible", ModelSpec("local", self.model, "sdxl"))

    def test_custom_component_library_is_rejected(self) -> None:
        self.index["unet"] = ["local_custom_module", "UNet2DConditionModel"]
        self._write_index()
        self._reject("artifact_incompatible")

    def test_dynamic_configuration_override_is_rejected(self) -> None:
        _json(self.model / "text_encoder" / "config.json", {"auto_map": {}})
        self._reject("artifact_incompatible")

    def test_tokenizer_file_override_is_rejected(self) -> None:
        _json(
            self.model / "tokenizer" / "tokenizer_config.json",
            {"vocab_file": "outside-vocabulary.json"},
        )
        self._reject("artifact_incompatible")

    def test_required_local_file_is_rejected_when_absent(self) -> None:
        (self.model / "tokenizer" / "merges.txt").unlink()
        self._reject("artifact_missing")

    def test_legacy_weight_companion_is_rejected(self) -> None:
        (self.model / "text_encoder" / "pytorch_model.bin").write_bytes(b"legacy")
        self._reject("artifact_unsafe_weights")

    def test_suffix_alone_does_not_validate_weights(self) -> None:
        (self.model / "text_encoder" / "model.safetensors").write_bytes(b"invalid")
        self._reject("artifact_unsafe_weights")

    def test_truncated_weight_payload_is_rejected(self) -> None:
        path = self.model / "text_encoder" / "model.safetensors"
        contents = path.read_bytes()
        path.write_bytes(contents[:-1])
        self._reject("artifact_unsafe_weights")

    def test_indexed_safetensors_shards_are_validated(self) -> None:
        folder = self.model / "text_encoder"
        (folder / "model.safetensors").unlink()
        first = "model-00001-of-00002.safetensors"
        second = "model-00002-of-00002.safetensors"
        _json(
            folder / "model.safetensors.index.json",
            {"metadata": {}, "weight_map": {"first": first, "second": second}},
        )
        _weights(folder / first, "first")
        _weights(folder / second, "second")
        validate_artifact(ModelSpec("local", self.model, "sd"))
        _weights(folder / second, "wrong_name")
        self._reject("artifact_unsafe_weights")

    def test_shard_index_requires_object_metadata(self) -> None:
        folder = self.model / "unet"
        (folder / "diffusion_pytorch_model.safetensors").unlink()
        shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
        _weights(folder / shard)
        index = folder / "diffusion_pytorch_model.safetensors.index.json"
        for fields in ({}, {"metadata": None}, {"metadata": []}):
            with self.subTest(fields=fields):
                _json(index, {"weight_map": {"weight": shard}, **fields})
                self._reject("artifact_incompatible")

    def test_missing_weight_shard_is_rejected(self) -> None:
        folder = self.model / "text_encoder"
        (folder / "model.safetensors").unlink()
        _json(
            folder / "model.safetensors.index.json",
            {"metadata": {}, "weight_map": {"weight": "missing.safetensors"}},
        )
        self._reject("artifact_missing")

    def test_shard_name_must_name_a_local_component_file(self) -> None:
        folder = self.model / "text_encoder"
        (folder / "model.safetensors").unlink()
        _json(
            folder / "model.safetensors.index.json",
            {"metadata": {}, "weight_map": {"weight": "../other.safetensors"}},
        )
        self._reject("artifact_unsafe_weights")

    def test_single_checkpoint_uses_local_config_without_duplicate_weights(self) -> None:
        for path in self.model.rglob("*.safetensors"):
            path.unlink()
        checkpoint = self.root / "checkpoint.safetensors"
        _weights(checkpoint)
        validate_artifact(ModelSpec("local", checkpoint, "sd", self.model))

    def test_single_checkpoint_requires_local_config(self) -> None:
        checkpoint = self.root / "checkpoint.safetensors"
        _weights(checkpoint)
        self._reject("artifact_missing", ModelSpec("local", checkpoint, "sd"))

    def test_single_checkpoint_checks_configured_safety_component(self) -> None:
        checkpoint = self.root / "checkpoint.safetensors"
        _weights(checkpoint)
        spec = ModelSpec("local", checkpoint, "sd", self.model)
        self.index["safety_checker"] = [
            "stable_diffusion",
            "StableDiffusionSafetyChecker",
        ]
        self.index["feature_extractor"] = ["transformers", "CLIPImageProcessor"]
        self._write_index()
        _json(self.model / "feature_extractor" / "preprocessor_config.json", {})
        _json(self.model / "safety_checker" / "config.json", {})
        self._reject("artifact_missing", spec)
        _weights(self.model / "safety_checker" / "model.safetensors")
        validate_artifact(spec)
