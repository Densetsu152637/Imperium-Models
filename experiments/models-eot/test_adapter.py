"""Adapter placement, identity and rollback checks with a stand-in for PyTorch."""

import contextlib
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run
from identity import file_digests, parse_hashes, verify_identity
from placement import Placement, resolve_placement
from qwen3 import combined_sha256, open_qwen3, snapshot_sha256
from result import Err, Ok


REVISION = "a" * 40


class Tensor:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        return Tensor(self.values[key])

    @property
    def shape(self):
        return self.values.shape

    def copy_(self, other):
        self.values[...] = other.values

    def detach(self):
        return self

    def clone(self):
        return Tensor(self.values.copy())

    def cpu(self):
        return self

    def double(self):
        return Tensor(self.values.astype(np.float64))

    def numpy(self):
        return self.values

    def tolist(self):
        return self.values.tolist()


class Linear:
    def __init__(self, weight):
        self.weight = weight


class Model:
    def __init__(self, dtype):
        self.config = SimpleNamespace(model_type="qwen3")
        self.generation_config = SimpleNamespace(eos_token_id=[9, 10])
        self.head = Linear(Tensor(np.ones((12, 3), dtype=dtype)))
        self.device = "cpu"
        self.seen_rows = []
        self.failure = None

    def eval(self):
        return self

    def to(self, device):
        self.device = device

    def get_output_embeddings(self):
        return self.head

    def generate(self, input_ids, **settings):
        self.seen_rows.append(self.head.weight.values[8].copy())
        if self.failure:
            raise self.failure
        return Tensor(np.concatenate((input_ids.values, [[5, 9]]), axis=1))


class Tokenizer:
    def encode(self, text, add_special_tokens):
        return [8]

    def convert_ids_to_tokens(self, token):
        return "</think>"

    def apply_chat_template(self, messages, **settings):
        return {"input_ids": Tensor(np.array([[1, 2]]))}


def fake_modules(*, cuda_devices=0, bf16=True):
    """Return fake ``torch`` and ``transformers`` modules and the loaded models."""
    models = []

    def load_model(path, *, torch_dtype, **settings):
        models.append(Model(torch_dtype))
        return models[-1]

    cuda = SimpleNamespace(
        is_available=lambda: cuda_devices > 0, device_count=lambda: cuda_devices,
        is_bf16_supported=lambda: bf16,
    )
    torch = SimpleNamespace(
        float32=np.float32, float16=np.float16, bfloat16=np.float16, cuda=cuda,
        nn=SimpleNamespace(Linear=Linear, Parameter=lambda value, requires_grad: value),
        random=SimpleNamespace(fork_rng=lambda devices: contextlib.nullcontext()),
        inference_mode=contextlib.nullcontext, manual_seed=lambda seed: None,
        tensor=lambda values, device: Tensor(np.array(values)),
        as_tensor=Tensor, ones_like=lambda tensor: Tensor(np.ones_like(tensor.values)),
        equal=lambda a, b: np.array_equal(a.values, b.values),
    )
    transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, **s: Tokenizer()),
    )
    return {"torch": torch, "transformers": transformers}, models


class SnapshotCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / REVISION
        (self.snapshot / "nested").mkdir(parents=True)
        files = {"config.json": b"{}", "model.safetensors": b"weights", "nested/a": b"x"}
        for name, content in files.items():
            (self.snapshot / name).write_bytes(content)
        self.hashes = {n: hashlib.sha256(c).hexdigest() for n, c in files.items()}

    def load(self, **options):
        return open_qwen3(self.snapshot, REVISION, self.hashes, **options)


class PlacementTest(unittest.TestCase):
    def torch(self, **options):
        return fake_modules(**options)[0]["torch"]

    def test_cpu_is_float32_and_cuda_takes_the_chosen_half_precision(self):
        self.assertEqual(
            resolve_placement(self.torch(), "cpu", None), Ok(Placement("cpu", "float32"))
        )
        for dtype in ("float16", "bfloat16"):
            self.assertEqual(
                resolve_placement(self.torch(cuda_devices=1), "cuda", dtype),
                Ok(Placement("cuda:0", dtype)),
            )

    def test_missing_device_or_bad_type_is_an_error(self):
        for devices, bf16, device, dtype in [
            (0, True, "cuda", "float16"),
            (1, True, "cuda:1", "float16"),
            (1, False, "cuda", "bfloat16"),
            (1, True, "cuda", None),
            (1, True, "cuda", "float32"),
            (1, True, "mps", "float16"),
            (1, True, "cpu", "float16"),
        ]:
            with self.subTest(device=device, dtype=dtype, devices=devices):
                torch = self.torch(cuda_devices=devices, bf16=bf16)
                self.assertIsInstance(resolve_placement(torch, device, dtype), Err)


class IdentityTest(SnapshotCase):
    def test_exact_files_and_hashes_are_required(self):
        self.assertEqual(verify_identity(self.snapshot, REVISION, self.hashes), Ok(self.hashes))
        for expected in (
            {**self.hashes, "config.json": "0" * 64},
            {**self.hashes, "absent": "0" * 64},
            {k: v for k, v in self.hashes.items() if k != "nested/a"},
        ):
            self.assertIsInstance(verify_identity(self.snapshot, REVISION, expected), Err)
        self.assertIsInstance(verify_identity(self.snapshot, "b" * 40, self.hashes), Err)
        self.assertIsInstance(verify_identity(self.root / "gone", REVISION, self.hashes), Err)

    def test_hash_arguments(self):
        entry = "model.safetensors=" + "1" * 64
        self.assertEqual(parse_hashes([entry]), Ok({"model.safetensors": "1" * 64}))
        for entries in ([], ["model.safetensors"], [entry, entry], ["a=" + "1" * 64]):
            self.assertIsInstance(parse_hashes(entries), Err)

    def test_combined_digest_matches_the_snapshot_digest(self):
        self.assertEqual(
            combined_sha256(file_digests(self.snapshot)), snapshot_sha256(self.snapshot)
        )

    def test_digests_ignore_the_platform_path_order(self):
        for name in ("LICENSE", "README.md"):
            (self.snapshot / name).write_bytes(name.encode())

        def caseless(path, other):  # How Windows compares Path objects.
            return str(path).lower() < str(other).lower()

        with patch.object(type(self.snapshot), "__lt__", caseless):
            self.assertEqual(
                combined_sha256(file_digests(self.snapshot)), snapshot_sha256(self.snapshot)
            )


class AdapterTest(SnapshotCase):
    def test_edit_is_installed_rolled_back_and_files_are_untouched(self):
        before = file_digests(self.snapshot)
        for device, dtype, placed in [("cpu", None, "cpu"), ("cuda", "float16", "cuda:0")]:
            modules, models = fake_modules(cuda_devices=1)
            with self.subTest(device=device), patch.dict(sys.modules, modules):
                adapter = self.load(device=device, dtype=dtype).value
                model = models[0]
                self.assertEqual(model.device, placed)
                row = adapter.row() + 0.5
                output = adapter.generate_ids([1, 2], max_tokens=4, seed=1, row=row)
                self.assertEqual(output, [5, 9])
                np.testing.assert_array_equal(model.seen_rows[-1], row)
                self.assertTrue(adapter.restored())

                model.failure = RuntimeError("out of memory")
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    adapter.generate_ids([1], max_tokens=4, seed=1, row=row)
                self.assertTrue(adapter.restored())
        self.assertEqual(file_digests(self.snapshot), before)

    def test_edit_lost_to_half_precision_is_refused(self):
        modules, models = fake_modules(cuda_devices=1)
        with patch.dict(sys.modules, modules):
            adapter = self.load(device="cuda", dtype="float16").value
            with self.assertRaisesRegex(ValueError, "precision"):
                adapter.generate_ids([1], max_tokens=4, seed=1, row=adapter.row() + 1e-9)
            self.assertTrue(adapter.restored())
        self.assertEqual(models[0].seen_rows, [])

    def test_missing_device_loads_nothing(self):
        modules, models = fake_modules()
        with patch.dict(sys.modules, modules):
            loaded = self.load(device="cuda", dtype="bfloat16")
        self.assertIsInstance(loaded, Err)
        self.assertEqual(models, [])


class CommandTest(SnapshotCase):
    def arguments(self, out):
        hashes = [f"--file-sha256={name}={value}" for name, value in self.hashes.items()]
        return [
            f"--model-dir={self.snapshot}", f"--revision={REVISION}", *hashes,
            "--device=cpu", f"--out={out}",
        ]

    def test_report_is_refused_inside_the_model_directory(self):
        out = self.snapshot / "report.json"
        self.assertEqual(run.main(self.arguments(out)), 2)
        self.assertFalse(out.exists())

    def test_a_file_changed_during_the_run_disqualifies_it(self):
        out = self.root / "report.json"

        def change_weights(model, splits):
            (self.snapshot / "model.safetensors").write_bytes(b"changed")
            return {"status": "qualified", "verdict": "reproduced", "reasons": []}

        modules, _ = fake_modules()
        with patch.dict(sys.modules, modules), patch.object(run, "run_comparison", change_weights):
            self.assertEqual(run.main(self.arguments(out)), 1)
        report = out.read_text(encoding="utf-8")
        self.assertIn('"status": "not_qualified"', report)
        self.assertIn('"verdict": null', report)


if __name__ == "__main__":
    unittest.main()
