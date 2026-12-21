"""Optional local Qwen3 Transformers adapter."""

import hashlib
import re
from pathlib import Path

from placement import resolve_placement
from result import Err, Ok


class Qwen3:
    """Generate with fixed Qwen3 thinking settings from an offline snapshot."""

    def __init__(self, directory, revision, expected_sha256, *, device="cpu", dtype=None):
        path = Path(directory).resolve(strict=True)
        if not path.is_dir() or path.name != revision or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Expected a local snapshot directory named by its full revision")

        if snapshot_sha256(path) != expected_sha256:
            raise ValueError("Snapshot content hash mismatch")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        placement = resolve_placement(torch, device, dtype)
        if isinstance(placement, Err):
            raise ValueError(placement.reason)
        self.placement = placement.value
        self.torch = torch
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=getattr(torch, self.placement.dtype),
        ).eval()
        if self.placement.device != "cpu":
            self.model.to(self.placement.device)
        if self.model.config.model_type != "qwen3":
            raise ValueError("This adapter supports Transformers Qwen3 snapshots")
        self.head = self.model.get_output_embeddings()
        if not isinstance(self.head, torch.nn.Linear):
            raise ValueError("An unquantized linear output head is required")
        self.original = self.head.weight
        # Keep input embeddings intact even when the checkpoint ties its weights.
        self.head.weight = torch.nn.Parameter(self.original.detach().clone(), requires_grad=False)
        ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        if len(ids) != 1 or self.tokenizer.convert_ids_to_tokens(ids[0]) != "</think>":
            raise ValueError("Expected one dedicated closing-thinking token")
        self.close = ids[0]
        eos = self.model.generation_config.eos_token_id
        self.eos = frozenset(eos if isinstance(eos, list) else [eos])

    def encode(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], enable_thinking=True,
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )

    def prompt_ids(self, prompt):
        return self.encode(prompt)["input_ids"][0].tolist()

    def encode_text(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(list(ids))

    def generate(self, prompt, *, max_tokens, seed, row=None):
        """Temporarily install a candidate row and return generated token IDs."""
        return self.generate_ids(
            self.prompt_ids(prompt), max_tokens=max_tokens, seed=seed, row=row
        )

    def generate_ids(self, context_ids, *, max_tokens, seed, row=None):
        """Continue a token context, with a candidate row installed only for this call."""
        torch = self.torch
        device = self.placement.device
        input_ids = torch.tensor([list(context_ids)], device=device)
        devices = [] if device == "cpu" else [device]
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            try:
                if row is not None:
                    self._install(row)
                generated = self.model.generate(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=max_tokens, do_sample=True,
                    temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                )
            finally:
                self.head.weight[self.close].copy_(self.original[self.close])
        return generated[0, input_ids.shape[1]:].tolist()

    def _install(self, row):
        """Write the row in the model's precision and confirm that it took effect."""
        torch = self.torch
        target = self.head.weight[self.close]
        target.copy_(torch.as_tensor(row.copy()))
        original = self.original[self.close]
        requested_change = bool((row != self.row()).any())
        half = self.placement.dtype != "float32"
        if half and requested_change and torch.equal(target, original):
            raise ValueError("The edit is lost at the model's precision")

    def restored(self):
        """Whether the whole output head equals the loaded checkpoint bit for bit."""
        return bool(self.torch.equal(self.head.weight, self.original))

    def row(self):
        return self.original[self.close].detach().cpu().double().numpy().copy()

    def probe(self, prompt, completion_ids, positions):
        """Replay a labeled trajectory and gather states that predict selected tokens."""
        torch = self.torch
        prompt_ids = self.prompt_ids(prompt)
        if not positions or any(index < 0 or index >= len(completion_ids) for index in positions):
            raise ValueError("Probe positions must index generated tokens")
        full = torch.tensor([prompt_ids + list(completion_ids)], device=self.placement.device)
        indices = [len(prompt_ids) + index - 1 for index in positions]
        with torch.inference_mode():
            output = self.model.model(input_ids=full, use_cache=False)
            states = output.last_hidden_state[0, indices]
            logits = self.head(states)
            closing = logits[:, self.close].clone()
            logits[:, self.close] = -torch.inf
            gaps = (logits.max(dim=1).values - closing).clamp_min(0)
        return states.cpu().double().numpy(), gaps.cpu().double().numpy()


def open_qwen3(directory, revision, digests, *, device, dtype):
    """Load an identity-checked snapshot, reporting any failure as an ``Err``.

    ``digests`` is the mapping returned by ``identity.verify_identity``.
    """
    try:
        return Ok(Qwen3(
            directory, revision, combined_sha256(digests), device=device, dtype=dtype
        ))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        return Err(f"Cannot load the model: {type(error).__name__}: {error}")


def combined_sha256(digests):
    """Combine per-file SHA-256 digests into the snapshot digest."""
    digest = hashlib.sha256()
    for name in sorted(digests, key=lambda name: Path(name).parts):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(digests[name]))
    return digest.hexdigest()


def snapshot_sha256(directory):
    """Fingerprint names and contents of all files in a local snapshot."""
    root = Path(directory)
    digest = hashlib.sha256()
    # Sort by str parts: Path objects compare case-insensitively on Windows.
    for path in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).parts):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            with path.open("rb") as stream:
                file_digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    file_digest.update(block)
                digest.update(file_digest.digest())
    return digest.hexdigest()
