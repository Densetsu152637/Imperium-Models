"""Optional local Qwen3 Transformers adapter."""

import hashlib
import re
from pathlib import Path


class Qwen3:
    """Generate with fixed Qwen3 thinking settings from an offline snapshot."""

    def __init__(self, directory, revision, expected_sha256):
        path = Path(directory).resolve(strict=True)
        if not path.is_dir() or path.name != revision or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Expected a local snapshot directory named by its full revision")

        if snapshot_sha256(path) != expected_sha256:
            raise ValueError("Snapshot content hash mismatch")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32,
        ).eval()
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

    def encode(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], enable_thinking=True,
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )

    def generate(self, prompt, *, max_tokens, seed, row=None):
        """Temporarily install a candidate row and return generated token IDs."""
        torch = self.torch
        encoded = self.encode(prompt)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            try:
                if row is not None:
                    self.head.weight[self.close].copy_(torch.as_tensor(row.copy()))
                generated = self.model.generate(
                    **encoded, max_new_tokens=max_tokens, do_sample=True,
                    temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                )
            finally:
                self.head.weight[self.close].copy_(self.original[self.close])
        return generated[0, encoded["input_ids"].shape[1]:].tolist()

    def row(self):
        return self.original[self.close].detach().double().numpy().copy()

    def probe(self, prompt, completion_ids, positions):
        """Replay a labeled trajectory and gather states that predict selected tokens."""
        torch = self.torch
        prompt_ids = self.encode(prompt)["input_ids"]
        if not positions or any(index < 0 or index >= len(completion_ids) for index in positions):
            raise ValueError("Probe positions must index generated tokens")
        full = torch.cat((prompt_ids, torch.tensor([completion_ids])), dim=1)
        indices = [prompt_ids.shape[1] + index - 1 for index in positions]
        with torch.inference_mode():
            output = self.model.model(input_ids=full, use_cache=False)
            states = output.last_hidden_state[0, indices]
            logits = self.head(states)
            closing = logits[:, self.close].clone()
            logits[:, self.close] = -torch.inf
            gaps = (logits.max(dim=1).values - closing).clamp_min(0)
        return states.double().numpy(), gaps.double().numpy()


def snapshot_sha256(directory):
    """Fingerprint names and contents of all files in a local snapshot."""
    root = Path(directory)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            with path.open("rb") as stream:
                file_digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    file_digest.update(block)
                digest.update(file_digest.digest())
    return digest.hexdigest()
