"""Load operator-approved model weights with no remote code or downloads."""
import hashlib
import json
import os
from pathlib import Path


def verified_files(root: Path, manifest: Path) -> dict[str, str]:
    if root.is_symlink() or not root.is_dir() or manifest.is_symlink() or manifest.stat().st_size > 1024**2:
        raise ValueError("model inputs must be local directories and a bounded regular digest manifest")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or not expected:
        raise ValueError("model manifest must map relative filenames to SHA-256")
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("model root cannot contain symlinks")
    actual_paths = {str(path.relative_to(root)): path for path in root.rglob("*") if path.is_file()}
    if set(expected) != set(actual_paths):
        raise ValueError("model directory contains missing or unrecorded files")
    for name, path in actual_paths.items():
        if path.suffix.casefold() not in {
            ".safetensors", ".gguf", ".json", ".txt", ".model", ".tiktoken", ".jinja", ".md", ".license",
        } and path.name not in {"LICENSE", "NOTICE"}:
            raise ValueError("only passive model assets are accepted")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"model artifact SHA-256 mismatch: {name}")
    return expected


def model_runner(kind: str, root: Path, use_cuda: bool, max_output: int = 32):
    if kind not in {'gguf', 'medgemma'} or not 16 <= max_output <= 128:
        raise ValueError('unsupported model profile or output budget')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if kind == "gguf":
        from llama_cpp import Llama
        files = list(root.glob("*.gguf"))
        if len(files) != 1:
            raise ValueError("expected exactly one verified GGUF file")
        runtime = Llama(model_path=str(files[0]), n_ctx=2048, n_threads=4, n_gpu_layers=0, verbose=False)

        def propose(prompt):
            response = runtime.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                                      max_tokens=max_output, temperature=0)
            return response["choices"][0]["message"]["content"]

        return propose
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if use_cuda and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False,
    )
    runtime = AutoModelForImageTextToText.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=dtype,
    ).to(device).eval()

    def propose(prompt):
        payload = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            payload, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(device)
        if inputs["input_ids"].shape[1] > 1536:
            raise ValueError("input token budget exceeded")
        with torch.inference_mode():
            output = runtime.generate(**inputs, max_new_tokens=max_output, do_sample=False)
        return processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return propose
