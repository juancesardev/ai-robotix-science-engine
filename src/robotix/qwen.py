"""Local Qwen2.5 7B Instruct inference with raw-logit validation."""
from dataclasses import dataclass, field
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from .hybrid_models import QWEN, _authorize


class GenerationError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def inspect_logits(torch, logits, steps):
    if not isinstance(logits, (list, tuple)) or not steps or len(logits) != steps:
        raise GenerationError("RAW_LOGITS_UNAVAILABLE")
    if any(not bool(torch.isfinite(step).all().item()) for step in logits):
        raise GenerationError("NONFINITE_RAW_LOGITS")


@dataclass
class QwenAdapter:
    model: object
    tokenizer: object
    metadata: dict
    metrics: dict = field(default_factory=lambda: {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0})
    last_generation: dict = field(default_factory=dict, init=False)

    def generate_bounded(self, prompt, *, expanded, seconds, tokens):
        import torch

        self.last_generation = {}
        if not isinstance(prompt, str) or not 0 < len(prompt) <= 8000:
            raise GenerationError("PROMPT_BUDGET")
        limit = min(seconds, 35)
        if limit <= 0:
            raise GenerationError("STUDY_GENERATION_TIME_BUDGET")
        started = perf_counter()
        context = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(context, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt")
        length = int(inputs["input_ids"].shape[-1])
        if not 0 < length <= 1536:
            raise GenerationError("INPUT_BUDGET_EXCEEDED")
        output_limit = min(288 if expanded else 192, tokens - length)
        if output_limit <= 0:
            raise GenerationError("STUDY_GENERATION_TOKEN_BUDGET")
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        self.metrics["calls"] += 1
        self.metrics["input_tokens"] += length
        try:
            with torch.inference_mode():
                result = self.model.generate(**inputs, max_new_tokens=output_limit, max_time=limit,
                                             do_sample=False, use_cache=True, return_dict_in_generate=True,
                                             output_logits=True)
                output = result.sequences[0, length:]
                self.metrics["output_tokens"] += len(output)
                inspect_logits(torch, getattr(result, "logits", None), len(output))
            eos = self.model.generation_config.eos_token_id
            ids = {eos} if isinstance(eos, int) else set(eos or ())
            ended = int(output[-1]) in ids
            elapsed = perf_counter() - started
            stop = "eos" if ended else "time_limit" if elapsed >= limit else "output_limit" if len(output) >= output_limit else "completed"
            self.last_generation = {"stop_reason": stop, "input_tokens": length, "output_tokens": len(output),
                                    "finite_raw_logit_steps": len(output), "seconds": elapsed}
            if stop == "time_limit" or elapsed > limit + 2:
                raise GenerationError("GENERATION_TIME_LIMIT")
            return self.tokenizer.decode(output, skip_special_tokens=True)
        finally:
            self.metrics["seconds"] += perf_counter() - started
            self.metrics["gpu_peak_bytes"] = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]


def load_qwen(path: Path, manifest: Path, *, gpu_gib=12, cache=None):
    if type(gpu_gib) is not int or not 9 <= gpu_gib <= 12:
        raise ValueError("Qwen GPU cap must be from 9 to 12 GiB per device")
    started = perf_counter()
    _authorize(path, manifest, QWEN, cache=cache)
    configuration = path / "config.json"
    if configuration.stat().st_size > 65_536:
        raise ValueError("Qwen configuration exceeds budget")
    config = json.loads(configuration.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or (
        config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"),
        config.get("num_attention_heads"), config.get("num_key_value_heads")
    ) != ("qwen2", 3584, 28, 28, 4) or config.get("quantization_config") or (
        config.get("architectures") != ["Qwen2ForCausalLM"]
    ):
        raise ValueError("Qwen snapshot is not the authorized FP16 architecture")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise GenerationError("TWO_CUDA_DEVICES_REQUIRED")
    if any(torch.cuda.mem_get_info(i)[0] < gpu_gib * 1024**3 for i in (0, 1)):
        raise GenerationError("INSUFFICIENT_FREE_VRAM")
    load_started = perf_counter()
    memory = {0: f"{gpu_gib}GiB", 1: f"{gpu_gib}GiB"}
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise GenerationError("OFFICIAL_CHAT_TEMPLATE_MISSING")
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.float16, device_map="balanced", max_memory=memory,
        local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="sdpa",
    ).eval()
    mapping = getattr(model, "hf_device_map", {})
    if getattr(model.config, "_attn_implementation", None) != "sdpa" or not mapping or any(
            str(device) not in {"0", "1", "cuda:0", "cuda:1"} for device in mapping.values()):
        raise GenerationError("UNVERIFIED_SDPA_OR_GPU_PLACEMENT")
    return QwenAdapter(model, tokenizer, {"id": QWEN[0], "revision": QWEN[1], "runtime": version("transformers"),
                      "dtype": str(model.dtype), "attention": "sdpa", "kv_cache": True, "do_sample": False,
                      "max_memory": {str(i): cap for i, cap in memory.items()},
                      "device_map": {str(name): str(device) for name, device in mapping.items()},
                      "verification_seconds": load_started - started, "load_seconds": perf_counter() - load_started})
