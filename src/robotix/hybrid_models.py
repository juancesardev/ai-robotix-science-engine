"""Local adapters for owner-authorized checkpoints."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from hashlib import file_digest, sha256
import json
from math import fsum, isfinite, sqrt
import os
from pathlib import Path
from time import perf_counter


BGE = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b4b94cc5a9bb96e735b38267a")
MEDGEMMA = ("google/medgemma-2-E4B-it", "394ee9f08c07a240872abc64a7b63e0bb8cbc13b")
QWEN = ("Qwen/Qwen2.5-7B-Instruct", "kaggle:qwen-lm/qwen2.5/transformers/7b-instruct/1")


def _assets(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("model path must be a local directory")
    selected = {}
    allowed = {".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken"}
    total = 0
    for index, item in enumerate(path.rglob("*")):
        if index == 2048:
            raise ValueError("model file count budget exceeded")
        name = item.relative_to(path)
        if any(part.startswith(".") for part in name.parts):
            continue
        if item.suffix.casefold() not in allowed:
            continue
        if item.is_symlink() or not item.is_file():
            raise ValueError("model asset must be a regular local file")
        selected[name.as_posix()] = item
        total += item.stat().st_size
    if not any(name.endswith(".safetensors") for name in selected) or total > 20 * 1024**3:
        raise ValueError("a bounded safetensors snapshot is required")
    return selected


def _hashes(path):
    output = {}
    for name, item in sorted(_assets(path).items()):
        with item.open("rb") as stream:
            output[name] = file_digest(stream, "sha256").hexdigest()
    return output


def attest_snapshot(path, identity, manifest):
    """Create an operator attestation for an already verified source revision."""
    if identity not in (BGE, MEDGEMMA, QWEN) or manifest.is_symlink():
        raise ValueError("unknown model or invalid manifest destination")
    if manifest.resolve().is_relative_to(path.resolve()):
        raise ValueError("keep the model manifest outside the weights directory")
    payload = {"model": identity[0], "revision": identity[1], "files": _hashes(path)}
    with manifest.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2)


class VerifiedSnapshots:
    """Cache successful verification for unchanged local files, for one session."""

    def __init__(self):
        self.verified = {}

    @staticmethod
    def _stamp(path, manifest):
        def stat(item):
            info = item.stat()
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
        return stat(manifest), tuple((name, stat(item)) for name, item in sorted(_assets(path).items()))

    def authorize(self, path, manifest, identity):
        key = path.absolute(), manifest.absolute(), identity
        stamp = self._stamp(path, manifest)
        if self.verified.get(key) != stamp:
            _authorize(path, manifest, identity)
            if self._stamp(path, manifest) != stamp:
                raise ValueError("model snapshot changed during verification")
            self.verified[key] = stamp


def _authorize(path, manifest, identity, *, cache=None):
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 128_000:
        raise ValueError("model manifest is unavailable or exceeds budget")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if cache is not None:
        cache.authorize(path, manifest, identity)
        return
    declaration = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(declaration, dict) or set(declaration) != {"model", "revision", "files"} or (
        declaration["model"], declaration["revision"]
    ) != identity or declaration["files"] != _hashes(path):
        raise ValueError("model identity or SHA-256 does not match the operator manifest")


class EmbeddingError(ValueError):
    """Stable diagnostic without query text or model payloads."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass
class BGEEncoder:
    model: object
    metadata: dict
    token_budget: int = 80_000
    time_limit: float = 60.0
    metrics: dict = field(default_factory=lambda: {
        "batches": 0, "seconds": 0.0, "texts": 0, "tokens": 0, "segments": 0, "split_texts": 0,
        "failed_requests": 0,
    })
    last_segments: dict = field(default_factory=dict, init=False)

    @staticmethod
    def _tokenize(tokenizer, text, *, offsets=False):
        try:
            output = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False,
                               return_offsets_mapping=offsets)
        except (ValueError, RuntimeError, TypeError, AttributeError, NotImplementedError, OverflowError) as error:
            raise EmbeddingError("EMBEDDING_TOKENIZER_CALL_FAILED") from error
        if not isinstance(output, Mapping):
            raise EmbeddingError("EMBEDDING_TOKENIZER_OUTPUT_TYPE")
        return output

    def _segments(self, text):
        try:
            tokenizer = self.model.tokenizer
            limit = min(512, self.model.max_seq_length, tokenizer.model_max_length)
            usable = limit - tokenizer.num_special_tokens_to_add()
        except (ValueError, RuntimeError, TypeError, AttributeError) as error:
            raise EmbeddingError("EMBEDDING_CONTEXT_INVALID") from error
        if type(usable) is not int or usable < 4:
            raise EmbeddingError("EMBEDDING_CONTEXT_INVALID")
        encoded = self._tokenize(tokenizer, text, offsets=True)
        positions = encoded.get("offset_mapping")
        ids = encoded.get("input_ids")
        if not isinstance(ids, (tuple, list)) or not ids or any(type(token) is not int for token in ids):
            raise EmbeddingError("EMBEDDING_EMPTY_OR_INVALID_TOKEN_IDS")
        if not isinstance(positions, (tuple, list)) or len(positions) != len(ids) or any(
                not isinstance(span, (tuple, list)) or len(span) != 2 or
                any(type(value) is not int for value in span) or not 0 <= span[0] < span[1] <= len(text)
                for span in positions):
            raise EmbeddingError("EMBEDDING_OFFSET_SHAPE")
        if any(left[0] > right[0] for left, right in zip(positions, positions[1:])):
            raise EmbeddingError("EMBEDDING_OFFSET_ORDER")
        if len(positions) <= usable:
            return [(0, len(text), len(positions))]
        segments = []
        start = first = 0
        while first < len(positions):
            last = min(first + usable, len(positions))
            while last > first:
                end = positions[last][0] if last < len(positions) else len(text)
                if end > start:
                    piece = text[start:end]
                    tokens = self._tokenize(tokenizer, piece).get("input_ids")
                    if not isinstance(tokens, (list, tuple)):
                        raise EmbeddingError("EMBEDDING_SEGMENT_TOKEN_IDS")
                    size = len(tokens)
                    if 0 < size <= usable:
                        break
                last -= 1
            if last == first:
                raise EmbeddingError("EMBEDDING_SEGMENT_BOUNDARY")
            segments.append((start, end, size))
            start, first = end, last
        return segments

    def embed(self, texts):
        """Compute one normalized, token-weighted vector per original input."""
        start = perf_counter()
        self.last_segments = {}
        try:
            return self._embed(texts, start + self.time_limit)
        except (ValueError, RuntimeError, OSError, TypeError, AttributeError, KeyError, OverflowError):
            self.metrics["failed_requests"] += 1
            raise
        finally:
            self.metrics["seconds"] += perf_counter() - start

    def _embed(self, texts, deadline):
        if not isinstance(texts, (list, tuple)) or not 1 <= len(texts) <= 512:
            raise EmbeddingError("EMBEDDING_BATCH_LIMIT")
        if any(type(text) is not str or not text.strip() for text in texts):
            raise EmbeddingError("EMBEDDING_INPUT_TYPE_OR_EMPTY")
        # Character guard bounds tokenization work. Effective context is measured in tokens.
        if any(len(text) > 16_384 for text in texts) or sum(map(len, texts)) > 512_000:
            raise EmbeddingError("EMBEDDING_INPUT_RESOURCE_LIMIT")
        fragments, counts, total = [], [], 0
        for text in texts:
            if perf_counter() >= deadline:
                raise EmbeddingError("EMBEDDING_TIME_LIMIT")
            segments = self._segments(text)
            counts.append(len(segments))
            fragments.extend((text[a:b], size) for a, b, size in segments)
            total += sum(item[2] for item in segments)
            if total > self.token_budget or len(fragments) > 1024:
                raise EmbeddingError("EMBEDDING_TOKEN_BUDGET")
            self.last_segments[file_digest_text(text)] = segments
        self.metrics["tokens"] += total
        self.metrics["segments"] += len(fragments)
        self.metrics["split_texts"] += sum(count > 1 for count in counts)
        vectors = []
        for offset in range(0, len(fragments), 16):
            if perf_counter() >= deadline:
                raise EmbeddingError("EMBEDDING_TIME_LIMIT")
            batch = [piece for piece, _ in fragments[offset:offset+16]]
            self.metrics["batches"] += 1
            try:
                coordinates = self.model.encode(batch, normalize_embeddings=True, batch_size=16,
                                                show_progress_bar=False, convert_to_numpy=True)
            except (ValueError, RuntimeError, TypeError, OSError, OverflowError) as error:
                raise EmbeddingError("EMBEDDING_BACKEND_ENCODE_FAILED") from error
            if getattr(coordinates, "shape", None) != (len(batch), 384):
                raise EmbeddingError("EMBEDDING_INVALID_DIMENSIONS")
            if perf_counter() >= deadline:
                raise EmbeddingError("EMBEDDING_TIME_LIMIT")
            vectors.extend(_normalized(row) for row in coordinates)
        results = []
        offset = 0
        for count in counts:
            weighted = zip(vectors[offset:offset+count], (size for _, size in fragments[offset:offset+count]), strict=True)
            if count == 1:
                results.append(vectors[offset])
            else:
                weighted = list(weighted)
                results.append(_normalized(fsum(weight * row[i] for row, weight in weighted) for i in range(384)))
            offset += count
        self.metrics["texts"] += len(texts)
        return results


def file_digest_text(text):
    return sha256(text.encode()).hexdigest()


def _normalized(values):
    try:
        vector = tuple(map(float, values))
    except (ValueError, TypeError, OverflowError) as error:
        raise EmbeddingError("EMBEDDING_VECTOR_TYPE") from error
    norm = sqrt(fsum(value * value for value in vector)) if all(isfinite(value) for value in vector) else 0
    if not isfinite(norm) or norm <= 0:
        raise EmbeddingError("EMBEDDING_NONFINITE_OR_ZERO")
    return tuple(value / norm for value in vector)


def load_bge(path: Path, manifest: Path, *, model=None, cache=None):
    started = perf_counter()
    _authorize(path, manifest, BGE, cache=cache)
    modules_file = path / "modules.json"
    if modules_file.stat().st_size > 32_000:
        raise ValueError("BGE module manifest exceeds budget")
    modules = json.loads(modules_file.read_text(encoding="utf-8"))
    permitted = {"sentence_transformers.models.Transformer", "sentence_transformers.models.Pooling",
                 "sentence_transformers.models.Normalize"}
    if not isinstance(modules, list) or not modules or len(modules) > 4 or any(
        not isinstance(module, dict) or module.get("type") not in permitted
        or not isinstance(module.get("path"), str) or Path(module["path"]).is_absolute()
        or ".." in Path(module["path"]).parts or "\\" in module["path"] for module in modules
    ):
        raise ValueError("unsupported BGE module configuration")
    reused = model is not None
    load_started = perf_counter()
    if not reused:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(path), device="cpu", local_files_only=True, trust_remote_code=False,
                                    model_kwargs={"use_safetensors": True})
    return BGEEncoder(model, {"id": BGE[0], "revision": BGE[1], "runtime": version("sentence-transformers"),
                              "reused_object": reused, "device": str(model.device),
                              "object_revision_basis": "operator-attested" if reused else "authorized local snapshot",
                              "verification_seconds": load_started - started, "load_seconds": perf_counter() - load_started})


@dataclass
class MedGemmaAdapter:
    model: object
    processor: object
    metadata: dict
    input_limit: int = 1536
    output_limit: int = 192
    time_limit: float = 35.0
    metrics: dict = field(default_factory=lambda: {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0})

    last_generation: dict = field(default_factory=dict, init=False)

    def generate(self, prompt):
        return self._generate(prompt, self.output_limit, self.time_limit)

    def generate_expanded(self, prompt):
        return self._generate(prompt, max(self.output_limit, 384), max(self.time_limit, 50.0))

    def generate_bounded(self, prompt, *, expanded, seconds, tokens):
        initial_output = max(self.output_limit, 384) if expanded else self.output_limit
        initial_time = max(self.time_limit, 50.0) if expanded else self.time_limit
        return self._generate(prompt, initial_output, min(initial_time, seconds), remaining_tokens=tokens)

    def _generate(self, prompt, output_limit, time_limit, *, remaining_tokens=None):
        self.last_generation = {}
        if not isinstance(prompt, str) or not 0 < len(prompt) <= 8000:
            raise ValueError("prompt exceeds character budget")
        import torch

        if time_limit <= 0:
            raise TimeoutError("study generation time budget exhausted")
        started = perf_counter()
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt")
        length = inputs["input_ids"].shape[-1]
        if not 0 < length <= self.input_limit:
            from .hybrid import ProposalError

            raise ProposalError("INPUT_BUDGET_EXCEEDED")
        if remaining_tokens is not None:
            output_limit = min(output_limit, remaining_tokens - int(length))
            if output_limit <= 0:
                from .hybrid import ProposalError

                raise ProposalError("STUDY_GENERATION_TOKEN_BUDGET")
        device = self.model.get_input_embeddings().weight.device
        inputs = inputs.to(device)
        self.metrics["calls"] += 1
        self.metrics["input_tokens"] += int(length)
        try:
            with torch.inference_mode():
                tokens = self.model.generate(**inputs, max_new_tokens=output_limit, max_time=time_limit,
                                             do_sample=False)
            output = tokens[0, length:]
            self.metrics["output_tokens"] += len(output)
            eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
            ended = bool(len(output)) and int(output[-1]) in eos_ids
            elapsed = perf_counter() - started
            self.last_generation = {"input_tokens": int(length), "output_tokens": len(output), "seconds": elapsed,
                                    "stop_reason": "time_limit" if not ended and elapsed >= time_limit else
                                    "output_limit" if not ended and len(output) >= output_limit else
                                    "eos" if ended else "completed"}
            if self.last_generation["stop_reason"] == "time_limit" or elapsed > time_limit + 2:
                from .hybrid import ProposalError

                raise ProposalError("GENERATION_TIME_LIMIT")
            return self.processor.decode(output, skip_special_tokens=True)
        finally:
            self.metrics["seconds"] += perf_counter() - started
            self.metrics["gpu_peak_bytes"] = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]


def load_medgemma(path: Path, manifest: Path, *, model=None, processor=None, input_limit=1536,
                  output_limit=192, time_limit=35, max_memory=None, cache=None):
    if not 256 <= input_limit <= 2048 or not 16 <= output_limit <= 512 or not 1 <= time_limit <= 120:
        raise ValueError("invalid model inference budget")
    if (model is None) != (processor is None):
        raise ValueError("reuse requires both the model and its processor")
    started = perf_counter()
    _authorize(path, manifest, MEDGEMMA, cache=cache)
    import torch

    reused = model is not None
    load_started = perf_counter()
    if not reused:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise ValueError("fresh MedGemma FP16 load requires two CUDA devices")
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(path), dtype=torch.float16, device_map="auto", max_memory=max_memory or {0: "12GiB", 1: "12GiB"},
            local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="eager",
        ).eval()
    if type(model).__name__ != "Gemma4ForConditionalGeneration":
        raise ValueError("incompatible instantiated MedGemma architecture")
    return MedGemmaAdapter(model, processor, {"id": MEDGEMMA[0], "revision": MEDGEMMA[1],
                          "runtime": version("transformers"), "reused_object": reused,
                          "object_revision_basis": "operator-attested" if reused else "authorized local snapshot",
                          "verification_seconds": load_started - started, "load_seconds": perf_counter() - load_started,
                          "dtype": str(model.dtype), "device_map": {str(k): str(v) for k, v in getattr(model, "hf_device_map", {}).items()}},
                          input_limit, output_limit, time_limit)
