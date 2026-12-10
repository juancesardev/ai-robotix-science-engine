# Local models and release identity

| Component | Approved candidate | Pinned asset | Execution |
| --- | --- | --- | --- |
| Semantic reranking | BAAI/bge-small-en-v1.5, MIT | `5c38ec7c405ec4b4b94cc5a9bb96e735b38267a` | CPU |
| Biomedical researcher | google/medgemma-2-E4B-it, Health AI Developer Foundations terms | `394ee9f08c07a240872abc64a7b63e0bb8cbc13b` | Local eligible GPU |
| Generalist researcher | Qwen/Qwen2.5-7B-Instruct, Apache-2.0 upstream | Kaggle `qwen-lm/qwen2.5/transformers/7b-instruct/1` | FP16, SDPA, balanced mapping, 12 GiB per GPU default |

MedGemma 2 E4B IT is a distinct checkpoint from the earlier MedGemma 4B instruction-tuned release. Use the exact mounted assets permitted by the operator's model access. No model weights ship with the source or the wheelhouse. The code records the SHA-256 manifest, checkpoint identity, configuration and observed capability outcomes for assets actually loaded. M0 uses lexical retrieval and the deterministic engine without these assets.

The owner's RC5 validation exercised real checkpoint capabilities. RC6's current model-routing evidence uses simulated proposals and a model-less clean run. RC6 model utility, peak accelerator memory and real-collection deltas remain pending on Kaggle. The runtime reports readiness, response-contract validity, numerical stability, containment and scientific outcomes separately. [Machine-readable manifest](../../../notebooks/M10_RC6_MODELS.json)

Upstream cards and terms. [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) · [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) · [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
