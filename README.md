# AI ROBOTIX · Scientific Reproducibility Lab

AI ROBOTIX investigates a study collection, checks the method and provenance of available evidence, and compares published claims with independently authorized calculations. The CPU engine runs offline. Optional local language models propose directions for bounded research. A separate scientific engine validates each proposed method and source before it can run a calculation.

## Reproduce the demonstration

On Linux x86_64, extract the matching offline wheelhouse and verify its manifest. Use a dedicated virtual environment. The following commands assume the extracted kit directory is the current directory.

```bash
sha256sum -c SHA256SUMS
python -m venv .venv
. .venv/bin/activate
python -m pip --disable-pip-version-check install --no-index --find-links wheels -c constraints.txt wheels/ai_robotix_science-0.2.0rc6-*.whl
python -m robotix.corpus source/examples/m03_demo reports-demo --profile M0
```

The miniature collection contains authored synthetic examples of a supported claim, a contradiction and insufficient evidence. The engine writes a JSON index, a CSV summary and English Markdown/JSON dossiers. The source bundle can also be installed in a fresh environment using `python -m pip install '.[formats]'` where package installation is authorized. The private offline notebook uses the same corpus service. [Kaggle instructions](notebooks/M10_RC6_PACKAGE.md)

## Review the evidence

- The procedures and trust boundaries explain how exact source locations, publication scope, design and authorization reach the statistical kernel. [Architecture](docs/v2/rescue/ARCHITECTURE.md)
- The evaluation compares the previous engine and this release on the same authored fixtures and separates those observations from the owner's private historical run. [Validation](docs/v2/rescue/VALIDATION.md)
- The rubric maps each weighted criterion to evidence, limits and the remaining checks. [Compliance matrix](docs/v2/rescue/COMPLIANCE.md)
- The checkpoint identities, terms, and runtime paths are documented for private operators. [Model card](docs/v2/rescue/MODEL_CARD.md)
- The written and video presentation drafts describe the demonstrator and the outstanding scientific checks. [Writeup](docs/v2/rescue/KAGGLE_WRITEUP.md) · [Video script](docs/v2/rescue/VIDEO_SCRIPT.md)

Do not infer the collection's reproducibility from a single scoped result. A validated comparison can cover a single claim while other methods, data and outcomes remain unknown.

## Run from this source repository

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[formats]'
python -m robotix.corpus examples/m03_demo reports-demo --profile M0
python benchmarks/rc6_vertical.py --verify
```

Source release: `0d9381f85233cb5e3e09e9fc8725924b4ab7167d`. RC6 has passed authored synthetic scientific controls and an offline notebook rehearsal; the private competition collection run completed but verified 0 of 20 extracted claims. See the starter edition results below. No competition corpus, restricted dossiers or model weights are included. Commercial API cost is zero for offline execution; local compute cost is separate.


## Starter Collection Edition (experimental, development-set adaptation)

A follow-up data-first workflow was exercised in Kaggle on the five organizer-provided starter studies. It identified table schemas and ran arithmetic on the actual authorized sources, without another language-model inference pass. The consolidated implementation is a separate post-audit command, not a replacement for the RC6 adjudicator.

```bash
python -m robotix.starter_adapters /path/to/authorized-corpus /path/to/rc6/reports /path/to/private-starter-results
```

The command reads the existing RC6 index and reports, reopens the selected local tables, checks source declarations and available digests, and writes separate JSON calculations, comparisons and summaries. It does not overwrite the original dossiers. Keep all generated evidence private. The command is adapted to the observed starter schemas; do not assume it supports arbitrary studies. No published expected numerical values are embedded.

### Observed Kaggle results, December 9, 2026

The original RC6 run processed five studies, extracted 20 claims, and abstained on all 20. It ran 19 contextual investigations and 14 local model calls. Collection wall time was 793.3 seconds; end-to-end notebook cell time was 839.3 seconds. Offline commercial API cost was zero; hardware cost was not measured. The selected local model configuration was BGE-small-en-v1.5 (revision 5c38ec7c405ec4b4b94cc5a9bb96e735b38267a), MedGemma (revision 394ee9f08c07a240872abc64a7b63e0bb8cbc13b) and Qwen2.5-7B-Instruct (Kaggle model version 1); effective model profiles differed by study. See the notebook model manifest and model card for configuration.

The subsequent notebook cells executed 12 descriptive calculations across four studies and 12 group/stage positive-fraction calculations in the remaining study. Three of the initial calculations overlap existing RC6 functionality. These are not 24 independent scientific claims. A separate diagnostic comparison produced four numerical agreements covering three distinct indicators in the author-provided outcome workbook. These comparisons remained scope-limited: two trailing rows could not be definitively classified after one footnote was identified. No comparison was promoted to a verified or contradicted claim; independent reproductions remain zero. The notebook adaptation timings were not recorded separately.

Documented failure: the original diagnostic adapter expected explicit confusion-matrix count columns and then rejected a complete table because three rows lacked recognized binary outcomes. The follow-up grouped unique assigned patient records, preserved the excluded rows, compared candidate metrics to the paper, and kept the scientific verdict unresolved because the full scope was not demonstrated. This is a limitation, not a claim of successful independent reproduction.

**Validation status:** the observed results came from iterative Kaggle cells. The consolidated module in this repository has not yet been rerun end-to-end on the authorized collection, and may report additional related metrics or different counts. The starter collection was used for development; there is no evaluation on the unseen judging set. Original RC6 dossiers retain their actual abstention verdicts. The repository contains only code, authored synthetic examples and documentation, not the competition corpus, patient records, restricted reports or model weights.
