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

Source release: `0d9381f85233cb5e3e09e9fc8725924b4ab7167d`. RC6 has passed authored synthetic scientific controls and an offline notebook rehearsal; results on the private competition collection are not yet verified. No competition corpus, restricted dossiers or model weights are included. Commercial API cost is zero for offline execution; local compute cost is separate.
