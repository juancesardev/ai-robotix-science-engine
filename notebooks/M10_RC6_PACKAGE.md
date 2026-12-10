# AI ROBOTIX RC6 · Private Kaggle run

## Verify the kit

Use the Linux x86_64 ZIP for the notebook's Python minor version. The primary release targets Python 3.13. The 3.12 build uses its own wheelhouse. In the download directory, run the following with the name of your ZIP.

```bash
sha256sum -c robotix-m10-rc6-kaggle-<commit>-py3.13.zip.sha256
unzip -tq robotix-m10-rc6-kaggle-<commit>-py3.13.zip
```

Attach the extracted kit and the authorized collection as private Kaggle inputs. Use the original directory or the original ZIP for the corpus. No article manifest, converted data, or corpus upload to another service is required.

## Run the notebook

1. Open `kaggle_m10_rc6.ipynb` in a private notebook and select **Internet Off**. Keep the input collection and notebook outputs private.
2. Edit the configuration lines in the single code cell. Set `ROBOTIX_AUTHORIZED_CORPUS` to the mounted directory or ZIP, `ROBOTIX_KIT` to the extracted kit, `ROBOTIX_EXPECTED_COMMIT` to the delivered SHA and `ROBOTIX_PRIVATE_OFFLINE_CONFIRMED=1`. Leave `ROBOTIX_PROFILE=M4` for eligible mounted models or set it to `M0` for CPU-only analysis.
3. Run the cell. It verifies the wheelhouse and source snapshot, installs the wheel offline, selects the eligible local capabilities, runs the collection and prints stage updates by study. Existing pinned scientific packages are reused. The installer supplies `pyreadr 0.5.4` if needed. It stops if a pinned scientific package already installed differs from the wheelhouse.

M4 uses the local paths `ROBOTIX_EMBEDDING_PATH`, `ROBOTIX_MEDGEMMA_PATH` and `ROBOTIX_QWEN_PATH`. Attach the same authorized checkpoint revisions and set the associated `*_MANIFEST` variables to reused SHA-256 manifests. A manifest in the historical RC5 working directory can be reused when available. For independently verified and authorized mounts without a manifest, `ROBOTIX_ATTEST_EXISTING_MODELS=1` creates one using the selected local asset. Keep this switch off when reusing existing manifests. Downloading weights and accepting model terms take place outside this offline notebook. The optional model runtime stays installed as provided by Kaggle. An unavailable or ineligible model falls back to the available scientific route.

## Read the results

The concluding output gives the path and digest of `private-evidence.zip` in a new `/kaggle/working/robotix-rc6-*` directory. The archive contains `execution.json`, `reports/index.json`, `reports/metrics.csv`, per-study JSON and Markdown dossiers, and `SHA256SUMS`. Verify the ZIP with its exterior `.sha256` and the individual files against the archive manifest. Review any failed study and every omission before quoting collection-level coverage.

- Level A is a scoped primary-data procedure. The report tracks complete study reproduction separately.
- Level B is a claim-linked calculation using published aggregates. Unlinked descriptive calculations have their own count.
- Level C contains documentary evidence and unresolved claims. A missing source, failed page or missing design assumption remains visible.
- `execution.json` separates adapter setup, operational preflight and collection time. The cost of commercial APIs is USD 0. Local capacity and compute time are measured separately where available.

Reporting identifiers and evidence excerpts can be confidential. Leave the archive in the authorized workspace. Publication of a separate source bundle requires owner approval.
