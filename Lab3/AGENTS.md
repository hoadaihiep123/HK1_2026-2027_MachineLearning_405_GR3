# AGENTS.md — Lab 3: Clustering

## Read first

- **`KE_HOACH_LAB3.md` is the source of truth** for scope, file ownership, data contract, interfaces, and acceptance criteria. Read it before changing anything.
- Exercise source: `../ML_Chapter3_new.pdf`, pages 30–31 (customer segmentation + K-Means image segmentation).
- Target folder tree and per-person ownership are in plan §2 and §4. Create only the files/folders your assigned work package owns; don't scaffold the whole repo unasked.

## Repo state and data contract

- Project is fully built: dataset verified (200×5), image in place, `src/` complete (9 modules), notebooks `01`–`06` executed end-to-end, outputs + report + README done. Clean-run state: 20 figures, 12 tables, 160 log lines.
- `scikit-learn-extra` 0.3.0 is installed for real in `.venv` (built from sdist on Python 3.13.5; needs `setuptools` for the `distutils` shim on Python ≥ 3.12); engine = `sklearn-extra` in the run log.
- Raw columns: `CustomerID`, `Gender` (some mirrors use `Genre`), `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.
- Standardized columns: `customer_id`, `gender`, `age`, `annual_income`, `spending_score`.
- Main clustering features: `age`, `annual_income`, `spending_score`. `gender` is for profiling/sensitivity only.
- `data/raw/` is immutable. Derived files go to `data/processed/`; figures/tables/models go under `outputs/`.
- `outputs/logs/runs.jsonl` is an **append-only** JSONL run log. Every model run appends one line through `src.run_logger.log_run`; never edit or delete lines by hand. Schema is in plan §7.1.
- `scikit-learn-extra` is optional and must never become a hard dependency: `src/kmedoids.py` tries it, then falls back to its own PAM implementation on `ImportError`.

## Environment / commands

- Windows + PowerShell. **The repo path contains Vietnamese diacritics**; never hardcode absolute paths. Use `pathlib.Path` relative to the repo root.
- Python 3.13.5 is the local interpreter. Setup:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install -r requirements.txt
  ```
- Run all notebooks in dependency order (kernel `lab3` = the `.venv`; register it once with
  `.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"`):
  ```powershell
  Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
      jupyter nbconvert --to notebook --execute --inplace `
          --ExecutePreprocessor.timeout=600 `
          --ExecutePreprocessor.kernel_name=lab3 $_.FullName
  }
  ```

## Non-negotiables

- `random_state=42` for every randomized step.
- Report numbers must come from `outputs/tables/*.csv`; never hand-type them.
- Every fit/parameter set gets a run-log line; `python -m src.run_logger` must pass before merging.
- OpenCV loads **BGR**; convert to RGB before plotting or saving.
- Figure/table **file names are Vietnamese without diacritics** (`fig10_cum_kmeans.png`, `table06_ho_so_cum.csv`). Titles inside figures and captions are Vietnamese **with** diacritics (matplotlib's DejaVu font covers Vietnamese). Technical CSV column names stay English so the code matches.
- Do not edit another member's notebook or report section. Drafts go in `reports/sections/`; only TV6 merges `reports/BAO_CAO_LAB3.md`.
- Before claiming a task is done, run the notebook(s) your task touches end-to-end. Before merging to `main`, run the full command above and confirm exit code 0 plus the expected `outputs/` files.
