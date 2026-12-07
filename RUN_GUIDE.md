# Launch guide — running the pipeline from the raw databases

Everything is run from a terminal, inside the repository folder.

## 0. Once

```
Rscript -e 'install.packages("lcmm")'
pip3 install -r requirements.txt
```
The raw files must be downloaded locally (iCloud: "Download now"): `base.xlsx` and the EDS creatinine extractions
in `PICTURE AORTA/`, and the MIMIC-IV, eICU, AMSTERDAM and SICdb folders under `Work/`.

## 1. Preparation (raw databases → population, categories, trajectories)

```
python3 run_article2.py prepare
```
Runs the five cohort steps, combines them, then tests the definitions engine. Output: `preparation/prepared/`.
One cohort only: `python3 run_article2.py prepare pa` (or `mimic`, `eicu`, `amsterdam`, `sicdb`).
Needed again only when the raw data or a definition changes. After a new preparation, redo steps 2 to 5, and
move `exchange/r_out/` aside first: the R script reuses the fits it finds there.

## 2. Export

```
python3 run_article2.py export
```
It prints the number of patients and creatinine values per set and writes `exchange/`.

## 3. Timing trial (optional, recommended)

```
A2_TRIAL=1 Rscript r/fit_models.R
```
Derivation only, 10 starts × 10 iterations, written to `exchange/r_out_trial/` (never read by the analysis).
Each line `K=… fitted in … min` gives the duration of one fit. The full run uses 100 starts × 50 iterations and
also fits the validation set (several times more patients), so expect it to be much longer than the trial:
launch it in the evening.

## 4. Full run

```
caffeinate -i Rscript r/fit_models.R 2>&1 | tee exchange/fit_log.txt
```
- `caffeinate -i` keeps the Mac awake.
- Order: derivation LGMM, validation LGMM; K = 1 to 6 each.
- Progress: one line per fit in the Terminal and in `exchange/fit_log.txt`; `exchange/r_out/model_selection.csv`
  gains one row per finished fit.
- **Interruption**: run the same command again. Finished fits are reused from `exchange/r_out/checkpoints/`.
- To refit one model, move its `.rds` out of `checkpoints/` and run again.
- A line `! K = … failed` or `conv` different from 1 is not an error of the script: the model is reported as not
  converged and cannot be selected.

Options (environment variables, placed before `Rscript`):

| Variable | Default | Use |
|---|---|---|
| `A2_REP` | 100 | random starts of the grid search |
| `A2_MAXITER` | 50 | iterations per start |
| `A2_NPROC` | cores − 1 | processors |
| `A2_KMAX` | 6 | largest number of classes |
| `A2_SETS` | `derivation,validation` | e.g. `A2_SETS=derivation` to fit the derivation set first |
| `A2_METHODS` | `lgmm` | `lgmm,lcmm` also fits the latent class mixed model (not used in the article) |

The SAP specifies 100 × 50. If a different value is used for the final run, it is recorded in
`model_selection.csv` (columns `rep`, `maxiter`) and must be reported as a deviation.

## 5. Analysis

```
python3 run_article2.py analysis
```
Writes `results/` and `results/ARTICLE2_REPORT.md`. It can be run as soon as the derivation fits are finished
(`A2_SETS=derivation`): the validation parts are then filled only for the derivation model applied to the
validation patients.

## Windows PC (added 18 November 2026)

**Install once**
- Python 3.12 or 3.13 from python.org (tick "Add python.exe to PATH").
- R from CRAN (https://cran.r-project.org/bin/windows/base/), default folder `C:\Program Files\R`.
  The launcher installs the Python packages and `lcmm` itself.

**Folder tree on the PC** — the same as under `Work/` on the Mac, so no path has to be set
(otherwise set the environment variable `A2_WORK_ROOT` to the folder that plays the role of `Work`):

```
Work\
  AKI_AORTA\PICTURE AORTA\
    pipeline_article_2\            the whole folder, WITHOUT exchange\ and results\
    base.xlsx  NIP_lookup.xlsx  final_sCr.csv  Scrv2\04_creatinine_plasmatique.csv
  MIMICIV\physionet.org\files\mimiciv\3.1\
    hosp\  admissions  patients  diagnoses_icd  procedures_icd  d_icd_procedures   (.csv.gz)
    icu\   icustays  procedureevents                                                 (.csv.gz)
  eICU\physionet.org\files\eicu-crd\2.0\        patient.csv.gz  treatment.csv.gz
  AMSTERDAM\                                    admissions.csv  processitems.csv
  SICdb\physionet.org\files\sicdb\1.0.8\        cases.csv.gz
```
Only these raw files are read, because the creatinine values of the large databases are taken from
`preparation\cache\` (5 files: copy it complete; a missing cache file would make the step re-read the full
laboratory tables, which needs Unix tools absent on Windows).

**Run**: double-click `run_pipeline_windows.bat` (clean run, refuses to start if `exchange\r_out` exists).
After an interruption: `run_pipeline_windows.bat resume` from a terminal opened in the folder.

**Before leaving it overnight**
- Settings → System → Power → Sleep "Never" while plugged in. Sleep breaks the parallel workers
  (error "the cluster initialisation failed … processes could not connect", seen on the Mac on 17 November).
- At the first fit, Windows Firewall may ask whether R may communicate: accept (private networks). The workers
  talk to each other through the local network; refusing gives the same error.
- Number of processors: by default all cores but one; to change it, run `set A2_NPROC=8` in the terminal before
  the launcher.

**Afterwards**: `results\ARTICLE2_REPORT.md` is produced on the PC. To work on the Mac, copy back
`exchange\` and `results\`. A saved fit is reused only for the same data file (md5 recorded in each fit).
