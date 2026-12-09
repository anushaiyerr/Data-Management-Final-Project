# Wordle Difficulty: Data Management Final Project

What makes a Wordle word hard? This project builds a relational database of every Wordle puzzle, the daily results of human players in 2022, and features of each word (how common it is, repeated or rare letters, how many one-letter neighbors it has). It then plays every answer word with three simulated solvers and compares what is hard for people with what is hard for a solver. The analysis uses SQL views as its only input, fits models that predict human difficulty, groups puzzles into difficulty tiers, and saves the report figures.

### Data

| File | Source |
|---|---|
| `data/raw/words.txt` | Valid guess list, tabatkins/wordle-list (GitHub) |
| `data/raw/wrdl/` | NYT answers by date, mfilej/wrdl (GitHub) |
| `data/raw/Problem_C_Data_Wordle.xlsx` | Human results for 2022, COMAP 2023 MCM Problem C |
| `data/raw/unigram_freq.csv` | English word frequency, Rachael Tatman (Kaggle) |
| `wordfreq` package | Zipf frequency scores, Robyn Speer |

`data/raw/wordle-answers-master/` (TheDude53/wordle-answers) and `src/flatten_answers` are the original answer archive and its flattening script. They are kept for reference, and the pipeline no longer reads them.

## How to run

### 1. Prerequisites

- Python 3.14 (developed and tested on 3.14.2)
- About 1 GB of free RAM for the solver step
- PostgreSQL only if you want to use it instead of SQLite (optional, see step 3)

All commands below run from the project root (the folder with `requirements.txt`).

### 2. Set up the environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The raw data files are already in `data/raw/`, so nothing needs to be downloaded. If you replace them, keep the same names and places: `etl.py` looks in `data/raw/` for the guess list (`words*.txt`), the MCM Excel file (`*.xlsx`) and the frequency CSV (`*freq*.csv`), and reads the answers from `data/raw/wrdl/solutions*.txt`.

### 3. Choose a database

By default every script uses a SQLite file at `data/wordle.db`, and no database server is needed.

To use PostgreSQL instead, create an empty database and set `DATABASE_URL` in the same terminal before running the scripts:

```powershell
$env:DATABASE_URL = "postgresql+psycopg2://user:password@localhost:5432/wordle"   # PowerShell
```
```bash
export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/wordle"   # macOS / Linux
```

Each script prints which database it is using when it connects. Keep the same setting for all five scripts.

### 4. Run the scripts in this order

```bash
python src/etl.py       # 1. build the database and views (a few seconds)
python src/solvers.py   # 2. play every answer with 3 solvers (about 4 minutes, ~220 MB RAM)
python src/eda.py       # 3. exploratory stats and 3 figures
python src/models.py    # 4. models, tiers, human vs solver, time holdout (the slowest analysis step)
python src/figures.py   # 5. report figures
```

Each script stops with an error naming the step to run first if its inputs are missing. `etl.py` resets every table, including the solver tables, so after any ETL run, run everything after it again.

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `src/etl.py` | Reads the raw files, cleans them, builds word features, creates the tables (`sql/schema.sql`) and views (`sql/views.sql`), loads them, then runs validation checks | `data/wordle.db`, `data/cleaned/*.csv` |
| 2 | `src/solvers.py` | Plays every answer word (1,964) with a random, a greedy and an entropy solver, all opening with `crane` | `solvers`, `solver_runs` tables |
| 3 | `src/eda.py` | Reads `v_model_input`: summary of human difficulty, hardest and easiest puzzles, Spearman correlations of every feature with `avg_tries` and `pct_fail` | `figures/avg_tries_distribution.png`, `avg_tries_vs_features.png`, `spearman_matrix.png` |
| 4 | `src/models.py` | Reads `v_model_input`: 5-fold x 10-repeat cross-validation of four models on linguistic, context and combined features, permutation importance, k-means difficulty tiers, human vs solver correlations with bootstrap CIs, and a Jan-Sep / Oct-Dec time holdout | `results/*.csv` (7 files) |
| 5 | `src/figures.py` | Reads `v_model_input`, `solver_runs` and the `results/` files | `figures/difficulty_over_2022.png`, `solver_vs_human.png`, `green_tiles_by_turn.png`, `feature_importance.png` |

Steps 3 and 4 only need steps 1 and 2, so either can go first. Step 5 must come after step 4, because `feature_importance.png` reads `results/permutation_importance.csv` (without it, that figure is skipped with a warning).

In VS Code, steps 1 and 2 are in the Run and Debug panel (Ctrl+Shift+D) as "ETL: build database" and "Solvers: play every answer". For steps 3 to 5, open the script and use "Python: current file". Press F5 to run the selected one.

### 5. What to expect

`etl.py` prints four steps (find files, extract and clean, transform, load), a validation report where every check should say OK, and a preview of the hardest puzzles. It also writes two check files to `data/cleaned/`:
- `mcm_bad_percentages.csv`: MCM rows left out because their percentages don't add up to 97 to 103 (2022-03-27)
- `mcm_mismatches.csv`: MCM words that disagree with the NYT answers (header only when they all match)

After steps 1 and 2 the database holds:

| Table or view | Rows | Contents |
|---|---|---|
| `words` | 14,855 | Every valid guess, flagged `is_answer` if it was ever a real NYT answer |
| `puzzles` | 1,996 | One answer per day, 2021-06-19 to 2026-12-05 |
| `word_features` | 14,855 | Frequency, vowels, repeated and rare letters, letter-position score, neighbor count |
| `human_results` | 358 | Daily player results for 2022 (MCM data), including `avg_tries` |
| `solvers` | 3 | random, greedy, entropy |
| `solver_runs` | 5,892 | Each solver's game on each answer word, with its guess path |
| `v_solver_difficulty` | 1,964 | One row per answer word, one column per solver |
| `v_model_input` | 358 | One row per 2022 puzzle: human outcome, word features and solver guesses (the input to steps 3 to 5) |

`solvers.py` should end with: random mean 4.78 guesses (88.6% solved in 6), greedy 4.48 (93.4%), entropy 4.00 (100%).

## Project structure

```
data/
  raw/                 input files (not modified by the scripts)
  cleaned/             CSV copies written by etl.py
  wordle.db            SQLite database (created by etl.py)
sql/
  schema.sql           table definitions
  views.sql            v_solver_difficulty and v_model_input
  check_neighbors.sql  SQL check of neighbor_count, used by etl.py validation
src/
  db.py                database layer: SQLite by default, PostgreSQL via DATABASE_URL
  etl.py               extract, clean, build features, load, validate
  solvers.py           random, greedy and entropy solvers
  eda.py               exploratory analysis and figures
  models.py            models, k-means tiers, human vs solver, time holdout
  figures.py           report figures
results/               CSV tables written by models.py
figures/               PNG figures written by eda.py and figures.py
requirements.txt
```
