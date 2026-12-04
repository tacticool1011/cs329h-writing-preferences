# Can your writing reveal what you prefer?

Code, study materials, data and saved results for our CS329H project. We test
whether three short emails a person writes can serve as a prior on which email
drafts that person would choose to send, using a Bayesian Bradley Terry model
with an ideal point in a three feature style space (length, formality, warmth).

Twenty participants each wrote three emails and answered 36 draft choices. The
writing prior did not clearly improve predictions after 12 choices, and before
any choices it made them worse. Everything added after those primary results
were seen is exploratory and is labeled that way in the code and the paper.

## Setup

Python 3.9 or newer (run on 3.9 and 3.14). No GPU is needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run every command below from this folder with the environment active.

## Reproduce the results

All data and every saved report are committed, so there are two levels.

### 1. Rebuild the tables and figures from the saved reports (seconds)

```sh
python -m unittest discover -s tests       # 34 tests, about 10 seconds
python -m writing_preferences.plots        # tables and figures of the main text
python exploratory/tables.py               # the two tables on link tests and simulated participants
```

The tables come out byte for byte the same as the committed ones in `plots/`.
The PDFs differ only in their creation date.

### 2. Recompute the reports from the data (minutes)

Times are for a 14 core laptop. Every step is seeded and gives the same report
when rerun; the result does not depend on `--jobs`.

```sh
# Primary analysis: four conditions, both deltas, oracle checks. About 8 minutes.
python -m writing_preferences.analyze --data study_data --output results/report_order21.json --order 21 --check-order 31 --jobs 8

# Interval for the three feature accuracy difference (exploratory). About 8 minutes.
python -m writing_preferences.accuracy_interval --jobs 8

# The same analysis with the language model's ratings (exploratory). About 8 minutes.
python -m writing_preferences.llm_rater --from-tables
python -m writing_preferences.analyze --data study_data_llm_rater --output results/report_llm_rater.json --order 21 --check-order 31 --jobs 8

# Checks of the writing samples (exploratory). 1 second.
python -m writing_preferences.writing_checks

# Simulated participants (exploratory). 4 to 18 minutes each.
python -m writing_preferences.analyze --data simulated_study/no_persona --output results/report_sim_no_persona.json --bootstrap 200 --jobs 8
python -m writing_preferences.analyze --data simulated_study/persona --output results/report_sim_persona.json --bootstrap 200 --jobs 8
python -m writing_preferences.analyze --data simulated_study/persona_style --output results/report_sim_persona_style.json --bootstrap 200 --jobs 8

# Seven direct tests of a link between writing and choices (exploratory). 1 to 6 seconds each.
python exploratory/rescue.py
python exploratory/rescue.py --data study_data_llm_rater --output results/exploratory_llm_rater.json
python exploratory/rescue.py --data simulated_study/no_persona --embeddings results/embeddings_sim_no_persona.npz --output results/exploratory_sim_no_persona.json
python exploratory/rescue.py --data simulated_study/persona --embeddings results/embeddings_sim_persona.npz --output results/exploratory_sim_persona.json
python exploratory/rescue.py --data simulated_study/persona_style --embeddings results/embeddings_sim_persona_style.npz --output results/exploratory_sim_persona_style.json
python exploratory/rescue.py --check       # false positive rate and planted link check, 7 seconds
```

Then rebuild the tables and figures as in level 1.

For a faster look at the main result, lower the number of bootstrap resamples
(about 2 minutes on 4 cores). The log loss, accuracy and deltas match the paper
exactly; only the intervals differ, since the paper uses 1000 resamples.

```sh
python -m writing_preferences.analyze --data study_data --output results/scratch/quick.json --order 21 --check-order 31 --bootstrap 100 --jobs 4
```

### Which script produces which result

| Output in `plots/` | In the paper | Built by | From |
|---|---|---|---|
| `table_conditions.tex`, `table_deltas.tex` | Conditions and deltas | `plots.py` | `results/report_order21.json` |
| `table_oracle.tex`, `table_scenarios.tex` | Oracle fits, residuals by situation | `plots.py` | `results/report_order21.json` |
| `writing_vs_ideal_point.pdf`, `delta_per_participant.pdf` | Participant figures | `plots.py` | `results/report_order21.json` |
| `table_llm.tex`, `llm_accuracy.pdf` | Full text prediction | `plots.py` | `results/llm_writing_predictor.json`, `results/accuracy_interval.json` |
| `table_robustness.tex` | Human and model ratings | `plots.py` | `results/report_llm_rater.json`, `results/llm_rater_agreement.json` |
| `summary.txt` | Other numbers quoted in the text | `plots.py` | all of the above, `results/writing_checks.json` |
| `table_simulated.tex`, `table_tests.tex` | Link tests, simulated participants | `exploratory/tables.py` | `results/exploratory_*.json`, `results/report_sim_*.json` |

## Data

Everything needed is in the repository; nothing has to be downloaded.

| Folder | Contents |
|---|---|
| `study_data/` | The two Google Forms exports and the three study tables (`drafts.csv`, `writing.csv`, `choices.csv`) with both raters' scores |
| `study_data_llm_rater/` | The same tables with the language model's ratings |
| `simulated_study/` | Tables for the three groups of simulated participants, with their own README |
| `materials/` | Situations, the 64 drafts, the survey order and the Google Form script |

The study tables are built from the raw exports by two scripts. Rerunning them
leaves the committed tables unchanged.

```sh
python materials/build_drafts_csv.py
python materials/import_responses.py "study_data/CS 329H Survey (Responses) - Form Responses 1.csv" --swapped "study_data/CS 329H Survey (version B, drafts swapped) (Responses) - Form Responses 1.csv"
```

Formality and warmth were then rated by hand with `materials/rate.py`, a local
web page that shows each rater the texts in a random order without the other
rater's scores. The table columns are described at the top of
`writing_preferences/data.py`, which also validates the study design and stops
with a one line message when a table is missing or malformed.

The simulated participants use 100 personas from
[Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA)
(NVIDIA, CC BY 4.0), saved in `simulated_study/personas.json`. To try the
pipeline on made up data (about 1 minute):

```sh
python -m writing_preferences.synthetic --output results/scratch/synthetic --seed 7
python -m writing_preferences.analyze --data results/scratch/synthetic --output results/scratch/synthetic_report.json --bootstrap 100 --jobs 4
```

## Steps that call a language model

The model ratings, the full text predictor and the simulated participants were
made with Claude through the Claude Agent SDK. A language model does not give
the same answer twice, so these steps cannot be reproduced exactly. What the
paper reports is what those runs wrote, and that is committed
(`study_data_llm_rater/`, `simulated_study/`, `results/llm_writing_predictor.json`).
Nothing above needs a model call.

To run them anyway (Python 3.10 or newer and a local Claude Code login):

```sh
pip install -r requirements-optional.txt
python -m writing_preferences.llm_rater             # 248 requests
python -m writing_preferences.llm_predictor         # 42 requests
python -m writing_preferences.simulated_participants --arms no_persona persona --participants 2 --output results/scratch/sim --cache results/scratch/sim_cache   # small trial, 32 requests
```

The optional requirements also include `sentence-transformers`, used only by
`exploratory/embed.py` to recompute the saved embeddings in `results/`. That
model runs locally.

## Repository layout

| Path | Contents |
|---|---|
| `writing_preferences/core.py` | The model: utility, choice probability, MAP fit, posterior quadrature |
| `writing_preferences/data.py` | Loads and validates the study tables |
| `writing_preferences/priors.py` | Population center and selection of the prior spread |
| `writing_preferences/evaluation.py` | The four conditions, the relative prior and the participant bootstrap |
| `writing_preferences/diagnostics.py` | Per person oracle fits and repeat agreement |
| `writing_preferences/analyze.py` | Runs all of the above on a study folder and writes a report |
| `writing_preferences/plots.py` | Figures and tables from the saved reports |
| `writing_preferences/simulation.py`, `synthetic.py` | Design simulation and a made up study folder |
| `writing_preferences/accuracy_interval.py`, `writing_checks.py` | Exploratory: accuracy interval, checks of the emails |
| `writing_preferences/llm_rater.py`, `llm_predictor.py`, `simulated_participants.py` | Exploratory: the steps that call a language model |
| `exploratory/` | Exploratory: link tests (`rescue.py`), embeddings (`embed.py`), their tables (`tables.py`) |
| `materials/`, `study_data/`, `study_data_llm_rater/`, `simulated_study/` | Study materials and data (see Data) |
| `results/` | Saved reports and embeddings |
| `plots/` | Figures and tables as generated for the paper |
| `tests/` | Unit tests for the model core, the simulation and the data pipeline |

The baselines are conditions of the same evaluation and need no separate code:
the population prior with no choices, the population prior with 12 choices, and
for the full text predictor a control run that sees no emails.

## Settings and seeds

The reported analysis uses prior spreads 0.5, 1 and 2, beta fixed at 1, 1000
bootstrap resamples, quadrature order 21 and seed 329, which fixes the
bootstrap draws and the validation split. `results/report.json` is the first
run at order 11; its convergence check moved one condition's log loss by 0.025,
so the paper reports the order 21 run, where the largest change at order 31 is
3.4e-05. The simulated groups use 200 resamples and order 11. The link tests
use 20,000 shuffles with seed 329.

`writing_preferences/simulation.py` holds the design simulation planned before
collection (`python -m writing_preferences.simulation --help`). Only small
checks of it were run; no full size run is saved here.
