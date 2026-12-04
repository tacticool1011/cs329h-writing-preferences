# Can your writing reveal what you prefer?

Code, study materials, data and saved results for our CS329H project. We test
whether three short emails a person writes can serve as a prior on which email
drafts that person would choose to send. The model is a Bayesian Bradley Terry
model in which each person has an ideal point in a three feature style space
(length, formality and warmth).

Twenty participants each wrote three emails and answered 36 draft choices. The
writing prior did not improve predictions on the held out pairs after 12
choices, and before any choices it made them worse. Everything added after
those primary results were seen (the language model rater and predictor, the
direct tests of a link between writing and choices, and the simulated
participants) is exploratory and is labeled that way in the code and the paper.

## Quick start

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/) works too (`uv venv .venv`, then
`uv pip install -r requirements.txt`). The `.venv` folder is ignored by git.
Python 3.9 or newer is supported; the code was run on 3.9 and 3.14. Run every
command below from this folder with the environment active.

```sh
python -m unittest discover -s tests       # 34 tests, about 10 seconds
python -m writing_preferences.plots        # the paper's figures and tables, from the saved reports
python exploratory/tables.py               # the two exploratory tables, from the saved reports
python exploratory/rescue.py               # the seven direct link tests on the study data, 1 second
```

The main result, on a reduced number of bootstrap resamples (about 2 minutes on
4 cores):

```sh
python -m writing_preferences.analyze --data study_data --output results/scratch/quick.json --order 21 --check-order 31 --bootstrap 100 --jobs 4
```

It prints the log loss and accuracy of the four conditions and the two deltas.
Those match `plots/table_conditions.tex` exactly, because they do not depend
on the bootstrap. Only the intervals differ, since the paper uses 1000
resamples.

## Reproducing the paper

Every number in the paper comes from a JSON report in `results/`, and every
table and figure is built from those reports. The reports and the data they
were computed from are committed, so there are two levels of reproduction:
rebuild the tables and figures from the saved reports (seconds), or recompute
the reports from the data (minutes).

### Tables and figures from the saved reports

| Output in `plots/` | What it shows | Built by |
|---|---|---|
| `table_conditions.tex` | Log loss and accuracy of the four conditions | `plots.py` |
| `table_deltas.tex` | Delta after 12 choices and before feedback, both priors | `plots.py` |
| `table_oracle.tex` | Per person fits of the ideal point and flexible models | `plots.py` |
| `table_scenarios.tex` | Left out pair log loss and residuals by scenario | `plots.py` |
| `table_robustness.tex` | Human ratings against language model ratings | `plots.py` |
| `table_llm.tex`, `llm_accuracy.pdf` | Language model predictor with and without the emails | `plots.py` |
| `delta_per_participant.pdf` | Per participant change in log loss | `plots.py` |
| `writing_vs_ideal_point.pdf` | Writing center against the ideal point from 12 choices | `plots.py` |
| `summary.txt` | Other numbers quoted in the text | `plots.py` |
| `table_simulated.tex` | Link and deltas for participants and simulated participants | `exploratory/tables.py` |
| `table_tests.tex` | p values of the seven direct link tests on five datasets | `exploratory/tables.py` |

```sh
python -m writing_preferences.plots
python exploratory/tables.py
```

Both finish in a few seconds and rewrite the files above. The tables come out
byte for byte the same; the PDFs differ only in their creation date.
`exploratory/tables.py` also prints the remaining numbers quoted in the
exploratory section of the paper. `plots.py` names the command that creates
any report it cannot find. The one exception is the language model predictor's
report, `results/llm_writing_predictor.json`, which takes model calls to
rebuild: without it, `table_llm.tex`, `llm_accuracy.pdf` and one line of
`summary.txt` are skipped with a note and everything else is still written.

### Reports from the data

The steps are listed in the order they were run. Times are for a 14 core
laptop. All steps are seeded, and rerunning one on the same data gives the
same report: the link test reports are byte for byte identical, across Python
3.9 and 3.14 they differ by about 1e-16, and the analysis report does not
depend on `--jobs`.

1. Preprocessing, a few seconds. Builds `materials/drafts.csv` from the drafts
   and the study tables from the Google Forms exports. Both leave the committed
   tables unchanged. Details are under Real study data below.

   ```sh
   python materials/build_drafts_csv.py
   python materials/import_responses.py "study_data/CS 329H Survey (Responses) - Form Responses 1.csv" --swapped "study_data/CS 329H Survey (version B, drafts swapped) (Responses) - Form Responses 1.csv"
   ```

2. Primary analysis, about 8 minutes with `--jobs 8`. This is the report behind
   the conditions, deltas, oracle and scenario tables and the two participant
   figures.

   ```sh
   python -m writing_preferences.analyze --data study_data --output results/report_order21.json --order 21 --check-order 31 --jobs 8
   ```

   `results/report.json` is the first run of the same analysis at the default
   quadrature order of 11. Its convergence check showed the samples only
   condition had not converged (largest change 0.025 at the finer order), so
   the paper reports the order 21 run, where the largest change is 3.4e-05.

3. Language model ratings (exploratory). The first command needs model calls
   and wrote `study_data_llm_rater/`, which is committed; with `--from-tables`
   it makes no calls and only recomputes the comparison with the human
   ratings. The analysis then runs on those tables in about 8 minutes.

   ```sh
   python -m writing_preferences.llm_rater --from-tables
   python -m writing_preferences.analyze --data study_data_llm_rater --output results/report_llm_rater.json --order 21 --check-order 31 --jobs 8
   ```

4. Checks of the writing samples themselves (exploratory), 1 second.

   ```sh
   python -m writing_preferences.writing_checks
   ```

5. Language model predictor (exploratory). Needs model calls: 42 requests,
   one per participant and form version plus the control without emails.

   ```sh
   python -m writing_preferences.llm_predictor
   ```

6. Simulated participants (exploratory). The first two commands need model
   calls (1,600 requests, about 10 minutes with `--jobs 12 --rating-jobs 12`)
   and wrote `simulated_study/`, which is committed. The three analyses run on
   those tables and take 4 to 18 minutes each.

   ```sh
   python -m writing_preferences.simulated_participants --arms persona --participants 100
   python -m writing_preferences.simulated_participants --arms no_persona persona_style --participants 50
   python -m writing_preferences.analyze --data simulated_study/no_persona --output results/report_sim_no_persona.json --bootstrap 200 --jobs 8
   python -m writing_preferences.analyze --data simulated_study/persona --output results/report_sim_persona.json --bootstrap 200 --jobs 8
   python -m writing_preferences.analyze --data simulated_study/persona_style --output results/report_sim_persona_style.json --bootstrap 200 --jobs 8
   ```

7. Direct tests of a link between writing and choices (exploratory), 1 to 6
   seconds per dataset. The last command is the check that the tests keep
   their false positive rate and find a planted link (7 seconds).

   ```sh
   python exploratory/rescue.py
   python exploratory/rescue.py --data study_data_llm_rater --output results/exploratory_llm_rater.json
   python exploratory/rescue.py --data simulated_study/no_persona --embeddings results/embeddings_sim_no_persona.npz --output results/exploratory_sim_no_persona.json
   python exploratory/rescue.py --data simulated_study/persona --embeddings results/embeddings_sim_persona.npz --output results/exploratory_sim_persona.json
   python exploratory/rescue.py --data simulated_study/persona_style --embeddings results/embeddings_sim_persona_style.npz --output results/exploratory_sim_persona_style.json
   python exploratory/rescue.py --check
   ```

   Test 4 uses sentence embeddings of the emails and drafts. They are saved in
   `results/embeddings*.npz`, so nothing extra is needed. To recompute them,
   install the optional packages and run `exploratory/embed.py` (5 seconds per
   dataset once the model is downloaded). The model runs on this machine and
   no email text is sent anywhere.

   ```sh
   pip install -r requirements-optional.txt
   HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python exploratory/embed.py
   python exploratory/embed.py --writing simulated_study/persona/writing.csv --output results/embeddings_sim_persona.npz
   ```

   The first command downloads the model once; later runs work offline. The
   other two simulated groups follow the pattern of the last command.

8. Tables and figures, as above.

### Steps that call a language model

Steps 3, 5 and 6 send requests to Claude through the Claude Agent SDK, which
uses a local Claude Code login and needs Python 3.10 or newer:

```sh
pip install -r requirements-optional.txt
```

A language model does not give the same answer twice, so rerunning these steps
from scratch gives slightly different ratings, predictions and simulated
participants. What the paper reports is what those runs wrote, and that is
committed: `study_data_llm_rater/`, `simulated_study/` and the reports in
`results/`. Each script caches every response (`results/llm_rater_cache`,
`results/llm_cache`, `results/sim_cache`) and makes no calls when its cache is
complete. The caches are not committed. Without the SDK the scripts stop with
a message saying what to install.

To try the simulated participants on a small scale without touching the saved
study (8 requests for the participants and 24 for rating their emails):

```sh
python -m writing_preferences.simulated_participants --arms no_persona persona --participants 2 --output results/scratch/sim --cache results/scratch/sim_cache
```

## Repository layout

| Path | Contents |
|---|---|
| `writing_preferences/core.py` | The model: utility, choice probability, MAP fit and posterior quadrature |
| `writing_preferences/data.py` | Loads and validates the three study tables |
| `writing_preferences/priors.py` | Population center and selection of tau (and beta) |
| `writing_preferences/evaluation.py` | The four conditions, the relative prior arm and the participant bootstrap |
| `writing_preferences/diagnostics.py` | Per person oracle fits and repeat agreement |
| `writing_preferences/analyze.py` | Command that runs all of the above on a study folder and writes a report |
| `writing_preferences/simulation.py`, `synthetic.py` | Simulated studies for checking the design, and a made up study folder |
| `writing_preferences/plots.py` | Figures and tables from the saved reports |
| `writing_preferences/llm_rater.py`, `llm_predictor.py`, `writing_checks.py` | Exploratory: model ratings, model predictor, checks of the emails |
| `writing_preferences/simulated_participants.py` | Exploratory: language model participants taking the same survey |
| `exploratory/` | Exploratory: the seven direct link tests (`rescue.py`), embeddings (`embed.py`), their tables (`tables.py`) |
| `materials/` | Situations, drafts, survey order, the Google Forms script, the import script and the rating page |
| `study_data/` | The Google Forms exports and the three study tables with both raters' scores |
| `study_data_llm_rater/` | The same tables with the language model's ratings |
| `simulated_study/` | Tables for the three groups of simulated participants, with their own README |
| `results/` | Saved reports and embeddings |
| `plots/` | Figures and tables as they appear in the paper |
| `tests/` | Unit tests for the model core, the simulation and the data pipeline |

The baselines are conditions of the same evaluation, so they need no separate
code: the population prior with no choices, the population prior with 12
choices (comparisons only), and for the language model predictor a control run
that sees no emails.

The rest of this file is the reference for each part.

## Model core

`writing_preferences/core.py` implements utility `-0.5 * ||z - theta||^2`, the
Bradley Terry probability, a Gaussian prior, tensor Gauss Hermite posterior
quadrature, posterior predictive probabilities, and continuous MAP optimization.
Features must already be standardized; label 1 means draft A was selected.

The quadrature uses `order**3` nodes centered on the continuous MAP, with a
Gaussian proposal based on posterior curvature. Importance corrections preserve
the intended Gaussian prior and likelihood. A prior centered grid is available
with `adaptive=False`. Compare predictions at a finer order before relying on
any result, particularly with a broad prior or large beta. Numerical tests cover
specific regimes, not all possible datasets. MAP uses continuous optimization
rather than selecting the grid node with the largest integration weight.

## Simulation

`writing_preferences/simulation.py` checks the study design before any real
responses are collected. Each simulated study has 20 participants with 12
learning and 20 test pairs by default, and all participants see the same pairs.
Ideal points differ between people. Writing centers interpolate between the
population center and each ideal point, plus measurement noise. They stand for
the average of a person's three emails; separate emails and rater measurements
are not simulated.

Simulated studies run through the same code as the real analysis
(`priors.Tuner`, `evaluation.evaluate` and `evaluation.bootstrap`). The
population center is fitted from other participants. Tau is selected from 0.5,
1 and 2 on the 8 and 4 split of learning choices, and beta too when the tuned
arm is run. The participant bootstrap refits and retunes in every resample.

The command runs a grid over:

- writing informativeness (`--writing-signals`, where 0 means the writing
  carries no individual information),
- choice noise (`--true-betas`, where lower means noisier choices),
- beta handling: fixed at 1, and tuned over `--tuned-betas` (pass the flag
  with no values to skip the tuned arm),
- a shared gap between written and preferred length (`--writing-offsets`, in
  draft standard deviations; negative means everyone writes shorter emails in
  the survey than they prefer to send). The default runs 0 and -1.

Every rate is reported twice: for the proposal's writing prior
(`after_feedback`, `before_feedback`) and for the relative writing prior
(`relative_after_feedback`, `relative_before_feedback`), described under Prior
fitting below.

For every cell, for both the after-feedback and before-feedback comparisons,
the report gives:

- the benefit detection rate (interval entirely below zero),
- the false positive rate, which is the detection rate in cells where writing
  carries no individual information (writing signal 0),
- the harm detection rate (interval entirely above zero),
- the approximate coverage of the reference effect and the mean interval width.

Why the offset matters: the drafts have a geometric mean of about 96 words, so
a 40 word email typed into a survey standardizes to about -1.6 on length. In a
check of 40 simulated studies per setting, with writing signal 0.8, the true
after-feedback effect of the proposal's prior was -0.058 with no offset, -0.031
at offset -1 and -0.012 at offset -1.5. With writing signal 0 it became harmful
(+0.012 at offset -1.5). The relative prior's effect was -0.055 at every
offset. Without the offset dimension the simulation overstates the power of
the proposal's prior.

It also reports how often each tau and beta was selected. To help choose the
number of resamples, it reports how far the interval endpoints move between the
first half of the resamples and all of them.

Without `--drafts`, every simulated study draws random draft pairs. Pass
`--drafts path/to/drafts.csv` once the pairs are written and rated, so the
simulation uses the real pairs' features. How far apart the drafts in each pair
are drives how much each choice reveals, so this makes the detection rates
much more relevant to the actual study.

The reference effect averages the expected delta, scored against the known
choice probabilities, over independent simulated studies, and its Monte Carlo
standard error is reported. Coverage is approximate because the reference is
estimated. With random pairs, the bootstrap intervals are conditional on each
study's pairs while the reference averages over pairs; with `--drafts` both use
the same pairs. Small trial counts give unstable rates, and zero observed
detections does not establish a zero false positive rate.

Every simulated study, reference studies included, is an independent task. All
tasks from all cells go to one pool of `--jobs` worker processes, and each
worker runs a whole study, bootstrap included. Results do not depend on the
number of workers. Each cell needs reference studies plus trials times
(resamples + 1) study evaluations. On a 16 thread machine with `--jobs 16`, the
simulation ran about 8 to 9 evaluations per second before the relative arm was
added. The relative arm tunes separately and makes each evaluation roughly 75%
slower (about 3 per second on 8 workers with beta fixed). The default grid has
36 cells and is too large to run casually; a reduced grid is more practical:

```sh
python3 -m writing_preferences.simulation --drafts materials/drafts.csv --writing-signals 0 0.4 0.8 --writing-offsets 0 -1 --true-betas 1 --tuned-betas --trials 30 --reference-trials 40 --bootstrap 200 --jobs 8 --output simulation_results/calibration.json
```

That is 6 cells and about 36,000 evaluations, a few hours on 8 workers.
`--drafts` needs every draft rated; leave it out to use random pairs.

The separate context diagnostic uses one synthetic user with two contextual
ideal points. It optimizes one global ideal point against the known choice
probabilities and reports excess expected log loss relative to the true reward.
This is a finite stimulus representation check, not evidence about actual
participants. With context strength zero, the gap vanishes.

## Settings of the reported run

The reported analysis uses the defaults of `analyze.py`: tau chosen from 0.5, 1
and 2, beta fixed at 1, seed 329 and 1000 bootstrap resamples. The quadrature
order was raised from 11 to 21 after the convergence check described under
Reproducing the paper. Both reports are kept. No full size run of the
simulation grid above is saved in this repository; the simulation code and its
small execution checks are included as they are.

## Study tables

`writing_preferences/data.py` reads three CSV files from one folder.

| File | Columns |
|---|---|
| `drafts.csv` | `pair_id`, `side` (A or B), `scenario`, `phase` (learn or test), `word_count`, `formality_r1`, `formality_r2`, `warmth_r1`, `warmth_r2` |
| `writing.csv` | `participant`, `email_id`, `scenario` (the writing prompt), then the same five text columns |
| `choices.csv` | `participant`, `pair_id`, `presentation` (1, or 2 for a repeat), `position` (the question's place in that person's survey, 1 to 36), `chosen` (A or B) |

`chosen` is the draft's identity, not its screen position, so undo the left and
right randomization when exporting. Features are log word count and the two
raters' mean formality and warmth, standardized with the prepared drafts. The
loader also reports rater agreement and unanswered questions.
`materials/import_responses.py` builds these tables from the Google Forms
export (see Real study data below).

The loader checks the study design and stops with a `DesignError` when the
tables differ from it:

- 12 learning and 20 test pairs,
- three emails per participant,
- four repeated questions per participant, all on test pairs, each separated
  from its first presentation by at least eight other questions,
- different scenarios for the writing tasks, the learning pairs and the test
  pairs.

To analyze tables that deviate anyway, pass `--allow-design-deviations`. The
deviations are then listed in the report. Unanswered questions are reported but
do not count as deviations.

## Prior fitting and primary evaluation

`priors.py` fits the penalized population center and selects tau, and beta when
more than one candidate is given. `evaluation.py` scores the four conditions on
the original split and runs the participant bootstrap, refitting and retuning
in every resample. Only learning choices enter tuning. Test predictions use
first presentations; repeats are never used in the primary analysis.

### Relative writing prior (sensitivity analysis)

The proposal standardizes each person's emails with the prepared drafts and
uses the result as the prior center. If everyone writes short emails in the
survey, that center says everyone prefers the shortest drafts. The relative
writing prior removes anything shared by all participants: its center is the
population center plus the difference between the person's writing and the
other participants' average writing.

It is run as a complete second arm. It selects its own tau and beta with the
relative center in place of the writing center, and is compared with
population and comparisons only conditions fitted at those settings. Results
appear under keys starting with `relative_`. The primary analysis is untouched:
its numbers were checked to be identical before and after this arm was added.
This arm was added before any responses were collected, after the simulation
showed the proposal's prior was sensitive to a shared length gap. Report both.

The data summary also gives `writing_centers_on_draft_scale`, the mean and
spread of participants' writing on the drafts' scale, which shows the size of
any shared gap.

Choices made here that the proposal leaves open:

- The 8 and 4 split of learning pairs is one random split, fixed by the seed
  and shared by all participants. The report lists the validation pairs.
- During validation the population center uses all 12 learning choices of the
  remaining participants.
- Ties go to tau 1. If 0.5 and 2 tie without 1, 0.5 is chosen.
- Beta is fixed at 1 unless several values are passed with `--betas`.
- The diagnostics' penalty defaults to 1 and is not tuned.

## Diagnostics

`diagnostics.py` holds the checks added after instructor feedback. They are fit
on first answers to all 32 pairs, see test labels, and are reported apart from
the primary comparison.

- Ideal point model with a free beta, fitted in sample and by excluding each
  predicted pair.
- A six coefficient model that relaxes the distance rule, under the same
  evaluation. The ideal point model is a special case of it.
- Repeat agreement with a participant bootstrap interval, plus a converted
  figure that depends on stated assumptions.
- Excluded pair log loss and signed residuals by scenario, as exploration.

## Running the analysis

```sh
python3 -m writing_preferences.synthetic --output synthetic_data --seed 7
python3 -m writing_preferences.analyze --data synthetic_data --output synthetic_results/report.json --jobs 4
```

`synthetic_data` is made up and carries a `SYNTHETIC.txt` marker; reports from
it are labeled synthetic. Add `--context 1.5` to the first command to generate
a study that breaks the single ideal point assumption, or `--writing-offset
-1.5` for one where everyone writes shorter emails than they prefer. With 20
participants, 1000 bootstrap resamples take roughly half an hour on one core,
or several minutes with `--jobs 4`.

## Real study data

The study materials are in `materials/`: the situations and writing prompts
(`situations.md`), the 64 drafts (`drafts.md`, built into `drafts.csv` by
`build_drafts_csv.py`), the survey question order (`survey_order.csv`) and the
script that built the Google Form (`google_forms_survey.gs`). The responses
are in `study_data/`.

1. Import the Google Forms exports. Version B of the form showed every pair
   with Draft 1 and Draft 2 swapped, so its export is passed with `--swapped`:

   ```sh
   .venv/bin/python materials/import_responses.py \
       "study_data/CS 329H Survey (Responses) - Form Responses 1.csv" \
       --swapped "study_data/CS 329H Survey (version B, drafts swapped) (Responses) - Form Responses 1.csv"
   ```

   This writes `choices.csv`, `writing.csv` (the emails, to be rated) and a copy
   of `materials/drafts.csv` into `study_data/`. Participants become p01 to p20
   in submission order. Running it again keeps ratings already entered.

2. Rate formality and warmth in the browser. Each rater runs

   ```sh
   .venv/bin/python materials/rate.py --rater 1   # Elvin; Andrew uses --rater 2
   ```

   and opens http://localhost:8329. The page shows the 64 drafts and 60 emails
   one at a time in a random order of the rater's own, never shows the other
   rater's scores, and saves every click into that rater's columns of
   `materials/drafts.csv` and `study_data/writing.csv`. Keys `1` to `5` rate
   formality then warmth, the arrow keys move, and any score can be changed by
   clicking another number. Stop the server with Ctrl+C; ratings are already
   saved. Do not save either CSV from a spreadsheet while the page is running.
   Raters should not look at `materials/design.md`.

3. Run step 1 again so `study_data/drafts.csv` has the ratings, then analyze:

   ```sh
   .venv/bin/python -m writing_preferences.analyze --data study_data --output results/report.json --jobs 4
   ```

## Verification performed

Thirty four tests pass (model core, simulation, and the data pipeline with its
design checks) with `python -W error -m unittest discover -s tests -v`.

The reproduction steps above were followed in a fresh clone with a new
environment, on Python 3.14 and again on 3.9 for everything that makes no
model calls. The tests passed, the tables came out byte for byte the same as
the committed ones, the five link test reports were identical, the saved
embeddings were recomputed exactly, and rerunning the primary analysis and
one simulated group's analysis gave the committed reports, number for number. The steps that call a language model were not rerun
from scratch.

Earlier checks: for one generated study at the default noise settings, changing
quadrature order from 11 to 21 changed every condition's mean log loss by less
than 0.00001. A stress case with tau 2, beta 2 and a distant prior had
prediction differences around 0.0012 between orders 25 and 35. Do not assume a
single grid order is accurate across all parameter settings. With context
dependence in `synthetic_data`, the ideal point model's excluded pair log loss
rose from 0.48 to 0.64 and the length residuals changed sign between scenarios,
which is the pattern the diagnostics are meant to expose.
