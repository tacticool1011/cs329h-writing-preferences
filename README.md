# Writing samples and preference learning

Code for the CS329H proposal: Bayesian model inference, synthetic study
calibration, and the real data analysis with its diagnostics. No participant
data are included, and the analysis has only been run on made up data. The
settings are provisional, not frozen study decisions.

## Run

Set up the environment with [uv](https://docs.astral.sh/uv/). The `.venv`
folder is ignored by git.

```sh
uv venv .venv
uv pip install -r requirements.txt
source .venv/bin/activate
```

Without uv, `python3 -m venv .venv` followed by
`.venv/bin/pip install -r requirements.txt` works too. Run the commands below
from this folder with the environment active.

```sh
python3 -m unittest discover -s tests -v
python3 -m writing_preferences.simulation --output simulation_results/calibration.json --jobs 4
```

A small execution check, unsuitable for statistical conclusions:

```sh
python3 -m writing_preferences.simulation --participants 4 --order 5 --trials 2 --reference-trials 2 --bootstrap 4 --writing-signals 0 0.8 --true-betas 1 --tuned-betas --output simulation_results/smoke.json
```

Both the simulation and the analysis show a progress bar with the time remaining,
and print timestamped log lines as each stage, simulated study or setting
finishes. These go to stderr, so redirecting stdout keeps only the results.

The supported minimum is Python 3.9.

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

## Before touching real choices

Run the simulation grid at adequate size. From it, choose and record the tau
candidates, whether to tune beta, quadrature order, bootstrap count, seed and
decision rule before fitting real responses. The plan was to fix these before
collection. If collection has already started, record when the settings were
fixed and say so accurately in the paper. Saving a JSON report does not itself
freeze a preregistration.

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

## Remaining work

1. Second rater's scores (`_r2` columns).
2. Run the simulation grid at adequate size and record tau and beta candidates,
   quadrature order, bootstrap count and seed before analyzing real responses.

Keep the original learning and test split for the primary analysis, and do not
change it after looking at the diagnostics.

## Verification performed

Thirty one tests pass (model core, simulation, and the data pipeline with its
design checks) with `python3 -W error -m unittest
discover -s tests -v`. A small simulation grid (two writing signals, both beta
arms, two trials, six resamples) and an analysis of `synthetic_data` with 20
resamples both completed. These counts verify execution only.

Earlier checks: for one generated study at the default noise settings, changing
quadrature order from 11 to 21 changed every condition's mean log loss by less
than 0.00001. A stress case with tau 2, beta 2 and a distant prior had
prediction differences around 0.0012 between orders 25 and 35. Do not assume a
single grid order is accurate across all parameter settings. With context
dependence in `synthetic_data`, the ideal point model's excluded pair log loss
rose from 0.48 to 0.64 and the length residuals changed sign between scenarios,
which is the pattern the diagnostics are meant to expose.
