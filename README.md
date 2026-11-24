# Writing samples and preference learning

Code for the CS329H proposal: Bayesian model inference, synthetic study
calibration, and the real data analysis with its diagnostics. No participant
data are included, and the analysis has only been run on made up data. The
settings are provisional, not frozen study decisions.

## Run

Use Python with NumPy and SciPy installed. Install this package with
`python3 -m pip install -e .`, or run it directly from this folder.

```sh
python3 -m unittest discover -s tests -v
python3 -m writing_preferences.simulation --output simulation_results/calibration.json
```

A small execution check, unsuitable for statistical conclusions:

```sh
python3 -m writing_preferences.simulation --participants 4 --order 7 --trials 2 --reference-trials 3 --bootstrap 4 --output simulation_results/smoke.json
```

On the current machine, `/usr/bin/python3` has NumPy and SciPy. The default
Homebrew `python3` does not. The supported minimum is Python 3.9.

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

`writing_preferences/simulation.py` generates 20 participants with 12 learning
and 20 test pairs by default. All participants in a study see the same pairs.
Their ideal points differ, and writing centers interpolate between the true
population center and individual ideal points, with adjustable measurement
noise. These centers represent the resulting average writing features; three
separate raw emails and rater measurements are not simulated.

Command arguments control writing signal, writing noise, true choice beta,
fitted beta, prior tau, quadrature order, and Monte Carlo effort. Lower true beta
makes responses noisier. The program runs the requested scenario and a scenario
with zero individual writing signal. Uninformative writing does not imply
exactly zero effect: its center and the estimated population center can have
different errors.

Each evaluation fits the penalized population center from other participants'
learning choices. Bootstrap samples refit those centers with participant
multiplicities, exclude every copy of the evaluated participant, and use that
person's own learning labels only once. The four conditions share tau and beta.
This simulation uses fixed hyperparameters. The proposal's nested selection of
tau and optional beta is not yet implemented, and calibration results do not
validate that future selection procedure.

The report contains benefit detection rate, a false positive rate only when the
reference effect is clearly nonnegative, and approximate interval coverage.
The reference effect is estimated using separate Monte Carlo studies and known
test choice probabilities. Its Monte Carlo standard error is reported. Coverage
is approximate because the reference is estimated. Bootstrap intervals are
conditional on the prepared stimulus set, while simulations vary stimuli
between studies. Increase the number of reference studies until their error is
small relative to the interval widths. Small trial counts give unstable rates;
zero observed detections does not establish a zero false positive rate.

The separate context diagnostic uses one synthetic user with two contextual
ideal points. It optimizes one global ideal point against the known choice
probabilities and reports excess expected log loss relative to the true reward.
Beta is fixed to its true value. This is a finite stimulus representation check,
not evidence about actual participants or a global optimum over every reward
model. With context strength zero, the gap should vanish.

## Before touching real choices

Run a grid of writing informativeness and response noise settings. Check
quadrature convergence and increase simulation trials and bootstrap counts.
Choose and record the settings, seed, decision rule, and timestamp before
fitting real responses. If collection has already occurred, describe that timing
accurately. Saving a JSON report does not itself freeze a preregistration.

## Study tables

`writing_preferences/data.py` reads three CSV files from one folder.

| File | Columns |
|---|---|
| `drafts.csv` | `pair_id`, `side` (A or B), `scenario`, `phase` (learn or test), `word_count`, `formality_r1`, `formality_r2`, `warmth_r1`, `warmth_r2` |
| `writing.csv` | `participant`, `email_id`, then the same five text columns |
| `choices.csv` | `participant`, `pair_id`, `presentation` (1, or 2 for a repeat), `chosen` (A or B) |

`chosen` is the draft's identity, not its screen position, so undo the left and
right randomization when exporting. Features are log word count and the two
raters' mean formality and warmth, standardized with the prepared drafts. The
loader also reports rater agreement and unanswered questions. The survey export
has to be reshaped into these tables; no converter for a specific survey tool
is included.

## Prior fitting and primary evaluation

`priors.py` fits the penalized population center and selects tau, and beta when
more than one candidate is given. `evaluation.py` scores the four conditions on
the original split and runs the participant bootstrap, refitting and retuning
in every resample. Only learning choices enter tuning. Test predictions use
first presentations; repeats are never used in the primary analysis.

Choices made here that the proposal leaves open:

- The 8 and 4 split of learning pairs is one random split, fixed by the seed
  and shared by all participants. The report lists the validation pairs.
- During validation the population center uses all 12 learning choices of the
  remaining participants.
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
a study that breaks the single ideal point assumption. With 20 participants,
1000 bootstrap resamples take roughly ten minutes on one core.

## Remaining work

1. Reshape the survey export and ratings into the three tables.
2. Run the simulation grid at adequate size and record tau and beta candidates,
   quadrature order, bootstrap count and seed before analyzing real responses.
3. The simulation still uses fixed hyperparameters, so it does not validate the
   tau selection that the real analysis performs.

Keep the original learning and test split for the primary analysis, and do not
change it after looking at the diagnostics.

## Verification performed

Twenty tests passed (eleven for the model core and simulation, nine for the
data pipeline) using `/usr/bin/python3 -W error
-m unittest discover -s tests -v`. A smoke run and a larger execution check both
completed. The larger run used 20 participants, quadrature order 11, 10 trials,
50 independent reference studies, and 50 bootstrap resamples per trial, in each
of two writing signal scenarios. Its output is `simulation_results/validation.json`.
These counts verify execution and are insufficient to fix study settings.

For one generated study at the default noise settings, changing quadrature order
from 11 to 21 changed every condition's mean log loss by less than 0.00001.
A stress case with tau 2, beta 2 and a distant prior had prediction differences
around 0.0012 between orders 25 and 35. Do not assume a single grid order is
accurate across all parameter settings.

The analysis command was dry run on `synthetic_data` (single ideal point) and on
a context dependent synthetic study. With context dependence the ideal point
model's excluded pair log loss rose from 0.48 to 0.64 and the length residuals
changed sign between scenarios, which is the pattern the diagnostics are meant
to expose. Parallel and single core bootstraps gave identical intervals.
