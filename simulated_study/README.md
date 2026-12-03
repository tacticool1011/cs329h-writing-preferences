# Simulated participants

Nothing in this folder is participant data. These are language model
participants taking the same survey as the real study, made with
`writing_preferences/simulated_participants.py` after the human results were
seen. Treat every analysis of them as exploratory.

| Folder | Participants | Who they are |
|---|---|---|
| `no_persona` | 50 | The same instructions every time (negative control) |
| `persona` | 100 | A synthetic person, with no mention of email style |
| `persona_style` | 50 | The first 50 of those people plus a randomly drawn email style (positive control) |

Each folder has the same three tables as `study_data`, a `SYNTHETIC.txt` marker
so reports are labeled, and `participants.json` with each participant's form
version, persona id and (for `persona_style`) the planted style levels.

Emails and choices were produced by `claude-sonnet-5-5` in two separate calls
per participant that share only the description of the person. Emails were
rated by `claude-opus-5-5` (two passes), and `drafts.csv` is the copy rated by
the same model in `study_data_llm_rater`.

## Persona source

`personas.json` holds 100 rows of
[nvidia/Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA),
released by NVIDIA under CC BY 4.0. The people described are synthetic. Rows
were taken in a fixed random order (seed 329), skipping anyone under 18, and
only the fields used in the prompt were kept.
