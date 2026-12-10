# shoplearn — a Q-learning shop manager that remembers

Lab 08, CSS4007 Artificial Intelligence, Narxoz University.

The Lab 07 shop orders stock every morning. `shoplearn` trains a Q-learning agent for it, **saves
everything it needs in a checkpoint**, and can continue in a new session exactly where it stopped:
training A days and then B more days gives the same Q table, bit for bit, as A + B days in one run.

## Install (Python 3.12)

From a fresh clone, in the repository root:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

The only dependencies are `numpy` and `pytest`, pinned in `requirements.txt`.

## Train, continue, evaluate

```bash
# train 30,000 days with a delivery fee of 200 tenge, seed 0
python -m shoplearn train --fee 200 --days 30000 --seed 0 --out ck.json

# continue the same run for 70,000 more days (the earlier days are not replayed)
python -m shoplearn train --fee 200 --days 70000 --seed 0 --resume ck.json --out ck.json

# score the greedy policy of the table against value iteration
python -m shoplearn evaluate ck.json
```

`evaluate` prints one JSON object with `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`,
`policy` (order for stock 0..10) and `q_sha256` (hash of the table). The checkpoint after the two
commands above has the same `q_sha256` as one run of `--days 100000`.

Optional training settings: `--alpha` (default 0.5, in (0, 1]), `--half-life` (default 50, `inf` = constant
step size), `--epsilon` (default 0.2, in [0, 1]). When resuming, `--fee` and `--seed` must be given and
must match the checkpoint; the optional settings are taken from the checkpoint and, if given, must match.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Run the tests

```bash
python -m pytest
```

The tests are also run by GitHub Actions on every push (`.github/workflows/tests.yml`).

## Errors

A missing, damaged or truncated checkpoint, an unknown checkpoint version, a wrong argument, or a resume
whose settings do not match: the program prints a short message on standard error, exits with a non-zero
code, and does not write `--out`.

## Layout

```
lab08_core.py          the shop, the three routes and the checks (supplied, unchanged)
shoplearn/
  learners.py          my Lab 07 functions: bellman_backup, epsilon_greedy, q_update
  training.py          the Q-learning loop with a state that can be saved and continued
  checkpoint.py        saving and loading that state (JSON, with a checksum and a version)
  cli.py               the command line: train, evaluate, compare
  __main__.py          python -m shoplearn
tests/                 pytest tests
DESIGN.md              design notes
```
