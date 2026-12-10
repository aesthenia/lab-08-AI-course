# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` for orders that do not fit) | saved, as base64 of the `<f8` bytes | this is what was learned; bytes keep it bit for bit, including `-inf` |
| visit count of every (state, action) pair | saved, same way | the step size `alpha / (1 + n / half_life)` depends on it |
| demand generator of the shop, stock and day in the 100-day episode | saved (`InventoryEnv.get_state()`) | the next demand and the end of the episode depend on them |
| exploration generator of the agent | saved (`bit_generator.state`) | ε-greedy's next random draw depends on it |
| the stock the next day starts with | saved | the loop continues from it |
| fee, seed, α, half-life, ε | saved | to check a resume and to keep using the same settings |
| total days trained | saved | `evaluate` reports it |
| format name, format version, SHA-256 of the content | saved | to refuse other files, old versions and damaged files |
| legality mask, model P and R, value iteration optimum | recomputed | they follow from the fee alone and are cheap to compute |
| greedy policy, score, regret, `q_sha256` | recomputed by `evaluate` | they follow from the table |

**Why not save only fee, seed and days and replay them?** Replaying would work only because the program is
deterministic, and it would cost the same time as all earlier sessions together: after 10 sessions of
100,000 days the 11th would first redo 1,000,000 days. It is also fragile: any change in numpy's random
generator, in the shop code or in my functions would silently give a different table, and the README asks
that the earlier days are not replayed. Saving the state makes a resume cost only the new days. A test
(`test_resume_does_not_replay_old_days`) checks that resuming for 20 days runs exactly 20 days.

Example from my run: `train --fee 200 --days 30000 --seed 0`, then `--resume` for 70,000 more days, gives
`q_sha256` `96f2927f…` — the same as one run of 100,000 days.

## 2. Tools and storage

- **Checkpoint format: JSON** (arrays as base64 bytes, plus a SHA-256 and a version number).
  Alternative: `numpy.savez` (.npz). I chose JSON because the random generator states are nested
  dicts with big integers that JSON stores directly, the file is readable with any text editor, and
  a checksum over the content catches damage that a binary format might load silently. Writing goes to a
  temporary file that is then renamed, so a crash never leaves half a checkpoint.
- **Command line library: `argparse`** (standard library). Alternative: `click`. `argparse` is enough for
  three subcommands, needs no extra dependency, and its `type=` functions let me check each range
  (for example `--alpha` in (0, 1]) with a clear message.
- **Test tool: `pytest`**. Alternative: `unittest`. pytest needs less code, has `tmp_path` for checkpoint
  files and `parametrize` for running one test over many bad arguments.
- **Dependency pinning: `requirements.txt`** with exact `==` versions (numpy 2.3.5, pytest 8.4.2),
  tested on Python 3.12. Alternative: `uv` with `uv.lock`. There are only two dependencies, and
  `pip install -r requirements.txt` works everywhere without installing another tool.
- **CI: GitHub Actions**, Python 3.12, on every push and pull request: installs the pins, runs pytest and a
  short train → resume → evaluate. Alternative: GitLab CI, but the repository is on GitHub.

## 3. Failure behaviour

All of these print `error: …` on standard error, exit with a non-zero code, show no traceback and do not
write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file does not exist | exit 1, "checkpoint … does not exist" | `test_missing_checkpoint` |
| truncated checkpoint (half a file) | exit 1, "damaged or truncated (not valid JSON)" | `test_truncated_checkpoint` |
| checkpoint edited by hand | exit 1, "checksum does not match" | `test_edited_checkpoint_is_detected` |
| unknown format version | exit 1, "format version … is not supported" | `test_unknown_version` |
| argument missing or out of range (fee < 0, days < 1, seed < 0, α, ε, half-life, not a number) | exit 2, argparse usage + message | `test_bad_arguments` |
| resume with other fee, seed, α, half-life or ε | exit 1, lists what does not match | `test_resume_mismatch` |
| failed resume onto the same file as `--out` | the old checkpoint stays unchanged | `test_failed_resume_does_not_touch_existing_out` |
| cannot write `--out` (folder missing, no permission) | exit 1, "cannot write …" | not tested |

**One failure the program does not handle:** two programs resuming from or writing the same checkpoint at the
same time. Both would continue from the same state and the last one to rename its file wins, so the days of
the other are lost without a message. Handling it would take a lock file next to the checkpoint (created
exclusively before training, removed after), and refusing to start while the lock exists.

## 4. AI-use declaration

I used Claude (an AI assistant by Anthropic) as a coding assistant for this lab.

- **Code it produced:** the package `shoplearn/` (`training.py`, `checkpoint.py`, `cli.py`, `__main__.py`);
  `learners.py` contains my own three functions from Lab 07.
- **Tests and CI:** Claude wrote `tests/` and `.github/workflows/tests.yml`.
- **Docs:** Claude drafted `README.md` and this `DESIGN.md`; I checked them against the program.
- **What I did:** created the repository from the template, ran the program and the tests on my computer,
  checked that resume gives the same `q_sha256` as one long run, and committed the work step by step.
  I went through the code so that I can explain how the checkpoint and the resume work.
