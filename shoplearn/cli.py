"""Command line: train, evaluate, compare."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

from lab08_core import compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy
from shoplearn import GAMMA
from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Settings, new_state, params_for, train


class UsageError(Exception):
    """A wrong argument or a resume whose settings do not match."""


class Parser(argparse.ArgumentParser):
    def error(self, message):  # short message, exit code 2, no traceback
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        sys.exit(2)


# --- argument types: each raises ArgumentTypeError with a readable message ---------------------

def _int(text, low, name):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{name} must be an integer, got {text!r}")
    if value < low:
        raise argparse.ArgumentTypeError(f"{name} must be >= {low}, got {value}")
    return value


def _float(text, name):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{name} must be a number, got {text!r}")
    if math.isnan(value):
        raise argparse.ArgumentTypeError(f"{name} must not be NaN")
    return value


def fee_type(t): return _int(t, 0, "--fee")
def days_type(t): return _int(t, 1, "--days")
def seed_type(t): return _int(t, 0, "--seed")


def n_seeds_type(t): return _int(t, 2, "--n-seeds")


def alpha_type(t):
    v = _float(t, "--alpha")
    if not 0 < v <= 1:
        raise argparse.ArgumentTypeError(f"--alpha must be in (0, 1], got {t}")
    return v


def half_life_type(t):
    v = _float(t, "--half-life")
    if not v > 0:
        raise argparse.ArgumentTypeError(f"--half-life must be > 0 (inf allowed), got {t}")
    return v


def epsilon_type(t):
    v = _float(t, "--epsilon")
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError(f"--epsilon must be in [0, 1], got {t}")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = Parser(prog="python -m shoplearn", description="Q-learning for the Lab 07 shop, with checkpoints.")
    sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)

    t = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    t.add_argument("--fee", type=fee_type, required=True)
    t.add_argument("--days", type=days_type, required=True)
    t.add_argument("--seed", type=seed_type, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha", type=alpha_type)
    t.add_argument("--half-life", type=half_life_type)
    t.add_argument("--epsilon", type=epsilon_type)

    e = sub.add_parser("evaluate", help="print the score of a checkpoint as JSON")
    e.add_argument("file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07 and print JSON")
    c.add_argument("--fee", type=fee_type, required=True)
    c.add_argument("--days", type=days_type, required=True)
    c.add_argument("--n-seeds", type=n_seeds_type, required=True)
    return p


# --- commands --------------------------------------------------------------------------------

def cmd_train(args) -> None:
    defaults = Settings(fee=args.fee, seed=args.seed)
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume is None:
        settings = Settings(args.fee, args.seed,
                            *(given[k] if given[k] is not None else getattr(defaults, k)
                              for k in ("alpha", "half_life", "epsilon")))
        ts = new_state(settings)
    else:
        ts = load(args.resume)
        saved = ts.settings
        wrong = []
        if args.fee != saved.fee:
            wrong.append(f"--fee {args.fee} (checkpoint has {saved.fee})")
        if args.seed != saved.seed:
            wrong.append(f"--seed {args.seed} (checkpoint has {saved.seed})")
        for key, value in given.items():
            if value is not None and value != getattr(saved, key):
                wrong.append(f"--{key.replace('_', '-')} {value} (checkpoint has {getattr(saved, key)})")
        if wrong:
            raise UsageError("resume settings do not match the checkpoint: " + "; ".join(wrong))
    ts = train(ts, args.days)
    try:
        save(ts, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out}: {exc}") from exc
    print(f"trained {args.days} days (total {ts.days_trained}), saved to {args.out}", file=sys.stderr)


def q_sha256(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args) -> None:
    ts = load(args.file)
    params = params_for(ts.settings)
    policy = greedy_policy(ts.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    s = ts.settings
    print(json.dumps({
        "days_trained": ts.days_trained, "fee": s.fee, "seed": s.seed,
        "alpha": s.alpha, "half_life": repr(float(s.half_life)), "epsilon": s.epsilon,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(ts.q),
    }))


def cmd_compare(args) -> None:
    params = params_for(Settings(fee=args.fee, seed=0))
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_mean": r["score_mean"], "score_sd": r["score_sd"]} for r in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    commands = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}
    try:
        commands[args.command](args)
    except (CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
