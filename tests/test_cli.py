"""The command line contract: output, errors, and that --out is not written on an error."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def evaluate(path):
    r = run("evaluate", path)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_train_and_evaluate(tmp_path):
    out = tmp_path / "a.json"
    r = run("train", "--fee", 200, "--days", 500, "--seed", 1, "--out", out)
    assert r.returncode == 0, r.stderr
    res = evaluate(out)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in res
    assert res["days_trained"] == 500 and res["fee"] == 200 and res["seed"] == 1
    assert len(res["policy"]) == 11
    assert res["regret"] == pytest.approx(res["optimum"] - res["score"])


def test_cli_resume_equals_one_run(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert run("train", "--fee", 100, "--days", 300, "--seed", 4, "--out", a).returncode == 0
    assert run("train", "--fee", 100, "--days", 200, "--seed", 4, "--out", a, "--resume", a).returncode == 0
    assert run("train", "--fee", 100, "--days", 500, "--seed", 4, "--out", b).returncode == 0
    ra, rb = evaluate(a), evaluate(b)
    assert ra["q_sha256"] == rb["q_sha256"] and ra["days_trained"] == 500


def test_compare_prints_one_json_object():
    r = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert [x["route"] for x in res["routes"]] == ["order-up-to sweep", "value iteration", "Q-learning"]


def assert_clean_failure(r, out=None):
    assert r.returncode != 0
    assert r.stderr.strip()
    assert "Traceback" not in r.stderr
    if out is not None:
        assert not Path(out).exists()


@pytest.mark.parametrize("bad", [
    ["--fee", -1, "--days", 10, "--seed", 0],
    ["--fee", 0, "--days", 0, "--seed", 0],
    ["--fee", 0, "--days", 10, "--seed", -2],
    ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0],
    ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.5],
    ["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 2],
    ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0],
    ["--fee", "x", "--days", 10, "--seed", 0],
    ["--days", 10, "--seed", 0],
])
def test_bad_arguments(tmp_path, bad):
    out = tmp_path / "o.json"
    assert_clean_failure(run("train", *bad, "--out", out), out)


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "o.json"
    assert_clean_failure(run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", out,
                             "--resume", tmp_path / "nope.json"), out)
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"))


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "ck.json"
    assert run("train", "--fee", 50, "--days", 100, "--seed", 3, "--out", path).returncode == 0
    return path


def test_truncated_checkpoint(tmp_path, checkpoint):
    text = checkpoint.read_text()
    checkpoint.write_text(text[: len(text) // 2])
    out = tmp_path / "o.json"
    assert_clean_failure(run("train", "--fee", 50, "--days", 5, "--seed", 3, "--out", out,
                             "--resume", checkpoint), out)
    assert_clean_failure(run("evaluate", checkpoint))


def test_edited_checkpoint_is_detected(checkpoint):
    data = json.loads(checkpoint.read_text())
    data["body"]["days_trained"] += 1
    checkpoint.write_text(json.dumps(data))
    assert_clean_failure(run("evaluate", checkpoint))


def test_unknown_version(checkpoint):
    from shoplearn.checkpoint import _digest
    data = json.loads(checkpoint.read_text())
    data["body"]["version"] = 99
    data["sha256"] = _digest(data["body"])
    checkpoint.write_text(json.dumps(data))
    r = run("evaluate", checkpoint)
    assert_clean_failure(r)
    assert "version" in r.stderr


@pytest.mark.parametrize("extra", [
    ["--fee", 51, "--seed", 3], ["--fee", 50, "--seed", 4],
    ["--fee", 50, "--seed", 3, "--alpha", 0.4], ["--fee", 50, "--seed", 3, "--epsilon", 0.1],
    ["--fee", 50, "--seed", 3, "--half-life", "inf"],
])
def test_resume_mismatch(tmp_path, checkpoint, extra):
    out = tmp_path / "o.json"
    assert_clean_failure(run("train", *extra, "--days", 5, "--out", out, "--resume", checkpoint), out)


def test_failed_resume_does_not_touch_existing_out(checkpoint):
    before = checkpoint.read_bytes()
    r = run("train", "--fee", 99, "--seed", 3, "--days", 5, "--out", checkpoint, "--resume", checkpoint)
    assert_clean_failure(r)
    assert checkpoint.read_bytes() == before


def test_resume_with_matching_optional_settings(tmp_path, checkpoint):
    r = run("train", "--fee", 50, "--seed", 3, "--days", 5, "--out", tmp_path / "o.json",
            "--resume", checkpoint, "--alpha", 0.5, "--half-life", 50, "--epsilon", 0.2)
    assert r.returncode == 0, r.stderr
