"""Saving and loading a TrainState as a JSON file.

Arrays are stored as base64 of their little-endian float64 bytes, so the table comes back bit for bit
(including -inf). A SHA-256 of the content is stored too, so a damaged file is detected.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shoplearn.training import Settings, TrainState

FORMAT = "shoplearn-checkpoint"
VERSION = 1
SHAPE = (11, 11)


class CheckpointError(Exception):
    """The checkpoint is missing, damaged or of a version this program cannot read."""


def _encode(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f8").tobytes()).decode("ascii")


def _decode(text: str) -> np.ndarray:
    raw = base64.b64decode(text.encode("ascii"), validate=True)
    if len(raw) != SHAPE[0] * SHAPE[1] * 8:
        raise ValueError("array has the wrong size")
    return np.frombuffer(raw, dtype="<f8").reshape(SHAPE).astype(np.float64)


def _digest(body: dict) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_dict(ts: TrainState) -> dict:
    settings = asdict(ts.settings)
    settings["half_life"] = repr(float(settings["half_life"]))  # "inf" is not valid JSON as a number
    body = {
        "format": FORMAT, "version": VERSION, "settings": settings,
        "days_trained": ts.days_trained, "state": ts.state,
        "q": _encode(ts.q), "visits": _encode(ts.visits),
        "env_state": ts.env_state, "agent_rng_state": ts.agent_rng_state,
    }
    return {"body": body, "sha256": _digest(body)}


def from_dict(data: dict) -> TrainState:
    try:
        body = data["body"]
        if body.get("format") != FORMAT:
            raise CheckpointError("not a shoplearn checkpoint")
        if body.get("version") != VERSION:
            raise CheckpointError(f"checkpoint format version {body.get('version')!r} is not supported "
                                  f"(this program reads version {VERSION})")
        if data["sha256"] != _digest(body):
            raise CheckpointError("checkpoint is damaged (checksum does not match)")
        st = body["settings"]
        half_life = float(st["half_life"])
        if math.isnan(half_life):
            raise ValueError("half_life is NaN")
        settings = Settings(fee=int(st["fee"]), seed=int(st["seed"]), alpha=float(st["alpha"]),
                            half_life=half_life, epsilon=float(st["epsilon"]))
        return TrainState(settings, int(body["days_trained"]), _decode(body["q"]),
                          _decode(body["visits"]), dict(body["env_state"]),
                          dict(body["agent_rng_state"]), int(body["state"]))
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc})") from exc


def save(ts: TrainState, path: str | os.PathLike) -> None:
    """Write atomically: a temporary file next to ``path`` is renamed over it, so a crash never leaves half a file."""
    path = Path(path)
    text = json.dumps(to_dict(ts), indent=1)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(path: str | os.PathLike) -> TrainState:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint {path} does not exist")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} is damaged or truncated (not valid JSON)") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"checkpoint {path} is damaged")
    return from_dict(data)
