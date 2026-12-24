"""Runtime state location for B2G diagnostics and adaptive state.

By default state is written next to the code. Set B2G_STATE_DIR to keep
diagnostic logs and learned reward state outside a read-only checkout.
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


def state_dir():
    raw = os.environ.get("B2G_STATE_DIR", "").strip()
    base = (Path(raw).expanduser() if raw else PACKAGE_DIR).resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base
