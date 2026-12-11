"""The product CLI surface is a classified surface.

Every parameter on the unified CLI carries a classification
(A keep on the product face / B internalize / C delete), and
later additions are classified as they land. This guard makes
that discipline mechanical:
it collects the live surface of every command the unified CLI
dispatches — iterating `pipeline.__main__.COMMANDS` itself, so
a new command is collected the moment it is dispatched — and
asserts the per-command counts below. Growing the surface
(a new command, flag, hidden flag, or positional) fails here
until the addition is classified and this table is updated
with it.

Collection follows the inventory method: each command runs in
a subprocess that registers every argparse parser its main()
builds for `--help`, then counts optional actions (excluding
the auto -h/--help), how many of them are help-suppressed,
and positional actions (excluding the subparsers
pseudo-action).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# command: (flags, hidden flags, positionals) — the classified
# surface. Update only together with a classification.
# batch carries 17 flags: `batch create --language` (the
# language pin) is classified A — a user-facing creation
# parameter of the language-pack seam, classified by the
# frozen language-pack design that assigns it to the seam's
# wiring stage.
EXPECTED = {
    "configure": (4, 0, 0),
    "profile": (3, 0, 1),
    "batch": (17, 1, 6),
    "inspect": (5, 0, 1),
    "verify": (19, 8, 0),
    "ontology": (24, 1, 7),
    "identity-freeze": (0, 0, 2),
    "search": (6, 0, 1),
    "serve": (6, 0, 0),
    "mcp": (4, 0, 0),
    "quickstart": (3, 0, 1),
}

_CHILD = r"""
import argparse, json, sys
mod_name, cmd, fixed = sys.argv[1], sys.argv[2], sys.argv[3:]
parsers = []
_orig_init = argparse.ArgumentParser.__init__
def _patched(self, *a, **kw):
    _orig_init(self, *a, **kw)
    parsers.append(self)
argparse.ArgumentParser.__init__ = _patched
sys.argv = ["pipeline " + cmd] + fixed + ["--help"]
try:
    mod = __import__(mod_name, fromlist=["main"])
    try:
        mod.main()
    except TypeError:
        mod.main(fixed + ["--help"])
except SystemExit:
    pass
seen = set()
flags = hidden = positionals = 0
for p in parsers:
    if id(p) in seen:
        continue
    seen.add(id(p))
    for act in p._actions:
        if isinstance(act, argparse._SubParsersAction):
            continue
        elif act.option_strings:
            if act.dest == "help":
                continue
            flags += 1
            if act.help is argparse.SUPPRESS:
                hidden += 1
        else:
            positionals += 1
print(json.dumps({"flags": flags, "hidden": hidden,
                  "positionals": positionals}))
"""


def _collect(mod_name: str, cmd: str, fixed: list[str]) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, mod_name, cmd, *fixed],
        capture_output=True, text=True, timeout=60, cwd=ROOT,
    )
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    assert lines, (
        f"surface collection failed for {cmd}: "
        f"{(out.stdout + out.stderr)[-400:]}")
    return json.loads(lines[-1])


def test_cli_surface_matches_classified_table() -> None:
    from pipeline.__main__ import COMMANDS

    assert set(COMMANDS) == set(EXPECTED), (
        "dispatch and classified table disagree on the command "
        f"set: dispatch-only {sorted(set(COMMANDS) - set(EXPECTED))}, "
        f"table-only {sorted(set(EXPECTED) - set(COMMANDS))} — "
        "classify the change and update the table")
    for name, (mod_name, _grp, _desc, fixed) in COMMANDS.items():
        got = _collect(mod_name, name, list(fixed))
        want = EXPECTED[name]
        assert (got["flags"], got["hidden"], got["positionals"]) == want, (
            f"{name}: surface is (flags {got['flags']}, hidden "
            f"{got['hidden']}, positionals {got['positionals']}), "
            f"classified table says {want} — classify the change "
            "and update the table")
