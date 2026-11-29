#!/usr/bin/env python3
"""MO-Net Schmitt trigger: Python trainer <-> browser engine parity.

Loads `engine/mo_hysteresis.js` (the exact bytes inlined in the HTML) in Node,
runs the same synthetic sequences through v4_08_train_mo.schmitt_states() and
compares every state tick.  This is the check that would have caught the old
`enter==stay` OR rule, the min_run=3 mismatch and the missing gap guard.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "scripts"))
from v4_08_train_mo import schmitt_states  # noqa: E402

RUNNER = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const ctx = vm.createContext({ Math, Number, isFinite, Infinity, NaN });
vm.runInContext(src, ctx);
const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = cases.map((c) => ctx.moSchmittStates(c.raws, c.times, c.enter, c.stay, c.gap_ms));
process.stdout.write(JSON.stringify(out));
"""


def main() -> int:
    t0 = 1_700_000_000_000
    m = 60_000
    cases = []

    def add(name, raws, times_min, enter, stay, gap_min=15):
        cases.append({
            "name": name,
            "raws": raws,
            "times": [t0 + int(x * m) for x in times_min],
            "enter": enter, "stay": stay, "gap_ms": gap_min * m,
        })

    add("clean_enter", [0.1, 0.2, 0.95, 0.96, 0.97, 0.3],
        [0, 5, 10, 15, 20, 25], 0.9, 0.5)
    add("stay_extends", [0.95, 0.95, 0.95, 0.6, 0.55, 0.49],
        [0, 5, 10, 15, 20, 25], 0.9, 0.5)
    add("gap_resets", [0.95, 0.95, 0.95, 0.95],
        [0, 5, 60, 65], 0.9, 0.5)
    add("gap_inside_triple", [0.95, 0.95, 0.95],
        [0, 30, 35], 0.9, 0.5)
    add("enter_eq_stay", [0.92, 0.92, 0.92, 0.91],
        [0, 5, 10, 15], 0.92, 0.92)
    # Regression for the audit bug: the old stateless "2x>=stay" branch could
    # OPEN an episode below the enter band.  A real Schmitt must stay off.
    add("stay_cannot_open", [0.60, 0.60, 0.60, 0.60],
        [0, 5, 10, 15], 0.90, 0.50)
    add("two_high_not_enough", [0.95, 0.95],
        [0, 5], 0.90, 0.50)
    add("nan_resets", [0.95, 0.95, 0.95, None, 0.95, 0.95, 0.95],
        [0, 5, 10, 15, 20, 25, 30], 0.9, 0.5)
    add("backwards_time", [0.95, 0.95, 0.95, 0.95],
        [0, 5, 10, 5], 0.9, 0.5)
    add("backwards_after_active", [0.95, 0.95, 0.95, 0.95, 0.95],
        [0, 5, 10, 15, 10], 0.9, 0.5)

    # Locked expectations, independent of both implementations: these are the
    # semantics, so Python and JS cannot drift together into the same bug
    # (the audit found both returning 0011 for `backwards_time`).
    expected_text = {
        "clean_enter": "000010",
        "stay_extends": "001110",
        "gap_resets": "0000",
        "gap_inside_triple": "000",
        "enter_eq_stay": "0010",
        "stay_cannot_open": "0000",
        "two_high_not_enough": "00",
        "nan_resets": "0010001",
        "backwards_time": "0010",
        "backwards_after_active": "00110",
    }

    expected = []
    for c in cases:
        times = np.asarray(c["times"], dtype="datetime64[ms]")
        st = schmitt_states(c["raws"], times, c["enter"], c["stay"],
                            gap_min=c["gap_ms"] / m)
        expected.append([bool(x) for x in st])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "runner.cjs").write_text(RUNNER)
        (td / "cases.json").write_text(json.dumps(cases))
        proc = subprocess.run(
            ["node", str(td / "runner.cjs"),
             str(V4 / "engine" / "mo_hysteresis.js"), str(td / "cases.json")],
            capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print("NODE FAILED\n" + proc.stderr)
        return 1
    js = json.loads(proc.stdout)

    fails = 0
    for c, py, jsv in zip(cases, expected, js):
        text = "".join("1" if x else "0" for x in py)
        want = expected_text.get(c["name"])
        ok = (py == jsv) and (want is None or text == want)
        if not ok:
            fails += 1
        print(f"{'PASS' if ok else 'FAIL'} {c['name']:<20} "
              f"py={''.join('1' if x else '0' for x in py)} "
              f"js={''.join('1' if x else '0' for x in jsv)}"
              + (f" want={want}" if want is not None else ""))
    print(f"\n{'PARITY HYSTERESIS OK' if fails == 0 else f'PARITY HYSTERESIS FAIL ({fails})'}"
          f"  cases={len(cases)}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
