#!/usr/bin/env python
"""Read ci/matrix.tsv.

    matrix.py list [--tier core|full] [--json]   row ids (JSON: GitHub matrix)
    matrix.py args ID CODE                       runtest.sh arguments of a row
    matrix.py get ID COLUMN                      one cell of a row
    matrix.py rows --code CODE [--tier ...]      ids the gate admits for CODE
    matrix.py label CODE                         CODE's name (runtest.sh support)

The core tier is the core rows; the full tier is every row. CODE is the
runtest.sh code number. `rows` asks `RUNTEST_GATE_ONLY=1 runtest.sh` for each
row and drops the rows whose skip column names the code.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX = os.path.join(ROOT, "ci", "matrix.tsv")
COLUMNS = ("id", "test", "nsmooth", "nres", "distrib", "regtol", "tier",
           "flags", "skip", "extra", "render")


def load(path=MATRIX):
    rows, header = [], None
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cells = [c.strip() for c in line.rstrip("\n").split("\t")]
            if header is None:
                header = tuple(cells)
                if header != COLUMNS:
                    sys.exit(f"{path}: header {header} != {COLUMNS}")
                continue
            if len(cells) != len(COLUMNS):
                sys.exit(f"{path}: row {cells[0]!r} has {len(cells)} columns, "
                         f"want {len(COLUMNS)}")
            row = {k: ("" if v == "-" else v) for k, v in zip(COLUMNS, cells)}
            row["skip"] = [s for s in row["skip"].split(",") if s]
            rows.append(row)
    ids = [r["id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"{path}: duplicate ids {sorted(dup)}")
    return rows


def select(rows, tier):
    return [r for r in rows if tier == "full" or r["tier"] == "core"]


def runtest_args(row, code):
    """[flags] test nsmooth nres distrib code [vm extra]"""
    args = shlex.split(row["flags"]) + [row["test"], row["nsmooth"],
                                        row["nres"], row["distrib"], str(code)]
    if row["extra"]:
        args += ["0", row["extra"]]
    return args


def code_labels():
    """{code number: CODE_LABEL} from `runtest.sh support`."""
    out = subprocess.run(["bash", os.path.join(ROOT, "runtest.sh"), "support"],
                         capture_output=True, text=True, cwd=ROOT).stdout
    return {int(p[0]): p[1] for p in (ln.split() for ln in out.splitlines())
            if len(p) >= 2 and p[0].isdigit()}


def code_label(code):
    label = code_labels().get(int(code))
    if label is None:
        sys.exit(f"unknown code {code} (see runtest.sh support)")
    return label


def gate(row, code):
    env = dict(os.environ, RUNTEST_GATE_ONLY="1")
    cmd = ["bash", os.path.join(ROOT, "runtest.sh")] + runtest_args(row, code)
    return subprocess.run(cmd, env=env, cwd=ROOT, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--tier", choices=("core", "full"), default="core")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("args")
    p.add_argument("id")
    p.add_argument("code", type=int)
    p = sub.add_parser("get")
    p.add_argument("id")
    p.add_argument("column", choices=COLUMNS)
    p = sub.add_parser("label")
    p.add_argument("code", type=int)
    p = sub.add_parser("rows")
    p.add_argument("--code", type=int, required=True)
    p.add_argument("--tier", choices=("core", "full"), default="core")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "label":
        print(code_label(a.code))
        return 0
    rows = load()
    if a.cmd in ("args", "get"):
        row = next((r for r in rows if r["id"] == a.id), None)
        if row is None:
            sys.exit(f"no row {a.id!r} in {MATRIX}")
        if a.cmd == "args":
            print(shlex.join(runtest_args(row, a.code)))
        else:
            v = row[a.column]
            print(",".join(v) if isinstance(v, list) else v)
        return 0
    rows = select(rows, a.tier)
    if a.cmd == "rows":
        label = code_label(a.code)
        rows = [r for r in rows if label not in r["skip"] and gate(r, a.code)]
    ids = [r["id"] for r in rows]
    print(json.dumps(ids) if a.json else "\n".join(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
