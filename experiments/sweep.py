"""Model selection and final runs for one benchmark, identical for every optimizer.

Phase 1 (validation): every optimizer is trained on the first part of the training split for each (lr, wd) in the grid
and scored on the held-out last part.  Phase 2 (final): the selected (lr, wd) is retrained on the full training split
and scored once on the test split.  Runs whose JSON already exists are skipped, so the sweep can be resumed.

python experiments/sweep.py --exp timeseries --data AirPassengers,co2 --opts harp,adam --jobs 8 --root runs/ts
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {"timeseries": ("timeseries.py", "--series", "test_mse", "min"),
           "tabular": ("tabular.py", "--dataset", "test_score", "max"),
           "texture": ("texture.py", "--image", "test_psnr", "max"),
           "audio": ("audio.py", "--clip", "test_snr", "max")}


def fmt(v: float) -> str:
    return f"{v:g}"


def run_one(cmd, out, log):
    if os.path.exists(out):
        return out, 0.0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(HERE))
    return out, time.time() - t0


def load(path):
    try:
        with open(path) as f:
            return json.load(f)["summary"]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="timeseries")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tune_data", default="", help="if given, (lr, wd) is chosen per optimizer by the mean validation "
                    "score over these items and applied to every item of --data")
    ap.add_argument("--opts", default="harp,adam,rmsprop,sgdm,lion,lbfgs,adam_fft,adam_twospeed")
    ap.add_argument("--lrs", default="3e-3,1e-2,3e-2")
    ap.add_argument("--wds", default="0,1e-2,1e-1")
    ap.add_argument("--lr_override", default="lion:3e-4,1e-3,3e-3;sgdm:1e-2,3e-2,1e-1",
                    help="per-optimizer learning-rate grids, 'opt:a,b,c;opt2:...'")
    ap.add_argument("--axis2", default="", help="per-optimizer second grid axis replacing weight decay (which is then "
                    "0), 'opt:flag:a,b,c;...', e.g. 'harp:exit_alpha:1e-3,1e-2,5e-2'")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--extra", default="", help="extra arguments passed to every run")
    ap.add_argument("--phase", default="all", choices=["all", "val", "final", "table"])
    args = ap.parse_args()

    script, data_flag, metric, sense = SCRIPTS[args.exp]
    datas = [d for d in args.data.split(",") if d]
    opts = [o for o in args.opts.split(",") if o]
    lrs = [float(v) for v in args.lrs.split(",")]
    wds = [float(v) for v in args.wds.split(",")]
    extra = args.extra.split() if args.extra else []
    root = os.path.abspath(args.root)
    base = [args.python, os.path.join(HERE, script), "--epochs", str(args.epochs)] + extra

    lr_map = {}
    for item in [t for t in args.lr_override.split(";") if t]:
        o, vals = item.split(":")
        lr_map[o] = [float(v) for v in vals.split(",")]

    ax2 = {}
    for item in [t for t in args.axis2.split(";") if t]:
        o, flag, vals = item.split(":")
        ax2[o] = (flag, [float(v) for v in vals.split(",")])

    def grid_for(opt):
        if opt == "lbfgs":
            return [(1.0, wd) for wd in wds]
        if opt in ax2:
            return list(itertools.product(lr_map.get(opt, lrs), ax2[opt][1]))
        return list(itertools.product(lr_map.get(opt, lrs), wds))

    def tag_of(o, lr, v):
        if o in ax2:
            return f"{o}_lr{fmt(lr)}_{ax2[o][0]}{fmt(v)}"
        return f"{o}_lr{fmt(lr)}_wd{fmt(v)}"

    def args_of(o, lr, v):
        if o in ax2:
            return ["--opt", o, "--lr", fmt(lr), "--wd", "0", "--" + ax2[o][0], fmt(v)]
        return ["--opt", o, "--lr", fmt(lr), "--wd", fmt(v)]

    tune = [d for d in args.tune_data.split(",") if d]
    val_items = tune if tune else datas
    if args.phase in ("all", "val"):
        jobs = []
        for d, o in itertools.product(val_items, opts):
            for lr, wd in grid_for(o):
                tag = tag_of(o, lr, wd)
                out = os.path.join(root, "val", d, tag + ".json")
                cmd = base + [data_flag, d] + args_of(o, lr, wd) + ["--val", "1", "--out", out]
                jobs.append((cmd, out, out.replace(".json", ".log")))
        print(f"[val] {len(jobs)} runs", flush=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            for i, (out, dt) in enumerate(ex.map(lambda j: run_one(*j), jobs)):
                if dt:
                    print(f"[val {i + 1}/{len(jobs)}] {os.path.relpath(out, root)} {dt:.0f}s", flush=True)

    choice = {}
    if tune:
        for o in opts:
            best = None
            for lr, wd in grid_for(o):
                vals = [load(os.path.join(root, "val", d, tag_of(o, lr, wd) + ".json")) for d in tune]
                if any(v is None or v.get(metric) is None for v in vals):
                    continue
                v = sum(x[metric] for x in vals) / len(vals)
                key = v if sense == "min" else -v
                if best is None or key < best[0]:
                    best = (key, lr, wd)
            if best is not None:
                for d in datas:
                    choice[(d, o)] = best[1:]
    else:
        for d, o in itertools.product(datas, opts):
            best = None
            for lr, wd in grid_for(o):
                s = load(os.path.join(root, "val", d, tag_of(o, lr, wd) + ".json"))
                if s is None or s.get(metric) is None:
                    continue
                v = s[metric]
                key = v if sense == "min" else -v
                if best is None or key < best[0]:
                    best = (key, lr, wd)
            if best is not None:
                choice[(d, o)] = best[1:]

    if args.phase in ("all", "final"):
        jobs = []
        for (d, o), (lr, wd) in choice.items():
            out = os.path.join(root, "final", d, f"{o}.json")
            cmd = base + [data_flag, d] + args_of(o, lr, wd) + ["--val", "0", "--out", out]
            jobs.append((cmd, out, out.replace(".json", ".log")))
        print(f"[final] {len(jobs)} runs", flush=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            for i, (out, dt) in enumerate(ex.map(lambda j: run_one(*j), jobs)):
                if dt:
                    print(f"[final {i + 1}/{len(jobs)}] {os.path.relpath(out, root)} {dt:.0f}s", flush=True)

    rows = []
    for d in datas:
        row = {"data": d}
        for o in opts:
            s = load(os.path.join(root, "final", d, f"{o}.json"))
            row[o] = None if s is None else s.get(metric)
            if (d, o) in choice:
                lr_, v_ = choice[(d, o)]
                row[o + "@"] = f"lr={fmt(lr_)}," + (f"{ax2[o][0]}={fmt(v_)}" if o in ax2 else f"wd={fmt(v_)}")
        rows.append(row)
    with open(os.path.join(root, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    w = max(len(d) for d in datas) + 2
    print("".ljust(w) + "".join(o[:11].rjust(12) for o in opts))
    for row in rows:
        vals = [row[o] for o in opts]
        print(row["data"].ljust(w) + "".join(("%.4f" % v if v is not None else "-").rjust(12) for v in vals))


if __name__ == "__main__":
    main()
