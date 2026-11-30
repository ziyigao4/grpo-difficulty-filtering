"""
Summarize the GRPO filtering ablation: main figure, training dynamics, pass@k, summary table.

Inputs (all produced by train_grpo.py / eval_passk.py):
  runs/<C>_s<seed>/step_stats.jsonl       per-step G, U, tokens, p_round1, cum_time
  runs/<C>_s<seed>/log_history.json       TRL metrics (reward, ...)
  results/<C>_s<seed>_checkpoint-<step>__<ds>.json, results/<C>_s<seed>_final__<ds>.json, results/base__<ds>.json
  results_passk/*__math.json              (optional) large-n pass@k for stage 2

Outputs -> analysis/
  fig_main.png         pass@1 vs cumulative GPU hours (and vs generated tokens), mean over seeds + min-max band
  fig_dynamics.png     p (valid-group fraction), train reward, G/U time split, tokens vs time
  fig_passk.png        pass@k vs k (base vs final of each config)
  summary.md / .csv    per-config table + paired bootstrap CIs vs config A

  python analyze.py [--runs runs --results results --passk results_passk --out analysis]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--results", default="results")
ap.add_argument("--passk", default="results_passk")
ap.add_argument("--out", default="analysis")
ap.add_argument("--boot", type=int, default=2000)
CLI = ap.parse_args()
os.makedirs(CLI.out, exist_ok=True)

COLORS = {"A": "#4C72B0", "B": "#8172B2", "C": "#DD8452", "D": "#55A868", "E": "#C44E52", "F": "#937860"}
NAMES = {"A": "A baseline", "B": "B drop", "C": "C drop+refill (DAPO)", "D": "D history skip",
         "E": "E skip-only (A grad, less compute)", "F": "F renorm-only (B grad, full compute)"}
DATASETS = ["gsm8k", "math"]
RUN_RE = re.compile(r"^([A-F])_s(\d+)$")


# ------------------------------------------------------------------ load training logs
def load_runs():
    runs = {}
    for d in sorted(glob.glob(os.path.join(CLI.runs, "*"))):
        m = RUN_RE.match(os.path.basename(d))
        f = os.path.join(d, "step_stats.jsonl")
        if not m or not os.path.exists(f):
            continue
        stats = [json.loads(l) for l in open(f) if l.strip()]
        hist = []
        if os.path.exists(os.path.join(d, "log_history.json")):
            hist = [r for r in json.load(open(os.path.join(d, "log_history.json"))) if "reward" in r]
        cum_tok = np.cumsum([s["completion_tokens"] for s in stats])
        runs[os.path.basename(d)] = {
            "cfg": m.group(1), "seed": int(m.group(2)), "stats": stats, "hist": hist,
            "step": np.array([s["step"] for s in stats]),
            "cum_h": np.array([s["cum_time"] for s in stats]) / 3600,
            "cum_tok": cum_tok,
        }
    return runs


def step_to(run, step, key):
    """cum GPU hours / cum tokens at the end of `step` (step = 'final' -> last step)."""
    arr = run["cum_h"] if key == "h" else run["cum_tok"]
    if step == "final":
        return float(arr[-1])
    i = np.searchsorted(run["step"], step)
    i = min(i, len(arr) - 1)
    return float(arr[i])


# ------------------------------------------------------------------ load eval results
def load_results(folder):
    """-> res[dataset][tag] = dict(summary, per_problem)"""
    res = defaultdict(dict)
    for f in glob.glob(os.path.join(folder, "*__*.json")):
        tag, ds = os.path.basename(f)[:-5].split("__")
        res[ds][tag] = json.load(open(f))
    return res


def parse_tag(tag):
    """'A_s0_checkpoint-100' -> ('A_s0', 100); 'A_s0_final' -> ('A_s0', 'final'); 'base' -> (None, 0)"""
    if tag == "base":
        return None, 0
    m = re.match(r"^([A-F]_s\d+)_(?:checkpoint-(\d+)|final)$", tag)
    if not m:
        return None, None
    return m.group(1), (int(m.group(2)) if m.group(2) else "final")


def correct_matrix(r):
    """per-problem accuracy vector (c/n), ordered by problem id."""
    pp = sorted(r["per_problem"], key=lambda p: p["id"])
    return np.array([p["c"] / p["n"] for p in pp]), [p["id"] for p in pp]


def curves(runs, res, ds, key):
    """-> {run: (x[], pass1[], se[])} sorted by x; x=0 is the base model."""
    base = res[ds].get("base")
    out = {}
    for tag, r in res[ds].items():
        run, step = parse_tag(tag)
        if run is None or run not in runs:
            continue
        acc, _ = correct_matrix(r)
        out.setdefault(run, []).append((step_to(runs[run], step, key), acc.mean(), acc.std(ddof=1) / np.sqrt(len(acc))))
    for run in out:
        pts = sorted(set(out[run]))
        if base is not None:
            acc, _ = correct_matrix(base)
            pts = [(0.0, acc.mean(), acc.std(ddof=1) / np.sqrt(len(acc)))] + pts
        out[run] = tuple(np.array(v) for v in zip(*pts))
    return out


def by_cfg(d):
    g = defaultdict(list)
    for run, v in d.items():
        g[RUN_RE.match(run).group(1)].append(v)
    return g


def mean_band(seed_curves, n_grid=60):
    """Interpolate each seed onto a common grid (up to the shortest run), return grid, mean, lo, hi."""
    xmax = min(c[0][-1] for c in seed_curves)
    grid = np.linspace(0, xmax, n_grid)
    ys = np.stack([np.interp(grid, c[0], c[1]) for c in seed_curves])
    return grid, ys.mean(0), ys.min(0), ys.max(0)


# ------------------------------------------------------------------ figures
def fig_main(runs, res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, (key, xlabel) in enumerate([("h", "cumulative GPU hours (training step wall time)"),
                                         ("tok", "cumulative generated tokens")]):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]
            if ds not in res:
                ax.set_visible(False)
                continue
            cv = curves(runs, res, ds, key)
            for cfg, seeds in sorted(by_cfg(cv).items()):
                for x, y, _ in seeds:
                    ax.plot(x, y, "o", ms=3, alpha=0.35, color=COLORS[cfg])
                g, m, lo, hi = mean_band(seeds)
                ax.plot(g, m, "-", lw=2, color=COLORS[cfg], label=f"{NAMES[cfg]} (n_seeds={len(seeds)})")
                if len(seeds) > 1:
                    ax.fill_between(g, lo, hi, color=COLORS[cfg], alpha=0.18, lw=0)
            if "base" in res[ds]:
                ax.axhline(res[ds]["base"]["summary"]["pass@1"], color="gray", ls=":", lw=1, label="base model")
            ax.set_title(f"{ds.upper()} test pass@1")
            ax.set_xlabel(xlabel if key == "h" else xlabel + " (x1e6)")
            if key == "tok":
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}"))
            ax.set_ylabel("pass@1")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Accuracy per unit of compute (line = mean over seeds, band = min-max, dots = individual checkpoints)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(os.path.join(CLI.out, "fig_main.png"), dpi=150)
    plt.close(fig)


def rolling(x, w=10):
    if len(x) < w:
        return np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def fig_dynamics(runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax = axes[0, 0]
    for run, r in sorted(runs.items()):
        p = [s["p_round1"] for s in r["stats"] if s["p_round1"] is not None]
        ax.plot(r["cum_h"][-len(rolling(p)):] if len(p) >= 10 else r["cum_h"][:len(p)], rolling(p),
                color=COLORS[r["cfg"]], alpha=0.85, ls="-" if r["seed"] == 0 else "--", label=run)
    ax.set_title("p = fraction of groups with non-zero advantage (first round, rolling 10)")
    ax.set_xlabel("GPU hours"); ax.set_ylabel("p"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    for run, r in sorted(runs.items()):
        if not r["hist"]:
            continue
        steps = np.array([h["step"] for h in r["hist"]])
        rew = np.array([h["reward"] for h in r["hist"]])
        x = np.interp(steps, r["step"], r["cum_h"])
        ax.plot(x[-len(rolling(rew)):], rolling(rew), color=COLORS[r["cfg"]], alpha=0.85,
                ls="-" if r["seed"] == 0 else "--", label=run)
    ax.set_title("train reward (rolling 10; C averages over refill rounds)")
    ax.set_xlabel("GPU hours"); ax.set_ylabel("reward"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    cfgs = sorted({r["cfg"] for r in runs.values()})
    G = [np.mean([s["gen_time"] for r in runs.values() if r["cfg"] == c for s in r["stats"][1:]]) for c in cfgs]
    U = [np.mean([s["update_time"] for r in runs.values() if r["cfg"] == c for s in r["stats"][1:]]) for c in cfgs]
    ax.bar(cfgs, G, color=[COLORS[c] for c in cfgs], alpha=0.55, label="G: generate + score")
    ax.bar(cfgs, U, bottom=G, color=[COLORS[c] for c in cfgs], alpha=1.0, label="U: update")
    for i, (g, u) in enumerate(zip(G, U)):
        ax.text(i, g + u + 0.5, f"{g + u:.0f}s", ha="center", fontsize=9)
    ax.set_title("mean seconds per optimizer step (light = G, dark = U)")
    ax.set_ylabel("seconds"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    for run, r in sorted(runs.items()):
        ax.plot(r["cum_h"], r["cum_tok"] / 1e6, color=COLORS[r["cfg"]], ls="-" if r["seed"] == 0 else "--", label=run)
    ax.set_title("generated tokens vs GPU time")
    ax.set_xlabel("GPU hours"); ax.set_ylabel("tokens (M)"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CLI.out, "fig_dynamics.png"), dpi=150)
    plt.close(fig)


def fig_passk(res_curve, res_k):
    src = res_k if res_k.get("math") else res_curve
    panels = [(ds, src if ds == "math" else res_curve) for ds in DATASETS if ds in (src if ds == "math" else res_curve)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5), squeeze=False)
    for ax, (ds, res) in zip(axes[0], panels):
        for tag, r in sorted(res[ds].items()):
            run, step = parse_tag(tag)
            if tag != "base" and step != "final":
                continue
            ks = sorted(int(k.split("@")[1]) for k in r["summary"] if k.startswith("pass@"))
            ys = [r["summary"][f"pass@{k}"] for k in ks]
            if tag == "base":
                ax.plot(ks, ys, "k:o", ms=3, label="base")
            else:
                cfg = run[0]
                ax.plot(ks, ys, marker="o", ms=3, color=COLORS[cfg], ls="-" if run.endswith("s0") else "--", label=run)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k"); ax.set_ylabel("pass@k")
        n = next(iter(res[ds].values()))["n"]
        ax.set_title(f"{ds.upper()} pass@k (n={n} samples/problem, unbiased estimator)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(CLI.out, "fig_passk.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ table + stats
def paired_boot(acc_x, acc_a, rng):
    """95% CI of mean(acc_x - acc_a) by resampling problems (paired)."""
    d = acc_x - acc_a
    idx = rng.integers(0, len(d), size=(CLI.boot, len(d)))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def time_to(x, y, target):
    above = np.nonzero(y >= target)[0]
    if len(above) == 0:
        return np.nan
    i = above[0]
    if i == 0:
        return x[0]
    return x[i - 1] + (target - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])  # linear interpolation


def summary(runs, res):
    rng = np.random.default_rng(0)
    cfgs = sorted({r["cfg"] for r in runs.values()})
    rows = []
    finals = {ds: {} for ds in DATASETS}  # cfg -> mean per-problem acc over seeds
    for ds in DATASETS:
        for c in cfgs:
            accs = [correct_matrix(res[ds][f"{run}_final"])[0] for run in runs
                    if runs[run]["cfg"] == c and f"{run}_final" in res.get(ds, {})]
            if accs:
                finals[ds][c] = np.mean(accs, axis=0)
    # target for time-to-accuracy: final pass@1 of A (mean over seeds)
    for c in cfgs:
        rs = [r for r in runs.values() if r["cfg"] == c]
        row = {"config": NAMES[c], "seeds": len(rs),
               "steps": np.mean([r["step"][-1] for r in rs]),
               "GPU_h": np.mean([r["cum_h"][-1] for r in rs]),
               "prompts_gen": np.mean([sum(s["completions"] for s in r["stats"]) / 8 for r in rs]),
               "tokens_M": np.mean([r["cum_tok"][-1] / 1e6 for r in rs]),
               "G_s": np.mean([np.mean([s["gen_time"] for s in r["stats"][1:]]) for r in rs]),
               "U_s": np.mean([np.mean([s["update_time"] for s in r["stats"][1:]]) for r in rs]),
               "rounds": np.mean([np.mean([s["rounds"] for s in r["stats"]]) for r in rs]),
               "p_first50": np.mean([np.mean([s["p_round1"] for s in r["stats"][:50]]) for r in rs]),
               "p_last50": np.mean([np.mean([s["p_round1"] for s in r["stats"][-50:]]) for r in rs]),
               "deferred_per_step": np.mean([np.mean([s["deferred"] for s in r["stats"]]) for r in rs])}
        for ds in DATASETS:
            if c in finals[ds]:
                seeds = [correct_matrix(res[ds][f"{run}_final"])[0].mean() for run in runs
                         if runs[run]["cfg"] == c and f"{run}_final" in res[ds]]
                row[f"{ds}_pass1"] = f"{np.mean(seeds):.3f} ± {np.std(seeds):.3f}" if len(seeds) > 1 else f"{seeds[0]:.3f}"
                if c != "A" and "A" in finals[ds]:
                    m, lo, hi = paired_boot(finals[ds][c], finals[ds]["A"], rng)
                    row[f"{ds}_vs_A"] = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                cv = by_cfg(curves(runs, res, ds, "h"))
                ca = by_cfg(curves(runs, res, ds, "h")).get("A")
                if ca and c in cv:
                    target = np.mean([s[1][-1] for s in ca])
                    tt = [time_to(x, y, target) for x, y, _ in cv[c]]
                    row[f"{ds}_h_to_A_final"] = np.nanmean(tt) if not np.all(np.isnan(tt)) else np.nan
        rows.append(row)
    if "base" in res.get("gsm8k", {}):
        rows.insert(0, {"config": "base model", **{f"{ds}_pass1": f"{res[ds]['base']['summary']['pass@1']:.3f}"
                                                   for ds in DATASETS if "base" in res.get(ds, {})}})
    cols = list(dict.fromkeys(k for r in rows[1:] + rows[:1] for k in r))
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else ("" if v is None else str(v))
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt(r.get(k)) for k in cols) + " |" for r in rows]
    notes = [
        "", "Column notes:",
        "- GPU_h: training-step wall time only (excludes model loading/eval). Runs stop at the same budget.",
        "- prompts_gen / tokens_M: everything generated, including groups discarded by B/C.",
        "- G_s / U_s: mean seconds per step for generation+scoring vs. forward/backward/optimizer.",
        "- p_first50 / p_last50: fraction of first-round groups with non-zero advantage (1 - frac_reward_zero_std).",
        "- <ds>_pass1: final checkpoint, mean ± std over seeds (n=4 samples/problem).",
        "- <ds>_vs_A: paired difference to A over the same problems (seed-averaged), 95% bootstrap CI over problems.",
        "  The CI covers problem-sampling noise only; with 2 seeds, seed-to-seed variance is only visible via ± std.",
        "- <ds>_h_to_A_final: GPU hours until the config's mean curve first reaches A's final pass@1 (lower = faster).",
    ]
    open(os.path.join(CLI.out, "summary.md"), "w").write("\n".join(md + notes) + "\n")
    with open(os.path.join(CLI.out, "summary.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join('"' + fmt(r.get(k)) + '"' for k in cols) + "\n")
    print("\n".join(md))


def main():
    runs = load_runs()
    res = load_results(CLI.results)
    res_k = load_results(CLI.passk) if os.path.isdir(CLI.passk) else {}
    print(f"runs: {sorted(runs)}")
    print(f"eval results: { {ds: len(v) for ds, v in res.items()} }")
    if not runs:
        raise SystemExit("no runs found")
    fig_dynamics(runs)
    if res:
        fig_main(runs, res)
        fig_passk(res, res_k)
        summary(runs, res)
    print(f"wrote {sorted(os.listdir(CLI.out))} to {CLI.out}/")


if __name__ == "__main__":
    main()
