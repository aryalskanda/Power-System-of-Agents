"""
Turn results/runs.jsonl into the paper's tables, figures and macros.

    python experiments/analyze.py                    # real runs
    python experiments/analyze.py --runs results/runs_MOCK.jsonl   # pipeline test

Writes to experiments/results/latex/. Upload that folder's files into the
Overleaf project's `results/` folder; the paper picks them up automatically.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REGIMES = ["Dictatorship", "Democracy", "Technocracy", "Fixed"]
SHORT = {"Dictatorship": "Dict.", "Democracy": "Demo.", "Technocracy": "Tech.", "Fixed": "Fixed"}
WORKERS = ["Python Worker", "Visualizer Worker", "Explanation Worker"]
CATS = ["descriptive", "distributional", "relational", "outlier", "visual"]
# Okabe-Ito colour-blind-safe palette; the same hues are used in the TikZ diagrams.
COLORS = {"Dictatorship": "#D55E00", "Democracy": "#0072B2", "Technocracy": "#009E73", "Fixed": "#7F7F7F"}
TIERS = ["lookup", "relational", "visual", "open"]
FAULT_NAMES = {"typo": "Misspelled column", "missing": "Missing values",
               "dirty": "Text-encoded numbers", "ambiguous": "Ambiguous question"}


def gini(x) -> float:
    x = np.asarray(x, dtype=float)
    if x.sum() == 0:
        return 0.0
    return float(np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) * x.sum()))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def fmt_p(p):
    if np.isnan(p):
        return "--"
    return r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"


def ms(x, d=2, bold=False):
    x = pd.Series(x).dropna()
    if not len(x):
        return "--"
    s = f"{x.mean():.{d}f}" + (r"\,$\pm$\," + f"{x.std(ddof=1):.{d}f}" if len(x) > 1 else "")
    return r"\textbf{" + s + "}" if bold else s


def load(path: Path) -> pd.DataFrame:
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.json_normalize(recs)
    df["ok"] = df.get("fatal_error").isna() if "fatal_error" in df else True
    for c in ["judge.correctness", "judge.completeness", "judge.clarity"]:
        if c not in df:
            df[c] = np.nan
    df["overall"] = df[["judge.correctness", "judge.completeness", "judge.clarity"]].mean(axis=1)
    df["success"] = (df["judge.correctness"] >= 4).astype(float)
    df["tokens"] = df["prompt_tokens"].fillna(0) + df["completion_tokens"].fillna(0)
    df["n_invoked"] = df["workers_invoked"].apply(lambda v: len(v) if isinstance(v, list) else np.nan)
    df["n_succeeded"] = df["workers_succeeded"].apply(lambda v: len(v) if isinstance(v, list) else 0)
    df["recovered"] = ((df["n_succeeded"] > 0) & (df["judge.correctness"] >= 4)).astype(float)
    df["insights_total"] = df[[f"judge.insights.{c}" for c in CATS if f"judge.insights.{c}" in df]].sum(axis=1)
    for w in WORKERS:
        df[f"inv:{w}"] = df["workers_invoked"].apply(lambda v, w=w: float(isinstance(v, list) and w in v))
    df["fallback"] = df.get("constitution.fallback", pd.Series(False, index=df.index)).fillna(False).astype(float)
    return df


def write(path: Path, text: str):
    path.write_text(text)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--runs", default=str(here / "results" / "runs.jsonl"))
    ap.add_argument("--out", default=str(here / "results" / "latex"))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mock = "MOCK" in runs.name.upper()

    df = load(runs)
    clean = df[(df.kind == "clean") & df.ok]
    faults = df[(df.kind == "fault") & df.ok]
    by = {r: clean[clean.regime == r] for r in REGIMES}

    # ---------------- Table: coordination overhead (M1) -------------------
    cols = [("messages", 1), ("llm_calls", 1), ("llm_calls_governance", 1), ("tokens", 0), ("wall_time_s", 1)]
    best = {c: min(by[r][c].mean() for r in REGIMES[:3]) for c, _ in cols}
    rows = []
    for r in REGIMES:
        g = by[r]
        cells = []
        for c, d in cols:
            v = g[c] / 1000 if c == "tokens" else g[c]
            cells.append(ms(v, 1 if c == "tokens" else d,
                            bold=(r != "Fixed" and np.isclose(g[c].mean(), best[c]))))
        rows.append((r, cells))
    body = []
    for r, cells in rows:
        if r == "Fixed":
            body.append(r"\midrule")
        body.append(f"{r} & " + " & ".join(cells) + r" \\")
    write(out / "tab_overhead.tex",
          r"\begin{tabular}{@{}lccccc@{}}" "\n\\toprule\n"
          r"Regime & Msgs & Calls & Gov.\ calls & Tokens (k) & Time (s) \\" "\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: quality (M2) ---------------------------------
    qcols = ["judge.correctness", "judge.completeness", "judge.clarity", "overall"]
    qbest = {c: max(by[r][c].mean() for r in REGIMES) for c in qcols + ["success"]}
    body = []
    for r in REGIMES:
        g = by[r]
        if r == "Fixed":
            body.append(r"\midrule")
        cells = [ms(g[c], 2, bold=np.isclose(g[c].mean(), qbest[c])) for c in qcols]
        s = 100 * g["success"].mean()
        cells.append((r"\textbf{%.0f}" if np.isclose(g["success"].mean(), qbest["success"]) else "%.0f") % s)
        body.append(f"{r} & " + " & ".join(cells) + r" \\")
    write(out / "tab_quality.tex",
          r"\begin{tabular}{@{}lccccc@{}}" "\n\\toprule\n"
          r"Regime & Correct. & Complete. & Clarity & Overall & Succ.\,(\%) \\" "\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: participation & fairness (M3) ----------------
    body = []
    for r in REGIMES:
        g = by[r]
        if r == "Fixed":
            body.append(r"\midrule")
        n_i = [g[f"inv:{w}"].sum() for w in WORKERS]
        cells = [f"{100 * g[f'inv:{w}'].mean():.0f}" for w in WORKERS]
        cells += [f"{g['n_invoked'].mean():.2f}", f"{gini(n_i):.3f}", f"{100 * g['fallback'].mean():.0f}"]
        body.append(f"{r} & " + " & ".join(cells) + r" \\")
    write(out / "tab_participation.tex",
          r"\begin{tabular}{@{}lcccccc@{}}" "\n\\toprule\n"
          r" & \multicolumn{3}{c}{Participation (\%)} & & & \\" "\n"
          r"\cmidrule(lr){2-4}" "\n"
          r"Regime & $W_P$ & $W_V$ & $W_E$ & $\bar{|\sigma|}$ & Gini & Fallb.\,(\%) \\" "\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: error recovery (M4) --------------------------
    if len(faults):
        body = []
        for f, name in FAULT_NAMES.items():
            cells = []
            for r in REGIMES:
                g = faults[(faults.fault == f) & (faults.regime == r)]
                cells.append(f"{100 * g['recovered'].mean():.0f}" if len(g) else "--")
            body.append(f"{name} & " + " & ".join(cells) + r" \\")
        allc = [f"{100 * faults[faults.regime == r]['recovered'].mean():.0f}" for r in REGIMES]
        body += [r"\midrule", r"\textit{All faults} & " + " & ".join(allc) + r" \\"]
        write(out / "tab_recovery.tex",
              r"\begin{tabular}{@{}lcccc@{}}" "\n\\toprule\n"
              "Fault & " + " & ".join(SHORT[r] for r in REGIMES) + r" \\" "\n\\midrule\n"
              + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: quality by tier and dataset ------------------
    body = []
    for label, col, vals in [("Tier", "tier", TIERS), ("Dataset", "dataset", ["salary", "tips", "gapminder"])]:
        body.append(r"\multicolumn{5}{@{}l}{\textit{By " + label.lower() + r"}} \\")
        for v in vals:
            means = [clean[(clean[col] == v) & (clean.regime == r)]["overall"].mean() for r in REGIMES]
            mx = np.nanmax(means)
            cells = [(r"\textbf{%.2f}" if np.isclose(m, mx) else "%.2f") % m for m in means]
            body.append(f"\\quad {v.capitalize()} & " + " & ".join(cells) + r" \\")
    write(out / "tab_breakdown.tex",
          r"\begin{tabular}{@{}lcccc@{}}" "\n\\toprule\n"
          " & " + " & ".join(SHORT[r] for r in REGIMES) + r" \\" "\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Statistics -----------------------------------------
    macros = {}
    for metric, name in [("overall", "Qual"), ("tokens", "Tok"), ("messages", "Msg"), ("insights_total", "Ins")]:
        groups = [by[r][metric].dropna() for r in REGIMES[:3]]
        if all(len(g) > 1 for g in groups):
            h, p = stats.kruskal(*groups)
            macros[f"KW{name}H"], macros[f"KW{name}P"] = f"{h:.2f}", fmt_p(p)
    pairs = list(itertools.combinations(REGIMES[:3], 2))
    rows = []
    praw = {"overall": [], "tokens": []}
    for m in praw:
        for x, y in pairs:
            gx, gy = by[x][m].dropna(), by[y][m].dropna()
            p = stats.mannwhitneyu(gx, gy, alternative="two-sided").pvalue if len(gx) > 1 and len(gy) > 1 else np.nan
            praw[m].append(p)
    padj = {m: holm(np.nan_to_num(v, nan=1.0)) for m, v in praw.items()}
    for i, (x, y) in enumerate(pairs):
        dq = by[x]["overall"].mean() - by[y]["overall"].mean()
        dt = (by[x]["tokens"].mean() - by[y]["tokens"].mean()) / 1000
        rows.append(f"{SHORT[x]} vs {SHORT[y]} & {dq:+.2f} & {fmt_p(padj['overall'][i])} & "
                    f"{dt:+.1f} & {fmt_p(padj['tokens'][i])} \\\\")
    write(out / "tab_pairwise.tex",
          r"\begin{tabular}{@{}lcccc@{}}" "\n\\toprule\n"
          r" & \multicolumn{2}{c}{Overall quality} & \multicolumn{2}{c}{Tokens (k)} \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
          r"Comparison & $\Delta$ & $p_{\mathrm{Holm}}$ & $\Delta$ & $p_{\mathrm{Holm}}$ \\" "\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    macros.update({"NRuns": str(len(df)), "NClean": str(len(clean)), "NFault": str(len(faults)),
                   "NReps": str(int(df["rep"].max()) + 1), "NFatal": str(int((~df.ok).sum())),
                   "AgentModel": str(df["model"].iloc[0]), "JudgeModel": str(df["judge_model"].iloc[0]),
                   "TotalTokensM": f"{df['tokens'].sum() / 1e6:.2f}"})
    for r in REGIMES:
        k = SHORT[r].rstrip(".")
        macros[f"Qual{k}"] = f"{by[r]['overall'].mean():.2f}"
        macros[f"Tok{k}"] = f"{by[r]['tokens'].mean() / 1000:.1f}"
        macros[f"Succ{k}"] = f"{100 * by[r]['success'].mean():.0f}"
        if len(faults):
            macros[f"Rec{k}"] = f"{100 * faults[faults.regime == r]['recovered'].mean():.0f}"
    write(out / "macros.tex", "".join(f"\\newcommand{{\\res{k}}}{{{v}}}\n" for k, v in macros.items())
          + ("\\newcommand{\\resMOCK}{1}\n" if mock else ""))

    # ---------------- Figures --------------------------------------------
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

    # Quality vs cost
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for r in REGIMES:
        g = by[r]
        tx, ty = g["tokens"] / 1000, g["overall"]
        (xl, xh), (yl, yh) = boot_ci(tx), boot_ci(ty)
        ax.errorbar(tx.mean(), ty.mean(), xerr=[[tx.mean() - xl], [xh - tx.mean()]],
                    yerr=[[ty.mean() - yl], [yh - ty.mean()]], fmt="o" if r != "Fixed" else "s",
                    color=COLORS[r], ms=5, capsize=2, lw=0.9, mfc=COLORS[r] if r != "Fixed" else "white",
                    label=r)
    ax.set_xlabel("Tokens per run (thousands)")
    ax.set_ylabel("Overall quality (1–5)")
    ax.margins(x=0.15, y=0.15)
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handletextpad=0.2, columnspacing=0.9, fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    if mock:
        ax.text(0.5, 0.5, "MOCK DATA", transform=ax.transAxes, ha="center", va="center",
                fontsize=26, color="red", alpha=0.3, rotation=20)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_pareto.pdf"); fig.savefig(out / "fig_pareto.png", dpi=200)
    plt.close(fig)

    # Insights by category
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    shades = ["#1b1b1b", "#555555", "#8c8c8c", "#bdbdbd", "#e3e3e3"]
    left = np.zeros(len(REGIMES))
    for c, sh in zip(CATS, shades):
        vals = np.array([by[r].get(f"judge.insights.{c}", pd.Series(dtype=float)).mean() for r in REGIMES])
        ax.barh(range(len(REGIMES)), vals, left=left, color=sh, edgecolor="white", lw=0.5, label=c.capitalize(), height=0.62)
        left += np.nan_to_num(vals)
    ax.set_yticks(range(len(REGIMES)), REGIMES)
    for t, r in zip(ax.get_yticklabels(), REGIMES):
        t.set_color(COLORS[r])
    ax.invert_yaxis()
    ax.set_xlabel("Distinct insights per answer")
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.42, 1.0),
              handlelength=1, columnspacing=0.8)
    if mock:
        ax.text(0.5, 0.5, "MOCK DATA", transform=ax.transAxes, ha="center", va="center",
                fontsize=22, color="red", alpha=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_insights.pdf"); fig.savefig(out / "fig_insights.png", dpi=200)
    plt.close(fig)

    # ---------------- Case study: one real trace per regime ---------------
    cs = clean[(clean.task_id == "salary-T4") & (clean.rep == 0)]
    lines = []
    for r in REGIMES:
        g = cs[cs.regime == r]
        if not len(g):
            continue
        g = g.iloc[0]
        abbrev = {"Python Worker": "$W_P$", "Visualizer Worker": "$W_V$", "Explanation Worker": "$W_E$"}
        seq = " $\\to$ ".join(abbrev[w] for w in g["workers_invoked"]) or "--"
        if r == "Democracy":
            v = {w: g.get(f"constitution.votes.{w}") for w in WORKERS}
            dec = "votes " + "/".join("Y" if v[w] else "N" for w in WORKERS)
        elif r == "Technocracy":
            sc = {w: g.get(f"constitution.scores.{w}", float("nan")) for w in WORKERS}
            top = max(sc, key=lambda w: (sc[w], -WORKERS.index(w)))
            dec = f"leader {abbrev[top]} ($s{{=}}${sc[top]:.2f})"
        elif r == "Dictatorship":
            hand = [f"{abbrev[w]}$\\leftarrow${abbrev.get(g.get(f'constitution.parameters.{w}.df_source'), 'D')}"
                    for w in g["workers_invoked"]
                    if g.get(f"constitution.parameters.{w}.df_source", "original") not in ("original", None)]
            nh = int(g.get("handoffs", 0) or 0)
            dec = "plan" + (f", {nh} hand-off{'s' if nh > 1 else ''}" if nh else "")
        else:
            dec = "none"
        lines.append(f"{r} & {dec} & {seq} & {g['tokens'] / 1000:.1f} & {g['overall']:.2f} \\\\")
    write(out / "tab_case.tex",
          r"\begin{tabular}{@{}llccc@{}}" "\n\\toprule\n"
          r"Regime & Decision & Constitution $\sigma$ & Tok.\,(k) & Qual. \\" "\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    print("\nSummary (clean runs):")
    print(clean.groupby("regime")[["overall", "success", "tokens", "messages", "llm_calls", "n_invoked",
                                   "insights_total"]].mean().round(2).to_string())
    if len(faults):
        print("\nRecovery:\n", faults.pivot_table(index="fault", columns="regime", values="recovered").round(2))
    if mock:
        print("\n*** MOCK DATA: for testing the pipeline only. Never report these numbers. ***")


if __name__ == "__main__":
    main()
