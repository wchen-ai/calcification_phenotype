"""Kaplan-Meier curves by calcium category (pooled internal + external), 3-month time steps.

Rows = endpoints (MACE, Death, Composite); columns = CAC, TAC, AVC. Legend: group (n=...), p = pairwise log-rank
vs the next-lower category (unadjusted). Writes a PNG plus summary / log-rank CSVs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifelines import KaplanMeierFitter  # noqa: E402
from lifelines.statistics import logrank_test, multivariate_logrank_test  # noqa: E402

from .survival import design, prepare  # noqa: E402

COL = ["#A8A8A8", "#009CDE", "#0057B8", "#FE5000"]
YLAB = {"MACE": "MACE-free survival", "Death": "Overall survival", "Composite": "Composite-event-free survival"}


def _font():
    from matplotlib import font_manager
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except Exception:
        return "DejaVu Sans"


def plot_km(df: pd.DataFrame, cfg: dict, out_png) -> dict:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    step, H = cfg["km"]["step_mo"], cfg["survival"]["horizon_mo"]
    cut = cfg["survival"]["cutoffs"]
    bio = [("CAC", "cac_agatston", cut["cac"]), ("TAC", "tac_agatston", cut["tac"]), ("AVC", "avc_agatston", cut["avc"])]
    eps = cfg["survival"]["endpoints"]
    plt.rcParams.update({"font.family": _font(), "font.size": 8, "axes.titlesize": 9})
    fig, axs = plt.subplots(len(eps), 3, figsize=(7.0, 2.3 * len(eps)), sharex=True, sharey=True, squeeze=False,
                            constrained_layout=True)
    base = prepare(df, cfg)
    summ, pw = [], []
    pf = lambda q: "p < 0.001" if q < 0.001 else f"p = {q:.3f}"
    for r, ep in enumerate(eps):
        d = design(base, ep, cfg)
        T = np.ceil(d._T.values.astype(float) / step) * step
        E = d._E.values
        for c, (nm, col, (c1, c2)) in enumerate(bio):
            v = d[col].values.astype(float)
            grp = np.where(v < 1, 0, np.where(v < c1, 1, np.where(v < c2, 2, 3)))
            labs = ["0", f"1–{c1 - 1:,}", f"{c1:,}–{c2 - 1:,}", f"≥{c2:,}"]
            ax = axs[r, c]
            hs, ls = [], []
            for k in range(4):
                m = grp == k
                if m.sum() == 0:
                    continue
                kmf = KaplanMeierFitter().fit(T[m], E[m])
                kmf.plot_survival_function(ax=ax, ci_show=True, color=COL[k], lw=1.1, ci_alpha=0.15, legend=False)
                txt = f"{labs[k]} (n={m.sum():,})"
                prev = grp == k - 1
                if k and prev.any():
                    q = logrank_test(T[m], T[prev], E[m], E[prev]).p_value
                    pw.append((ep, nm, f"{labs[k]} vs {labs[k - 1]}", q))
                    txt += ", " + pf(q)
                hs.append(ax.get_lines()[-1]); ls.append(txt)
                summ.append((ep, nm, labs[k], int(m.sum()), int(E[m].sum()),
                             float(kmf.survival_function_at_times(12).iloc[0]), float(kmf.survival_function_at_times(H).iloc[0])))
            pw.append((ep, nm, "overall 4-group", multivariate_logrank_test(T, grp, E).p_value))
            ax.legend(hs, ls, title="p vs previous", loc="lower left", frameon=False, fontsize=7, title_fontsize=7,
                      handlelength=1.0, labelspacing=0.2)
            if r == 0:
                ax.set_title(nm, fontweight="bold")
            ax.set_xlim(0, H); ax.set_xticks(np.arange(0, H + 1, 12)); ax.set_ylim(*cfg["km"]["ylim"])
            ax.set_xlabel("Months since CT" if r == len(eps) - 1 else "")
            ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        axs[r, 0].set_ylabel(YLAB.get(ep, ep))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    S = pd.DataFrame(summ, columns=["endpoint", "territory", "group", "n", "events", "KM at 12 mo", f"KM at {H} mo"])
    P = pd.DataFrame(pw, columns=["endpoint", "territory", "comparison", "log-rank p"])
    S.to_csv(out_png.with_name(out_png.stem + "_summary.csv"), index=False)
    P.to_csv(out_png.with_name(out_png.stem + "_logrank.csv"), index=False)
    return {"png": str(out_png), "summary": S, "logrank": P}
