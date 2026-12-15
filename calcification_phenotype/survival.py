"""Survival analysis of calcium categories: nested Cox / logistic models, C-index / AUROC with bootstrap CIs.

Design (one row per CT; columns described in README):
  * Endpoints within `horizon_mo` (60) months: MACE (MI / stroke / HF), Death (all-cause), Composite (MACE or death).
    An event after the horizon counts as censored at the horizon. Times are rounded up to whole months (minimum 1).
  * MACE = 0 and death = 1 -> MACE time = min(MACE time, death time - 6 months)  (censored 6 months before death).
  * Terms (coded per step): age < 60 / 60-70 / >= 70; female; CAC 0 / 1-99 / 100-299 / >= 300;
    AVC 0 / 1-99 / 100-299 / >= 300; TAC 0 / 1-499 / 500-2,499 / >= 2,500; TAC-A 150 / 700; TAC-D 250 / 1,500
    (classic Agatston; 0 = Agatston < 1).
  * Ridge lambda for every model: Cox = lifelines CoxPHFitter(penalizer=lambda, l1_ratio=0); logistic = L2 on
    standardised covariates with C = 1 / (lambda * n_train), on the 60-month event flag.
  * Train on the internal cohort; evaluate on internal (apparent) and external (frozen model).
  * C-index / AUROC 95% CI = bootstraps of each test set; stars = paired bootstrap vs Age+Sex on the same set;
    OR 95% CI = training bootstraps; HR 95% CI = Wald CI of the penalised Cox fit.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

B0 = "Age+Sex"
BASE = ["age_grp", "female"]
LAB = {"age_grp": "Age group", "female": "Female", "o_CAC": "CAC", "o_AVC": "AVC", "o_TAC": "TAC",
       "o_TACA": "TAC-A", "o_TACD": "TAC-D", "prevent_lp": "PREVENT"}
NM = {"AVC": "AVC", "TAC": "TAC", "TACA": "TAC-A", "TACD": "TAC-D"}
TESTS = ["Internal", "External"]
num = lambda x: pd.to_numeric(x, errors="coerce")


# ---------------------------------------------------------------- data
def code(v, c1, c2):
    """Agatston -> 0 (< 1), 1 [1, c1), 2 [c1, c2), 3 >= c2."""
    v = np.asarray(v, float)
    return np.where(v < 1, 0, np.where(v < c1, 1, np.where(v < c2, 2, 3))).astype(float)


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Numeric conversion, age filter, complete-case selection and category terms."""
    s = cfg["survival"]
    d = df.copy()
    for c in ["age", "female", "cac_agatston", "avc_agatston", "tac_agatston", "taca_agatston", "tacd_agatston",
              "prevent_10y", "mace_event", "mace_time_mo", "death_event", "death_time_mo"]:
        if c in d:
            d[c] = num(d[c])
    d["cohort"] = d["cohort"].astype(str).str.lower()
    need = ["age", "female", "cac_agatston", "avc_agatston", "tac_agatston", "mace_event", "mace_time_mo",
            "death_event", "death_time_mo"]
    if s.get("tac_segment_followup"):
        need += ["taca_agatston", "tacd_agatston"]
    d = d[d[need].notna().all(axis=1)]
    if s.get("age_max_exclusive") is not None:
        d = d[d.age < s["age_max_exclusive"]]
    a1, a2 = s["age_groups"]
    d["age_grp"] = np.where(d.age < a1, 0.0, np.where(d.age < a2, 1.0, 2.0))
    d["female"] = (d.female == 1).astype(float)
    cut = s["cutoffs"]
    d["o_CAC"] = code(d.cac_agatston, *cut["cac"])
    for b, col in (("AVC", "avc"), ("TAC", "tac"), ("TACA", "taca"), ("TACD", "tacd")):
        if f"{col}_agatston" in d:
            d[f"o_{b}"] = code(d[f"{col}_agatston"], *cut[col])
    if "prevent_10y" in d:
        p = d.prevent_10y / 100.0
        d["prevent_lp"] = np.log(p / (1 - p)).where((p > 0) & (p < 1))
    return d.reset_index(drop=True)


def design(d: pd.DataFrame, ep: str, cfg: dict) -> pd.DataFrame:
    """Add _T (months, 1..horizon) and _E (event within the horizon) for endpoint ep."""
    s = cfg["survival"]
    H, off = float(s["horizon_mo"]), float(s["mace_censor_before_death_mo"])
    d = d.copy()
    me, mt = d.mace_event.values.astype(int), d.mace_time_mo.values.astype(float)
    de, dt = d.death_event.values.astype(int), d.death_time_mo.values.astype(float)
    if ep == "MACE":
        died = (me == 0) & (de == 1)
        raw = np.where(died, np.minimum(mt, np.maximum(dt - off, 0)), mt)
        e = me
    elif ep == "Death":
        raw, e = dt, de
    elif ep == "Composite":
        e = ((me == 1) | (de == 1)).astype(int)
        ev_t = np.where(me == 1, mt, np.inf)
        ev_t = np.minimum(ev_t, np.where(de == 1, dt, np.inf))
        raw = np.where(e == 1, ev_t, np.minimum(mt, dt))
    else:
        raise ValueError(ep)
    e = (e == 1) & (raw <= H)
    t = np.minimum(np.ceil(raw), H)
    t[t <= 0] = 1.0
    d["_T"], d["_E"] = t, e.astype(int)
    return d


# ---------------------------------------------------------------- models
def calcium_models(tac=("TAC",)):
    """The 11 nested calcium models (Table 5). `tac` replaces the TAC term (e.g. ("TACA", "TACD"))."""
    T = [f"o_{t}" for t in tac]
    tn = "+".join(NM[t] for t in tac)
    C, A = ["o_CAC"], ["o_AVC"]
    return [(1, B0, BASE), (2, "AI-CAC", C), (3, "AI-AVC", A), (4, f"AI-{tn}", T), (5, f"{B0}+CAC", BASE + C),
            (6, f"{B0}+AVC", BASE + A), (7, f"{B0}+{tn}", BASE + T), (8, f"{B0}+CAC+AVC", BASE + C + A),
            (9, f"{B0}+CAC+{tn}", BASE + C + T), (10, f"{B0}+{tn}+AVC", BASE + T + A),
            (11, f"{B0}+CAC+{tn}+AVC", BASE + C + T + A)]


def prevent_models():
    C, A, T, pr = "o_CAC", "o_AVC", "o_TAC", ["prevent_lp"]
    return [(1, B0, BASE), (2, "PREVENT", pr), (3, "PREVENT+CAC", pr + [C]), (4, "PREVENT+AVC", pr + [A]),
            (5, "PREVENT+TAC", pr + [T]), (6, "PREVENT+CAC+AVC", pr + [C, A]), (7, "PREVENT+CAC+TAC", pr + [C, T]),
            (8, "PREVENT+TAC+AVC", pr + [T, A]), (9, "PREVENT+CAC+TAC+AVC", pr + [C, T, A])]


def _lfit(X, y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return LogisticRegression(C=1.0 / (lam * len(y)), max_iter=5000).fit((X - mu) / sd, y), mu, sd


def fit_model(tr: pd.DataFrame, tests: dict, cols: list, cfg: dict, seed: int) -> dict:
    """Penalised Cox + logistic on tr; predictions on every test set; HR (Wald) and OR (bootstrap) per term."""
    s = cfg["survival"]
    lam = float(s["ridge_lambda"])
    cols = [c for c in cols if tr[c].nunique() > 1]          # constant term in training -> dropped
    out = {"cols": cols}
    if not cols:
        for t, te in tests.items():
            out[(t, "cox")] = np.zeros(len(te)); out[(t, "logit")] = np.zeros(len(te))
        out["HR"], out["OR"] = {}, {}
        return out
    cph = CoxPHFitter(penalizer=lam, l1_ratio=0.0).fit(tr[cols + ["_T", "_E"]].astype(float), "_T", "_E")
    ci = cph.confidence_intervals_
    out["HR"] = {LAB[k]: (np.exp(cph.params_[k]), np.exp(ci.loc[k].values[0]), np.exp(ci.loc[k].values[1])) for k in cols}
    X, y = tr[cols].values.astype(float), tr._E.values
    lr, mu, sd = _lfit(X, y, lam)
    cf = lr.coef_[0] / sd                                      # per original unit step
    rng = np.random.default_rng(seed + 11)
    bo = []
    for _ in range(int(s["n_boot_or"])):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            l2, _, s2 = _lfit(X[i], y[i], lam)
            bo.append(l2.coef_[0] / s2)
    bo = np.array(bo)
    out["OR"] = {LAB[k]: (np.exp(cf[j]),
                          np.exp(np.percentile(bo[:, j], 2.5)) if len(bo) else np.nan,
                          np.exp(np.percentile(bo[:, j], 97.5)) if len(bo) else np.nan) for j, k in enumerate(cols)}
    for t, te in tests.items():
        out[(t, "cox")] = cph.predict_log_partial_hazard(te[cols].astype(float)).values
        out[(t, "logit")] = lr.predict_proba((te[cols].values.astype(float) - mu) / sd)[:, 1]
    return out


# ---------------------------------------------------------------- metrics
def metric(kind, T, E, p):
    try:
        if kind == "cox":
            return concordance_index(T, -p, E) if E.sum() > 0 else np.nan
        return roc_auc_score(E, p) if 0 < E.sum() < len(E) else np.nan
    except Exception:
        return np.nan


def boot(kind, te, p, B, seed):
    """(estimate, 2.5 %, 97.5 %) over B bootstraps of the test set."""
    T, E = te._T.values, te._E.values
    if not np.isfinite(p).all() or E.sum() < 2:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed + 3)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(T), len(T))
        m = metric(kind, T[i], E[i], p[i])
        if np.isfinite(m):
            bs.append(m)
    return (metric(kind, T, E, p), np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan,) * 3


def paired(kind, te, pa, pb, B, seed):
    """Two-sided paired-bootstrap p for metric(pa) - metric(pb)."""
    T, E = te._T.values, te._E.values
    if not (np.isfinite(pa).all() and np.isfinite(pb).all()) or E.sum() < 2:
        return np.nan
    rng = np.random.default_rng(seed + 7099)
    ds = []
    for _ in range(B):
        i = rng.integers(0, len(T), len(T))
        m = metric(kind, T[i], E[i], pa[i]) - metric(kind, T[i], E[i], pb[i])
        if np.isfinite(m):
            ds.append(m)
    ds = np.array(ds)
    return min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())) if len(ds) else np.nan


star = lambda p: "" if not np.isfinite(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
efmt = lambda d: "; ".join(f"{k} {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})" for k, v in d.items()) if d else "n/a"
cfmt = lambda r, st="": "n/a" if not np.isfinite(r[0]) else f"{r[0]:.3f}{st} ({r[1]:.3f}-{r[2]:.3f})"


# ---------------------------------------------------------------- tables
def _run_family(sets: dict, jobs: list, cfg: dict, xref_name: str | None = None):
    """jobs: (part, endpoint, model label, cols, reference key, extra reference key or None)."""
    s = cfg["survival"]
    seed, nj = int(s["seed"]), int(s["n_jobs"])
    Bc, Bp = int(s["n_boot_ci"]), int(s["n_boot_paired"])
    key = lambda j: j[:3]
    fits = Parallel(n_jobs=nj)(delayed(fit_model)(sets[j[0], j[1]]["tr"], {t: sets[j[0], j[1]][t] for t in TESTS},
                                                  j[3], cfg, seed) for j in jobs)
    PR = dict(zip([key(j) for j in jobs], fits))
    BT = [(key(j), t, kd) for j in jobs for t in TESTS for kd in ("cox", "logit")]
    CI = dict(zip(BT, Parallel(n_jobs=nj)(delayed(boot)(kd, sets[k[:2]][t], PR[k][(t, kd)], Bc, seed) for k, t, kd in BT)))
    PT = [(key(j), t, kd, r) for j in jobs for r in (j[4], j[5]) if r is not None and r != key(j) and r in PR
          for t in TESTS for kd in ("cox", "logit")]
    PV = dict(zip(PT, Parallel(n_jobs=nj)(delayed(paired)(kd, sets[k[:2]][t], PR[k][(t, kd)], PR[r][(t, kd)], Bp, seed)
                                          for k, t, kd, r in PT)))
    rows = []
    for j in jobs:
        k = key(j)
        f = PR[k]
        r = {"part": k[0], "endpoint": k[1], "model": k[2], "terms": "+".join(LAB[c] for c in f["cols"]),
             "OR (95% CI)": efmt(f["OR"]), "HR (95% CI)": efmt(f["HR"])}
        for kd, nm in (("cox", "C-index"), ("logit", "AUROC")):
            for t in TESTS:
                c = CI[(k, t, kd)]
                p0 = PV.get((k, t, kd, j[4]), np.nan)
                px = PV.get((k, t, kd, j[5]), np.nan) if j[5] else np.nan
                r[f"{nm}: {t} (95% CI)"] = cfmt(c, star(p0) + ("†" if np.isfinite(px) and px < 0.05 else ""))
                r[f"_{nm} {t}"], r[f"_{nm} {t} low"], r[f"_{nm} {t} high"] = c
                r[f"_p {nm} {t} vs {B0}"] = p0
                if j[5]:
                    r[f"_p {nm} {t} vs {xref_name}"] = px
        for t in TESTS:
            d = sets[k[:2]][t]
            r[f"N / events: {t}"] = f"{len(d):,} / {int(d._E.sum())}"
        rows.append(r)
    return pd.DataFrame(rows)


def note(cfg, extra=""):
    s = cfg["survival"]
    c = s["cutoffs"]
    age = f"age < {s['age_max_exclusive']}, " if s.get("age_max_exclusive") is not None else ""
    return (f"Trained on the internal cohort, frozen and evaluated on internal (apparent) and external; {age}"
            f"{s['horizon_mo']}-month horizon. Ridge lambda = {s['ridge_lambda']} for every model: Cox (lifelines penalizer, "
            f"l1_ratio 0; HR = penalised Wald 95% CI) and L2 logistic on standardised covariates (C = 1 / (lambda x n); "
            f"OR per category step, 95% CI = {s['n_boot_or']} training bootstraps). C-index / AUROC 95% CI = "
            f"{s['n_boot_ci']} bootstraps; stars = paired bootstrap ({s['n_boot_paired']}) vs {B0} on the same set "
            f"(*** p<0.001, ** p<0.01, * p<0.05). {extra}Terms per step: age <{s['age_groups'][0]}/{s['age_groups'][0]}-"
            f"{s['age_groups'][1]}/>={s['age_groups'][1]}, female; Agatston categories 0 (< 1) and [lower, upper) bands: "
            f"CAC {c['cac'][0]}/{c['cac'][1]}, AVC {c['avc'][0]}/{c['avc'][1]}, TAC {c['tac'][0]}/{c['tac'][1]}, "
            f"TAC-A {c['taca'][0]}/{c['taca'][1]}, TAC-D {c['tacd'][0]}/{c['tacd'][1]}. Ridge shrinks HR / OR toward 1.")


def run_survival(df: pd.DataFrame, cfg: dict, out_dir) -> dict:
    """Build Table 5 (calcium models), the TAC-segment follow-up and Table 6 (PREVENT family) CSVs in out_dir."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = cfg["survival"]
    d = prepare(df, cfg)
    INT, EXT = (d.cohort == "internal").values, (d.cohort == "external").values
    if not INT.any() or not EXT.any():
        raise ValueError("cohort column needs both 'internal' and 'external' rows")
    sets, jobs = {}, []
    for ep in s["endpoints"]:
        tr = design(d[INT], ep, cfg).reset_index(drop=True)
        sets["T5", ep] = {"tr": tr, "Internal": tr, "External": design(d[EXT], ep, cfg).reset_index(drop=True)}
        ref = ("T5", ep, f"1 {B0}")
        for k, lab, cols in calcium_models():
            jobs.append(("T5", ep, f"{k} {lab}", cols, ref, None))
    if s.get("tac_segment_followup") and "MACE" in s["endpoints"]:
        t5 = {k: lab for k, lab, _ in calcium_models()}
        for nm, tac in (("TAC-A", ("TACA",)), ("TAC-D", ("TACD",)), ("TAC-A+TAC-D", ("TACA", "TACD"))):
            part = f"FU {nm}"
            sets[part, "MACE"] = sets["T5", "MACE"]
            for k, lab, cols in calcium_models(tac):
                if k in (4, 7, 9, 10, 11):
                    jobs.append((part, "MACE", f"{k} {lab}", cols, ("T5", "MACE", f"1 {B0}"), ("T5", "MACE", f"{k} {t5[k]}")))
    L = _run_family(sets, jobs, cfg, xref_name="same model with TAC")
    L.to_csv(out_dir / "Table_5_long.csv", index=False)
    cols = ["model", "OR (95% CI)", "HR (95% CI)"] + [f"{nm}: {t} (95% CI)" for nm in ("C-index", "AUROC") for t in TESTS] \
        + [f"N / events: {t}" for t in TESTS]
    files = []
    for (part, ep), x in L.groupby(["part", "endpoint"], sort=False):
        extra = ("TAC replaced by the segment term(s); † = differs from the same model with total TAC (p < 0.05). "
                 if part.startswith("FU") else "")
        W = pd.concat([x[cols], pd.DataFrame([{"model": note(cfg, extra)}])], ignore_index=True).fillna("")
        name = f"Table_5_{ep}.csv" if part == "T5" else f"Table_5_followup_{part[3:].replace('+', '')}_{ep}.csv"
        W.to_csv(out_dir / name, index=False)
        files.append(name)

    if s.get("prevent") and "prevent_lp" in d and d.prevent_lp.notna().sum() > 0:
        dp = d[d.prevent_lp.notna()]
        INTp, EXTp = (dp.cohort == "internal").values, (dp.cohort == "external").values
        psets, pjobs = {}, []
        for ep in s["endpoints"]:
            tr = design(dp[INTp], ep, cfg).reset_index(drop=True)
            psets["T6", ep] = {"tr": tr, "Internal": tr, "External": design(dp[EXTp], ep, cfg).reset_index(drop=True)}
            for k, lab, c in prevent_models():
                pjobs.append(("T6", ep, f"{k} {lab}", c, ("T6", ep, f"1 {B0}"), ("T6", ep, "2 PREVENT") if k > 2 else None))
        P = _run_family(psets, pjobs, cfg, xref_name="PREVENT")
        P.to_csv(out_dir / "Table_6_PREVENT_long.csv", index=False)
        for ep, x in P.groupby("endpoint", sort=False):
            n = note(cfg, "Only CTs with a PREVENT score; PREVENT term = logit of the 10-year risk; † = differs from "
                          "model 2 PREVENT (p < 0.05). ")
            W = pd.concat([x[cols], pd.DataFrame([{"model": n}])], ignore_index=True).fillna("")
            W.to_csv(out_dir / f"Table_6_PREVENT_{ep}.csv", index=False)
            files.append(f"Table_6_PREVENT_{ep}.csv")
    flow = pd.DataFrame([{"set": t, "N analysed": int(m.sum())} for t, m in (("Internal", INT), ("External", EXT))])
    flow.to_csv(out_dir / "cohort_flow.csv", index=False)
    return {"files": files, "seconds": round(time.time() - t0, 1), "long": L}
