import numpy as np
import pandas as pd

from calcification_phenotype.km import plot_km
from calcification_phenotype.survival import code, design, prepare, run_survival


def test_category_coding():
    assert list(code([0, 0.9, 1, 99, 100, 299, 300, 5000], 100, 300)) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert list(code([499, 500, 2499, 2500], 500, 2500)) == [1, 2, 2, 3]


def test_design_rules(cfg):
    d = pd.DataFrame({"mace_event": [0, 1, 0, 1], "mace_time_mo": [40.0, 70.0, 30.0, 0.2],
                      "death_event": [1, 0, 0, 0], "death_time_mo": [40.0, 80.0, 30.0, 50.0]})
    m = design(d, "MACE", cfg)
    assert m._T.tolist() == [34, 60, 30, 1]          # died without MACE -> censored 6 months before death
    assert m._E.tolist() == [0, 0, 0, 1]             # MACE at 70 months is beyond the 60-month horizon
    c = design(d, "Composite", cfg)
    assert c._E.tolist() == [1, 0, 0, 1] and c._T.tolist() == [40, 60, 30, 1]


def test_survival_end_to_end(fake_dir, cfg, tmp_path):
    df = pd.read_csv(fake_dir / "cohort.csv")
    r = run_survival(df, cfg, tmp_path)
    for f in ("Table_5_MACE.csv", "Table_5_Death.csv", "Table_5_Composite.csv", "Table_6_PREVENT_MACE.csv",
              "Table_5_followup_TAC-ATAC-D_MACE.csv"):
        assert (tmp_path / f).exists(), f
    L = r["long"]
    full = L[(L.part == "T5") & (L.endpoint == "MACE") & L.model.str.startswith("11 ")].iloc[0]
    base = L[(L.part == "T5") & (L.endpoint == "MACE") & L.model.str.startswith("1 ")].iloc[0]
    assert 0.6 < full["_C-index External"] < 0.9
    assert full["_C-index External"] > base["_C-index External"]
    t5 = pd.read_csv(tmp_path / "Table_5_MACE.csv")
    assert len(t5) == 12                              # 11 models + note row


def test_prevent_optional(fake_dir, cfg, tmp_path):
    df = pd.read_csv(fake_dir / "cohort.csv").drop(columns=["prevent_10y"])
    cfg["survival"]["tac_segment_followup"] = False
    cfg["survival"]["endpoints"] = ["MACE"]
    r = run_survival(df, cfg, tmp_path)
    assert r["files"] == ["Table_5_MACE.csv"]


def test_age_filter(fake_dir, cfg):
    d = prepare(pd.read_csv(fake_dir / "cohort.csv"), cfg)
    assert d.age.max() < 80


def test_km_png(fake_dir, cfg, tmp_path):
    r = plot_km(pd.read_csv(fake_dir / "cohort.csv"), cfg, tmp_path / "km.png")
    assert (tmp_path / "km.png").stat().st_size > 10000
    assert set(r["summary"].territory) == {"CAC", "TAC", "AVC"}
