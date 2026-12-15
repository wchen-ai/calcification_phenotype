import numpy as np

from calcification_phenotype.scoring import cac_class, score_labels, territory_scores


def test_agatston_cube():
    hu = np.zeros((10, 10, 10), np.float32)
    m = np.zeros(hu.shape, bool)
    m[3:6, 3:6, 3:6] = True
    hu[m] = 450.0
    r = territory_scores(hu, m, 1.0)
    # 3 slices x 9 px x round(1/3, 3) x weight 4
    assert abs(r["agatston"] - 3 * 9 * 0.333 * 4) < 1e-6
    assert r["mm3"] == 27.0


def test_small_lesions_dropped():
    hu = np.full((10, 10, 10), 450.0, np.float32)
    m = np.zeros(hu.shape, bool)
    m[2, 2:5, 2] = True            # 3 px per slice in one slice -> dropped (needs > 3)
    assert territory_scores(hu, m, 1.0)["agatston"] == 0.0


def test_score_labels_and_class():
    hu = np.full((8, 8, 8), 250.0, np.float32)
    lab = np.zeros(hu.shape, np.uint8)
    lab[1:3, 1:3, 1] = 2             # TAC-A, 4 px -> kept, weight 2
    lab[5:7, 5:7, 5] = 3             # TAC-D
    r = score_labels(hu, lab, 1.0)
    assert r["taca_agatston"] > 0 and r["tacd_agatston"] > 0 and r["cac_agatston"] == 0
    assert abs(r["tac_agatston"] - r["taca_agatston"] - r["tacd_agatston"]) < 1e-9
    assert [cac_class(v) for v in (0, 0.5, 1, 99.9, 100, 299, 300)] == [0, 0, 1, 1, 2, 2, 3]
