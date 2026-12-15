import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_maker():
    spec = importlib.util.spec_from_file_location("make_fake_data", ROOT / "scripts" / "make_fake_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def fake_dir(tmp_path_factory):
    """Fresh fake dataset (same fixed seed as data/fake) in a temporary folder."""
    out = tmp_path_factory.mktemp("fake")
    m = _load_maker()
    m.make_phantom(out)
    m.make_cohort(out)
    return out


@pytest.fixture()
def cfg():
    from calcification_phenotype.config import load_config
    return load_config(overrides={"survival": {"n_boot_ci": 20, "n_boot_paired": 20, "n_boot_or": 10, "n_jobs": 2}})
