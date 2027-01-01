import numpy as np

from src.backtest import christoffersen_independence, kupiec_pof
from src.risk import historical_var_es, normal_var_es, verify_student_t_es


def test_historical_var_is_positive_loss():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, size=2000)
    var, es = historical_var_es(x, 0.99)
    assert var > 0
    assert es >= var


def test_normal_es_exceeds_var():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0002, 0.01, size=3000)
    var, es = normal_var_es(x, 0.95)
    assert es > var > 0


def test_student_t_es_matches_simulation():
    check = verify_student_t_es()
    assert check["var_abs_err"] < 0.05
    assert check["es_abs_err"] < 0.08


def test_kupiec_and_christoffersen_flags():
    hits = np.zeros(250, dtype=int)
    hits[:10] = 1
    uc = kupiec_pof(hits, 0.99)
    assert uc["reject_5pct"]
    clustered = np.zeros(400, dtype=int)
    clustered[20:32] = 1
    ind = christoffersen_independence(clustered)
    assert ind["reject_5pct"]
