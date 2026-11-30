import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from tablekit import pairwise_pvalues


@pytest.fixture
def scores():
    rng = np.random.default_rng(42)
    a = rng.normal(size=40)
    b = 0.8 * a + rng.normal(size=40)
    c = rng.normal(size=40)
    return pd.DataFrame({'a': a, 'b': b, 'c': c})


def p_value(df, x, y):
    return pearsonr(df[x], df[y])[1]


def test_stars_mark_significant_pairs(scores):
    table = pairwise_pvalues(scores)
    assert table.at['a', 'b'] == '***'
    assert table.at['a', 'c'] == ''


def test_raw_pvalues(scores):
    table = pairwise_pvalues(scores, stars=False, decimals=4)
    assert float(table.at['a', 'c']) == pytest.approx(p_value(scores, 'a', 'c'), abs=1e-4)


def test_bonferroni_adjusts_pvalues(scores):
    table = pairwise_pvalues(scores, padjust='bonf', stars=False, decimals=4)
    for x, y in [('a', 'b'), ('a', 'c'), ('b', 'c')]:
        assert float(table.at[x, y]) == pytest.approx(min(3 * p_value(scores, x, y), 1), abs=1e-4)


def test_holm_adjusts_pvalues(scores):
    table = pairwise_pvalues(scores, padjust='holm', stars=False, decimals=4)
    smallest = min(p_value(scores, x, y) for x, y in [('a', 'b'), ('a', 'c'), ('b', 'c')])
    assert min(float(table.at[x, y]) for x, y in [('a', 'b'), ('a', 'c'), ('b', 'c')]) == pytest.approx(
        3 * smallest, abs=1e-4)


def test_spearman_runs(scores):
    table = pairwise_pvalues(scores, method='spearman', stars=False)
    assert list(table.columns) == ['a', 'b', 'c']
