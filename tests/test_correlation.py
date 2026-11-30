import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from tablekit import rcorr


@pytest.fixture
def scores():
    rng = np.random.default_rng(42)
    a = rng.normal(size=40)
    b = 0.8 * a + rng.normal(size=40)
    c = rng.normal(size=40)
    return pd.DataFrame({'a': a, 'b': b, 'c': c})


def p_value(df, x, y):
    return pearsonr(df[x], df[y])[1]


def test_rcorr_lower_triangle_and_diagonal(scores):
    corr = rcorr(scores)
    assert [corr.at[c, c] for c in corr.columns] == ['-', '-', '-']
    assert corr.at['b', 'a'] == str(round(pearsonr(scores['a'], scores['b'])[0], 3))


def test_rcorr_stars(scores):
    corr = rcorr(scores)
    assert corr.at['a', 'c'] == ''
    expected = '***' if p_value(scores, 'a', 'b') < 0.001 else '**' if p_value(scores, 'a', 'b') < 0.01 else '*'
    assert corr.at['a', 'b'] == expected


def test_rcorr_bonferroni_adjusts_pvalues(scores):
    corr = rcorr(scores, padjust='bonf', stars=False, decimals=4)
    for x, y in [('a', 'b'), ('a', 'c'), ('b', 'c')]:
        assert float(corr.at[x, y]) == pytest.approx(min(3 * p_value(scores, x, y), 1), abs=1e-4)


def test_rcorr_upper_n(scores):
    corr = rcorr(scores, upper='n')
    assert corr.at['a', 'c'] == 40
    assert corr.at['a', 'a'] == '-'
