import pandas as pd
import pytest

from tablekit import intersect, set_diff, union


@pytest.fixture
def left():
    return pd.DataFrame({'x1': ['A', 'B', 'C'], 'x2': [1, 2, 3]})


@pytest.fixture
def right():
    return pd.DataFrame({'x1': ['B', 'C', 'D'], 'x2': [2, 3, 4]})


def test_union(left, right):
    expected = pd.DataFrame({'x1': ['A', 'B', 'C', 'D'], 'x2': [1, 2, 3, 4]}, index=[0, 1, 2, 2])
    assert union(left, right).equals(expected)


def test_union_keep_last(left, right):
    expected = pd.DataFrame({'x1': ['A', 'B', 'C', 'D'], 'x2': [1, 2, 3, 4]}, index=[0, 0, 1, 2])
    assert union(left, right, keep='last').equals(expected)


def test_union_with_index(left, right):
    left, right = left.set_index('x1'), right.set_index('x1')
    expected = pd.DataFrame({'x2': [1, 2, 3, 4]}, index=pd.Index(['A', 'B', 'C', 'D'], name='x1'))
    assert union(left, right, index=True).equals(expected)


def test_union_rejects_different_columns(left, right):
    with pytest.raises(ValueError, match='not compatible'):
        union(left, right.rename(columns={'x2': 'x3'}))


def test_intersect(left, right):
    assert intersect(left, right).equals(pd.DataFrame({'x1': ['B', 'C'], 'x2': [2, 3]}))


def test_set_diff(left, right):
    assert set_diff(left, right).equals(pd.DataFrame({'x1': ['A'], 'x2': [1]}))
