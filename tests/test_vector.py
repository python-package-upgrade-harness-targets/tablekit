import numpy as np
import pandas as pd

from tablekit import case_when, coalesce, if_else, na_if


def test_coalesce():
    df = pd.DataFrame({
        'a': [1, np.nan, np.nan, np.nan, np.nan],
        'b': [2, 3, np.nan, np.nan, np.nan],
        'c': [np.nan, np.nan, 4, 5, np.nan],
        'd': [6, 7, 8, 9, np.nan],
    })
    result = coalesce(df.a, df.b, df.c, df.d)
    assert df.assign(coal=[1, 3, 4, 5, np.nan]).equals(df.assign(coal=result))


def test_coalesce_all_missing_row():
    a = pd.Series([np.nan, 1.0, np.nan], index=[0, 1, 2])
    b = pd.Series([5.0, 6.0, np.nan], index=[0, 1, 2])
    np.testing.assert_array_equal(coalesce(a, b), [5.0, 1.0, np.nan])


def test_case_when():
    df = pd.DataFrame({'num': np.arange(31)})
    expected = ['fizzbuzz' if i % 15 == 0 else 'fizz' if i % 3 == 0 else 'buzz' if i % 5 == 0 else str(i)
                for i in range(31)]
    result = case_when([df.num % 15 == 0, 'fizzbuzz'],
                       [df.num % 3 == 0, 'fizz'],
                       [df.num % 5 == 0, 'buzz'],
                       [True, df.num.astype(str)])
    assert list(result) == expected


def test_if_else():
    a = pd.Series([1, 2, 3])
    assert list(if_else(a % 2 == 0, 'even', 'odd')) == ['odd', 'even', 'odd']


def test_na_if():
    result = na_if(pd.Series([1.0, 2.0, 3.0]), 2)
    assert result.equals(pd.Series([1.0, np.nan, 3.0]))
