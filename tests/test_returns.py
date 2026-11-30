import numpy as np
import pandas as pd

from tablekit import daily_positions, daily_returns, mean_information_coefficient


def weekend_gap():
    return pd.to_datetime(['2024-01-04', '2024-01-05', '2024-01-08'])


def test_daily_returns_carries_weekend_forward():
    result = daily_returns(pd.Series([1.0, 1.1, 1.21], index=weekend_gap()))
    np.testing.assert_allclose(result, [0, 0.1, 0, 0, 0.1], atol=1e-12)


def test_daily_positions_weekend_is_cash():
    positions = pd.DataFrame({'AAPL': [1.0, 3.0, 2.0], 'MSFT': [1.0, 1.0, 2.0]}, index=weekend_gap())
    result = daily_positions(positions)
    np.testing.assert_allclose(result['AAPL'], [0.5, 0.75, 0, 0, 0.5])
    np.testing.assert_allclose(result['cash'], [0, 0, 1, 1, 0], atol=1e-12)


def factor_data():
    dates = pd.date_range('2024-01-01', periods=2, name='date')
    assets = list('ABCD')
    index = pd.MultiIndex.from_product([dates, assets], names=['date', 'asset'])
    groups = pd.CategoricalIndex(['tech', 'tech', 'bank', 'bank'] * 2, categories=['tech', 'bank', 'energy'])
    return pd.DataFrame({'1D': [0.1, 0.2, 0.4, 0.3, 0.2, 0.1, 0.3, 0.4],
                         'factor': [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
                         'group': groups}, index=index)


def test_mean_information_coefficient_by_group_lists_every_group():
    ic = mean_information_coefficient(factor_data(), by_group=True)
    assert list(ic.index) == ['tech', 'bank', 'energy']
    assert ic['1D'].isna().tolist() == [False, False, True]


def test_mean_information_coefficient_by_group_values():
    ic = mean_information_coefficient(factor_data(), by_group=True)
    np.testing.assert_allclose(ic.loc[['tech', 'bank'], '1D'], [0.0, 0.0], atol=1e-12)


def test_mean_information_coefficient_overall():
    ic = mean_information_coefficient(factor_data())
    assert list(ic.index) == ['1D']
    assert np.isfinite(ic['1D'])


def test_daily_returns_uses_last_value_of_each_day():
    stamps = pd.to_datetime(['2024-01-04 09:00', '2024-01-04 16:00', '2024-01-05 09:00', '2024-01-05 16:00'])
    result = daily_returns(pd.Series([1.0, 2.0, 3.0, 4.0], index=stamps))
    np.testing.assert_allclose(result, [0, 1.0])
