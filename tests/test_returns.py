import numpy as np
import pandas as pd

from tablekit import daily_positions, daily_returns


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


def test_daily_returns_uses_last_value_of_each_day():
    stamps = pd.to_datetime(['2024-01-04 09:00', '2024-01-04 16:00', '2024-01-05 09:00', '2024-01-05 16:00'])
    result = daily_returns(pd.Series([1.0, 2.0, 3.0, 4.0], index=stamps))
    np.testing.assert_allclose(result, [0, 1.0])
