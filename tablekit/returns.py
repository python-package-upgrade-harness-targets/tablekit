import pandas as pd
from scipy import stats


def get_forward_returns_columns(columns):
    return [c for c in columns if c.endswith("D")]


def _reindex_to_freq(result, freq):
    """Use the existing index frequency without selecting a new one.

    ``DataFrame.asfreq(None)`` uses daily spacing and can drop intraday rows.
    """
    if freq is None:
        return result
    return result.asfreq(freq)


def factor_information_coefficient(factor_data, by_group=False):
    """
    Computes the Spearman Rank Correlation based Information Coefficient (IC)
    between factor values and N period forward returns for each period in
    the factor index.

    Parameters
    ----------
    factor_data : pd.DataFrame - MultiIndex
        A MultiIndex DataFrame indexed by date (level 0) and asset (level 1),
        containing the values for a single alpha factor, forward returns for
        each period, the factor quantile/bin that factor value belongs to, and
        (optionally) the group the asset belongs to.
    by_group : bool
        If True, compute period wise IC separately for each group.

    Returns
    -------
    ic : pd.DataFrame
        Spearman Rank correlation between factor and
        provided forward returns.
    """

    def src_ic(group):
        f = group["factor"]
        _ic = group[get_forward_returns_columns(factor_data.columns)].apply(
            lambda x: stats.spearmanr(x, f)[0]
        )
        return _ic

    date_idx = factor_data.index.names.index("date")
    freq = factor_data.index.levels[date_idx].freq

    factor_data = factor_data.copy()

    grouper = [factor_data.index.get_level_values("date")]

    if by_group:
        grouper.append("group")

    ic = factor_data.groupby(grouper, observed=True).apply(src_ic)
    if by_group:
        return ic
    else:
        return _reindex_to_freq(ic, freq)


def mean_information_coefficient(
    factor_data, by_group=False, by_time=None
):
    """
    Get the mean information coefficient of specified groups.
    Answers questions like:
    What is the mean IC for each month?
    What is the mean IC for each group for our whole timerange?
    What is the mean IC for for each group, each week?

    Parameters
    ----------
    factor_data : pd.DataFrame - MultiIndex
        A MultiIndex DataFrame indexed by date (level 0) and asset (level 1),
        containing the values for a single alpha factor, forward returns for
        each period, the factor quantile/bin that factor value belongs to, and
        (optionally) the group the asset belongs to.
    by_group : bool
        If True, take the mean IC for each group.
    by_time : str (pd time_rule), optional
        Time window to use when taking mean IC.
        See http://pandas.pydata.org/pandas-docs/stable/timeseries.html
        for available options.

    Returns
    -------
    ic : pd.DataFrame
        Mean Spearman Rank correlation between factor and provided
        forward price movement windows.
    """

    ic = factor_information_coefficient(factor_data, by_group)

    grouper = []
    if by_time is not None:
        grouper.append(pd.Grouper(freq=by_time))
    if by_group:
        grouper.append("group")

    if len(grouper) == 0:
        ic = ic.mean()

    else:
        ic = ic.reset_index().set_index("date").groupby(grouper).mean()

    return ic


def daily_returns(cumrets):
    """Daily returns from cumulative returns sampled at any frequency."""
    cumrets = cumrets.resample("1D").last().fillna(method="ffill")
    returns = cumrets.pct_change().fillna(0)
    return returns


def daily_positions(positions):
    """Daily position weights, with the remainder held as cash."""
    positions = positions.resample("1D").sum().fillna(method="ffill")
    positions = positions.div(positions.abs().sum(axis=1), axis=0).fillna(0)
    positions["cash"] = 1.0 - positions.sum(axis=1)
    return positions
