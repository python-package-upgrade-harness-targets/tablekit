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
