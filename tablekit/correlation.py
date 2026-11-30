import numpy as np

from .multicomp import multicomp


def pairwise_pvalues(df, method="pearson", padjust=None, stars=True, decimals=3,
                     pval_stars={0.001: "***", 0.01: "**", 0.05: "*"}):
    """
    Table of p-values for every pair of columns.

    Parameters
    ----------
    df : :py:class:`pandas.DataFrame`
        Input dataframe.
    method : str
        Correlation method. Can be either 'pearson' or 'spearman'.
    padjust : string or None
        Method used for testing and adjustment of pvalues ('none', 'bonf' or 'holm').
    stars : boolean
        If True, only significant p-values are displayed as stars using the
        pre-defined thresholds of ``pval_stars``. If False, all the raw
        p-values are displayed.
    decimals : int
        Number of decimals to display for raw p-values.

    Returns
    -------
    pvalues : :py:class:`pandas.DataFrame`
        P-values above the diagonal, of type str.
    """
    from numpy import triu_indices_from as tif
    from numpy import format_float_positional as ffp
    from scipy.stats import pearsonr, spearmanr

    assert method in ["pearson", "spearman"], "Method is not recognized."
    if method == "pearson":
        mat_upper = df.corr(method=lambda x, y: pearsonr(x, y)[1], numeric_only=True)
    else:
        mat_upper = df.corr(method=lambda x, y: spearmanr(x, y)[1], numeric_only=True)

    if padjust is not None:
        pvals = mat_upper.to_numpy()[tif(mat_upper, k=1)]
        mat_upper.to_numpy()[tif(mat_upper, k=1)] = multicomp(pvals, method=padjust)

    def replace_pval(x):
        for key, value in pval_stars.items():
            if x < key:
                return value
        return ""

    if stars:
        mat_upper = mat_upper.applymap(replace_pval)
    else:
        mat_upper = mat_upper.applymap(lambda x: ffp(x, precision=decimals))
    return mat_upper
