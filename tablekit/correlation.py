import numpy as np

from .multicomp import multicomp


def rcorr(
    self,
    method="pearson",
    upper="pval",
    decimals=3,
    padjust=None,
    stars=True,
    pval_stars={0.001: "***", 0.01: "**", 0.05: "*"},
):
    """
    Correlation matrix of a dataframe with p-values and/or sample size on the
    upper triangle (tablekit function).

    This method is a faster, but less exhaustive, matrix-version of the
    pairwise version. It is based on the
    :py:func:`pandas.DataFrame.corr` method. Missing values are automatically
    removed from each pairwise correlation.

    Parameters
    ----------
    self : :py:class:`pandas.DataFrame`
        Input dataframe.
    method : str
        Correlation method. Can be either 'pearson' or 'spearman'.
    upper : str
        If 'pval', the upper triangle of the output correlation matrix shows
        the p-values. If 'n', the upper triangle is the sample size used in
        each pairwise correlation.
    decimals : int
        Number of decimals to display in the output correlation matrix.
    padjust : string or None
        Method used for testing and adjustment of pvalues.

        * ``'none'``: no correction
        * ``'bonf'``: one-step Bonferroni correction
        * ``'holm'``: step-down method using Bonferroni adjustments
    stars : boolean
        If True, only significant p-values are displayed as stars using the
        pre-defined thresholds of ``pval_stars``. If False, all the raw
        p-values are displayed.
    pval_stars : dict
        Significance thresholds. Default is 3 stars for p-values < 0.001,
        2 stars for p-values < 0.01 and 1 star for p-values < 0.05.

    Returns
    -------
    rcorr : :py:class:`pandas.DataFrame`
        Correlation matrix, of type str.
    """
    from numpy import triu_indices_from as tif
    from numpy import format_float_positional as ffp
    from scipy.stats import pearsonr, spearmanr

    # Safety check
    assert isinstance(pval_stars, dict), "pval_stars must be a dictionnary."
    assert isinstance(decimals, int), "decimals must be an int."
    assert method in ["pearson", "spearman"], "Method is not recognized."
    assert upper in ["pval", "n"], "upper must be either `pval` or `n`."
    mat = self.corr(method=method, numeric_only=True).round(decimals)
    if upper == "n":
        mat_upper = self.corr(method=lambda x, y: len(x), numeric_only=True).astype(int)
    else:
        if method == "pearson":
            mat_upper = self.corr(method=lambda x, y: pearsonr(x, y)[1], numeric_only=True)
        else:
            # Method = 'spearman'
            mat_upper = self.corr(method=lambda x, y: spearmanr(x, y)[1], numeric_only=True)

        if padjust is not None:
            pvals = mat_upper.to_numpy()[tif(mat, k=1)]
            mat_upper.to_numpy()[tif(mat, k=1)] = multicomp(pvals, method=padjust)

    # Convert r to text
    mat = mat.astype(str)
    # Inplace modification of the diagonal
    np.fill_diagonal(mat.to_numpy(), "-")

    if upper == "pval":

        def replace_pval(x):
            for key, value in pval_stars.items():
                if x < key:
                    return value
            return ""

        if stars:
            # Replace p-values by stars
            mat_upper = mat_upper.applymap(replace_pval)
        else:
            mat_upper = mat_upper.applymap(lambda x: ffp(x, precision=decimals))

    # Replace upper triangle by p-values or n
    mat.to_numpy()[tif(mat, k=1)] = mat_upper.to_numpy()[tif(mat, k=1)]
    return mat
