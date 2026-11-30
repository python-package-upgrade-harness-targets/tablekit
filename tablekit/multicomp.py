import numpy as np


def multicomp(pvals, method="holm"):
    """Adjust p-values for multiple comparisons ("none", "bonf" or "holm")."""
    pvals = np.asarray(pvals, dtype=float)
    n = pvals.size
    if method == "none":
        return pvals.copy()
    if method == "bonf":
        return np.clip(pvals * n, 0, 1)
    if method == "holm":
        order = np.argsort(pvals)
        stepped = np.maximum.accumulate(pvals[order] * np.arange(n, 0, -1))
        adjusted = np.empty(n)
        adjusted[order] = np.clip(stepped, 0, 1)
        return adjusted
    raise ValueError(f"unknown method {method!r}")
