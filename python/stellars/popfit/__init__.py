"""Population fitting (DesiSubstructure PopFitv2): the Rust kernels, re-exported. pop_terms(X, A, half_width, tx, tw, seq, k_sigma) ->
(like, minq): per star the weighted Gaussian sum over a template sorted in r, and the smallest quadratic form to its sequence points."""
from ..stellars import pop_terms  # noqa: F401
