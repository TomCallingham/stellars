# stellars.popfit — for the RIVERS project

This subfolder (`python/stellars/popfit/` and the Rust side in `src/popfit/`) belongs to the **RIVERS / DESI substructure project**
(`~/Projects/DesiSubstructure`, `ClaudeScratch/PopFitv2`): the hot loops of the stream population fit (isochrone x IMF x binaries x
selection function along an orbit, compared with members' g, r, z).

stellars itself is Tom's catch-all isochrone module, used by other projects. Rules for this subfolder:
- keep everything RIVERS-specific here; do not change the rest of stellars for it (other projects may rely on it);
- the only shared-file edits are additive: `src/lib.rs` exports `pop_terms` from `crate::popfit::kernel`, and `Cargo.toml` adds the
  `numpy` and `rayon` dependencies;
- the Python-side model (templates, selection functions, fitting) lives in DesiSubstructure `ClaudeScratch/PopFitv2`; this package only
  holds the kernels it calls.

Kernel: `pop_terms(X, A, half_width, tx, tw, seq, k_sigma, n_threads=0) -> (like, minq)` (n_threads 0 = rayon global pool) — per star, the weighted Gaussian sum over a template sorted
in M_r (only points within `half_width` in M_r, with a full-template fallback for far-tail stars), and the smallest quadratic form to the
sequence points. Rebuild after editing: `maturin develop --release`.
