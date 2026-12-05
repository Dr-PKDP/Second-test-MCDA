#!/usr/bin/env python3
"""Appendix A1 and A2 checks for the equal-variance binormal model.

A1: for every pair of AUC-based candidates in the same problem, the
difference in expected loss reduction under equal losses is evaluated on a
fine posterior grid and checked for non-negativity (more accurate minus less
accurate), unimodality and symmetry about p = 0.5.
A2: the maximizer of V(p) is located for four AUC values and four loss
ratios and compared with the no-test threshold 1 / (1 + r).
"""
import itertools

import numpy as np
from scipy.optimize import minimize_scalar

from run_analysis import DISEASES, V_auc

p = np.linspace(1e-4, 1 - 1e-4, 20001)
print("A1: equal-variance binormal pairs")
for dis, cands in DISEASES.items():
    aucs = [(c[0], c[2]) for c in cands if c[1] == "auc"]
    for (n1, a1), (n2, a2) in itertools.combinations(aucs, 2):
        (hi, ahi), (lo, alo) = sorted([(n1, a1), (n2, a2)], key=lambda t: -t[1])
        dv = V_auc(p, ahi) - V_auc(p, alo)
        k = int(np.argmax(dv))
        steps = np.sign(np.diff(dv))
        steps = steps[steps != 0]
        unimodal = np.all(steps[: np.argmin(steps > 0)] > 0) and np.all(steps[np.argmin(steps > 0):] < 0)
        sym = np.max(np.abs(dv - dv[::-1]))
        print(f"  {dis}: {hi} - {lo}: min {dv.min():.2e}, peak at p = {p[k]:.4f}, "
              f"unimodal {unimodal}, max asymmetry {sym:.1e}")

print("A2: maximizer of V(p) against 1 / (1 + r)")
worst = 0.0
for auc in (0.70, 0.80, 0.90, 0.95):
    for r in (1, 2, 5, 10):
        grid = np.linspace(1e-4, 1 - 1e-4, 10001)
        g = grid[np.argmax(V_auc(grid, auc, r, 1.0))]
        res = minimize_scalar(lambda q: -V_auc(q, auc, r, 1.0), bounds=(max(g - 1e-3, 1e-6), min(g + 1e-3, 1 - 1e-6)),
                              method="bounded", options={"xatol": 1e-12})
        err = abs(res.x - 1 / (1 + r))
        worst = max(worst, err)
        print(f"  AUC {auc:.2f}, r = {r:2d}: argmax {res.x:.10f}, threshold {1 / (1 + r):.10f}, |diff| {err:.1e}")
print(f"  largest difference {worst:.1e}")
