# Reproducibility package

**Paper:** "When Does the Preferred Second Diagnostic Test Depend on Residual
Uncertainty? A Multi-Criteria Analysis Across Five Clinical Decisions"

This package regenerates the computed tables of the manuscript (Tables 4, 5
and 8 to 13) and the additional quantities reported in the text, from the
candidate inputs and fixed random seeds.

## Contents

- `run_analysis.py`: the analysis script. Depends only on numpy and scipy.
- `make_figure2.py`: draws Figure 2 (requires matplotlib).
- `input_data.csv`: the extraction table, giving each candidate's accuracy
  representation, cost, radiation dose, burden coding, access coding and
  manuscript reference number. It matches Table 2 and is provided as a
  readable reference; the script holds the same values in `DISEASES`.
- `requirements.txt`: minimum package versions.
- `output/`: created on run; one CSV per output and the saved weight matrix
  `W_MAIN.npy`.

## Usage

```
pip install -r requirements.txt
python run_analysis.py
python make_figure2.py
```

The full run takes roughly 20-30 minutes on a laptop, most of it in the cost
draws for Table 9.

## Outputs

| Output file | Manuscript item | Content |
|---|---|---|
| `table4.csv` | Table 4 | Pareto dominance and top-rank feasibility at p = 0.5 |
| `table5.csv` | Table 5 | Rank-switch proportion and adaptive-policy gain |
| `rank_acceptability.csv` | Sec. 4 | Top-rank shares by posterior value; median weights of draws ranking ELF first at p = 0.5 |
| `table8.csv` | Table 8 | Switch proportion under access and burden scenarios |
| `grid401.csv` | Sec. 3.3 | Switch proportion on the 49-point and 401-point posterior grids |
| `table9.csv` | Table 9 | Switch-proportion ranges under per-candidate cost multipliers |
| `table10.csv` | Table 10 | Switch proportion under loss ratios 1, 2, 5 and 10 |
| `table11.csv` | Table 11 | Switch proportion under Dirichlet concentration alpha |
| `table12.csv` | Table 12 | Alzheimer's switch proportion and strict feasibility across the PET accuracy grid |
| `table13.csv` | Table 13 | Pulmonary embolism switch proportion across the D-dimer and CTPA accuracy grid |
| `prostate_shrinkage.csv` | Sec. 3.3 | Prostate results with the blood and urine test separations scaled by 0.75 and 0.5 |
| `csf_fixed_threshold.csv` | Sec. 3.3 | Alzheimer's switch proportion by loss ratio with CSF represented by its equal-loss operating point |
| `cost_anchor.csv` | Sec. 3.3 | Switch proportion with the cost anchor at the highest cost among candidates not dominated at p = 0.5 |

Tables 6 and 7 are scenario codings, not computed outputs. They appear as
`ACCESS_SCENARIOS` and `BURDEN_SCENARIOS` in `run_analysis.py`.

## Settings

- Preference weights: 200,000 Dirichlet draws, seed 20260914. The alpha = 1
  draw is reused by every analysis except the alpha sensitivity, which draws
  each alpha from a generator initialized with the same seed.
- Posterior grid: 49 equally spaced points from 0.02 to 0.98.
- Loss ratios: CFP = 1 and CFN = r.
- Diagnostic-value anchor: the maximum of V(p) for the loss ratio,
  CFN x CFP / (CFN + CFP), which is 0.5 under equal losses.
- Cost anchor: the highest candidate cost in each problem.
- Table 9: a generator with seed 20260915 supplies, for each problem in turn,
  200 draws of independent per-candidate multipliers from U(0.7, 1.3) and
  then 200 draws from a log-uniform distribution on (0.5, 2). The cost anchor
  is re-set to the highest perturbed cost in each draw.
- Table 12 uses the exact 95% confidence limits of PET sensitivity and
  specificity together with intermediate values.

## Model summary

Four criteria (expected diagnostic loss reduction, cost, burden and access)
are combined additively. Continuous-score candidates are represented by
their AUC under an equal-variance binormal model with the Bayes-optimal
threshold for each posterior value and loss ratio. Fixed-threshold
candidates use the Bayes-optimal action after each test result, computed
from the reported sensitivity and specificity. Derivations are in the
Methods and Appendix A1-A2.

## Not included

Appendix Table A4 can be derived from `W_MAIN.npy` and `adaptive_gain()`.
Figure 1 is a schematic and has no generating code.
