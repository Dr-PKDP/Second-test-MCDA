# Reproducibility package

**Paper:** "When Does the Preferred Second Diagnostic Test Depend on Residual
Uncertainty? A Multi-Criteria Analysis Across Five Clinical Decisions"

This package regenerates the computed tables of the manuscript (Tables 4, 5,
8 to 13 and A4), Figure 2, the Appendix A1 and A2 checks and the sensitivity
results reported in the text, from the candidate inputs and fixed random
seeds.

## Contents

- `run_analysis.py`: the analysis script. Depends only on numpy and scipy.
- `appendix_checks.py`: the Appendix A1 and A2 checks.
- `make_figure2.py`: draws Figure 2 (requires matplotlib).
- `input_data.csv`: the candidate inputs of Table 3 (accuracy representation,
  cost, radiation dose, burden and access coding, reference number). The
  scripts read all candidate values from this file.
- `requirements.txt`: minimum package versions.
- `output/`: created on run; one CSV per output and the saved weight matrix
  `W_MAIN.npy`.

## Usage

```
pip install -r requirements.txt
python run_analysis.py
python appendix_checks.py
python make_figure2.py
```

The full run takes roughly 30-40 minutes on a laptop, most of it in the cost
draws for Table 10.

## Outputs

| Output file | Manuscript item | Content |
|---|---|---|
| `table5.csv` | Table 5 | Pareto dominance and top-rank feasibility at p = 0.5 |
| `table6.csv` | Table 6 | Rank-switch proportion and adaptive-policy gain |
| `rank_acceptability.csv` | Sec. 4 | Top-rank shares by posterior value; median weights of draws ranking ELF first at p = 0.5 |
| `table9.csv` | Table 9 | Switch proportion under access and burden scenarios |
| `grid401.csv` | Sec. 3.3 | Switch proportion on the 49-point and 401-point posterior grids |
| `table10.csv` | Table 10 | Switch-proportion ranges under per-candidate cost multipliers |
| `table11.csv` | Table 11 | Switch proportion under loss ratios 1, 2, 5 and 10 |
| `table12.csv` | Table 12 | Switch proportion under Dirichlet concentration alpha |
| `table13.csv` | Table 13 | Alzheimer's switch proportion and strict feasibility across the PET accuracy grid |
| `table14.csv` | Table 14 | Pulmonary embolism switch proportion across the D-dimer and CTPA accuracy grid |
| `prostate_shrinkage.csv` | Sec. 3.3 | Prostate results with the blood and urine test separations scaled by 0.75 and 0.5 |
| `csf_fixed_threshold.csv` | Sec. 3.3 | Alzheimer's switch proportion by loss ratio and feasibility at p = 0.5 with CSF represented by its equal-loss operating point |
| `cost_anchor.csv` | Sec. 3.3 | Switch proportion with the cost anchor at the highest cost among candidates not dominated at p = 0.5 |
| `sourced_costs.csv` | Sec. 3.3 | Fibrosis and ACS with the cited payments for transient elastography and CCTA |
| `posterior_range.csv` | Sec. 3.3 | Switch proportion over posteriors 0.3-0.7 and where the best candidate's normalized value is at least 0.1, 0.2 or 0.3 |
| `no_test.csv` | Sec. 3.3 | Share of weight vectors for which a no-test option ranks first at p = 0.5 |
| `unequal_variance.csv` | Sec. 3.3 | Switch proportion and strict feasibility with unequal-variance binormal curves at fixed AUC |
| `ctpa_accuracy.csv` | Sec. 3.3 | Pulmonary embolism with lowered CTPA accuracy |
| `prostate_separate_shrinkage.csv` | Sec. 3.3 | Shrinkage of the PSA-based assays or the urine assay alone |
| `diagnostic_gain.csv` | Table 6, Sec. 3.2 | Misclassifications avoided per 100 patients by the adaptive policy among switching weight vectors: median, IQR, range, share negative, and medians for five further weight samples |
| `weight_thresholds.csv` | Sec. 3.1 | Range of w_V over which each candidate can rank first at p = 0.5 |
| `tableA4.csv` | Table A4 | Weight composition where G > 0.01 |

Tables 7 and 8 are scenario codings, not computed outputs. They appear as
`ACCESS_SCENARIOS` and `BURDEN_SCENARIOS` in `run_analysis.py`.

## Settings

- Preference weights: 200,000 Dirichlet draws, seed 20260914. The alpha = 1
  draw is reused by every analysis except the alpha sensitivity, which draws
  each alpha from a generator initialized with the same seed.
- Posterior grid: 49 equally spaced points from 0.02 to 0.98.
- Loss ratios: CFP = 1 and CFN = r.
- Diagnostic-value anchor: the maximum attainable loss reduction, that of a
  perfect test, CFN x CFP / (CFN + CFP), which is 0.5 under equal losses.
- Cost anchor: the highest candidate cost in each problem.
- Table 10: a generator with seed 20260915 supplies, for each problem in turn,
  200 draws of independent per-candidate multipliers from U(0.7, 1.3) and
  then 200 draws from a log-uniform distribution on (0.5, 2). The cost anchor
  is re-set to the highest perturbed cost in each draw.
- Table 13 uses the exact 95% confidence limits of PET sensitivity and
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

Figure 1 is a schematic and has no generating code.
