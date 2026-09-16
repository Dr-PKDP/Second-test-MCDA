# Reproducibility package

**Paper:** "When Does the Preferred Second Diagnostic Test Depend on Residual
Uncertainty? A Multi-Criteria Analysis Across Five Clinical Decisions"

This package regenerates every quantitative table in the manuscript's main
text (Tables 4, 5, and 8 through 13) from the candidate inputs and a fixed
random seed.

## Contents

- `run_analysis.py` — the analysis script. Depends only on numpy and scipy.
- `input_data.csv` — the extraction table: every candidate's accuracy
  representation, cost, radiation dose, burden coding, access coding, and
  manuscript reference number. Matches Table 2 and the current reference
  numbering (as of the version submitted for review).
- `requirements.txt` — minimum package versions.
- `output/` — created on run; contains one CSV per reproduced table and the
  saved `W_MAIN.npy` weight matrix.

## Usage

```
pip install -r requirements.txt
python run_analysis.py
```

Runtime is approximately 3-5 minutes, dominated by the linear-programming
feasibility checks and the repeated 200,000-draw Monte Carlo sweeps over the
49-point posterior grid needed for Tables 8 through 13.

## What this reproduces

| Output file | Manuscript table | Content |
|---|---|---|
| `table4.csv` | Table 4 | Pareto dominance and top-rank feasibility at p=0.5 |
| `table5.csv` | Table 5 | Rank-switch proportion and adaptive-policy gain (primary analysis) |
| `table8.csv` | Table 8 | Switch proportion under access/burden scenarios |
| `table9.csv` | Table 9 | Switch proportion under +/-30% cost perturbation |
| `table10.csv` | Table 10 | Switch proportion under loss ratios 1, 2, 5, 10 |
| `table11.csv` | Table 11 | Switch proportion under Dirichlet concentration alpha |
| `table12.csv` | Table 12 | Alzheimer's switch proportion / CSF feasibility across the PET Se-Sp grid |
| `table13.csv` | Table 13 | PE switch proportion across the D-dimer/CTPA evidence-uncertainty grid |

Table 5's switch proportions (3.20%, 0.17%, 3.61%, 2.56%, 22.20%) and Table
4's feasibility classifications reproduce the manuscript exactly, as does the
alpha=1 column of Table 11 (it reuses the same W_MAIN draw as Table 5, by
construction). Tables 8, 9, 10, 12, and 13 reproduce the manuscript's figures
exactly or to within rounding. Table 11's alpha != 1 columns reproduce the
manuscript to within roughly 0.1 percentage points — within the Monte Carlo
standard error the manuscript itself reports (about 0.09 percentage points
at a 22% switch proportion) — because each alpha value draws an independent
200,000-sample weight matrix, and the exact draw sequence used for the
manuscript's alpha-sensitivity run was not preserved separately from the
seed used for the primary analysis.

Tables 6 and 7 are scenario-coding *definitions* (the access and burden
values assigned under each named scenario), not computed outputs; they are
given as the `ACCESS_SCENARIOS` and `BURDEN_SCENARIOS` dictionaries at the
top of `run_analysis.py` and reproduced verbatim in the manuscript.

Table A4 (high-gain-region weight composition, in the appendix) can be
derived from `W_MAIN.npy` together with the per-disease gain vector computed
inside `gain_stats()`; it is not included as a separate driver in this
version of the script.

## Model summary

Four criteria (expected diagnostic-value loss reduction, cost, burden,
access) are combined additively. Continuous-score candidates are
represented by their reported AUC under an equal-variance binormal ROC
model with a posterior- and loss-ratio-optimized threshold. Fixed-threshold
candidates use the Bayes-optimal post-test action, computed separately for
each test result, from the candidate's reported sensitivity and specificity.
Preference weights are drawn from a Dirichlet distribution over the
four-criterion simplex (uniform, alpha=1, in the primary analysis),
representing ignorance rather than an elicited preference distribution.
Full derivations are in the manuscript's Methods and Appendix A1-A2.

## Scope

This script covers every computed table now in the manuscript's main
Results and Sensitivity Analysis sections, plus Table 4. It does not cover
Table A4 (see above) or the definitional Tables 6-7 (also see above).
Figure generation is not included.
