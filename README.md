# Churn prediction on a music streaming service

Kaggle competition `churn-prediction-26-27`, team Groupython (Tiphaine Berthou, Noé Besson), Python for Data Science course.

**Result:** private balanced accuracy 0.658 (16th of 48) for the submitted file. Our checked variant (93 features, learned threshold) scored 0.670 in private, which would have been 3rd. Full report: [`report/report_en.pdf`](report/report_en.pdf).

## Problem
- Event logs, 1 Oct to 20 Nov 2018. Train: 19,140 users, 4,271 churners. Test: 2,903 users, all active on 20 Nov.
- Predict who cancels in the 10 days after 20 Nov.
- Metric: balanced accuracy. About 5% churners, so "nobody churns" scores 0.5.

## Approach
1. **Manual starts.** Tiphaine (V01 to V04) and Noé worked separately. A random forest reached AUC 0.81 locally but 0.57 on the public leaderboard.
2. **Leakage fix.** Features use only events before a cutoff T, and the label is a cancellation in [T, T+10 days). 16 snapshots, 244,364 rows.
3. **Validation.** Three dates (2, 6, 10 Nov), training only on snapshots whose label window has closed, five user-level folds.
4. **Agent pipeline, rebuilt by hand (V05).** 95 features, blend of 0.8 gradient boosting and 0.2 logistic regression. Reproduced exactly: AUC 0.773, BA 0.701 locally.
5. **Checks (V06).** Dropped two calendar features (`obs_days`, `tenure`) and replaced the fixed 40% rule with a learned threshold. Local BA 0.697.
6. **Feature exploration (V07).** 53 features: same local score, lower private score.

## Submissions
| File | Features | Rule | Private | Public |
|---|---|---|---|---|
| `blend_v06_top40` (produced by V05, submitted) | 95 | Top 40% | 0.658 | 0.711 |
| `blend_v06_93feat_bacc697` (checked variant) | 93 | Learned threshold | 0.670 | 0.699 |

## Notebooks
- `notebooks/Notebook-Tiphaine.ipynb`: V01, random forest.
- `notebooks/notebook-noe.ipynb`: Noé's starting notebook.
- `notebooks/Notebook_Tiphaine_V02.ipynb` to `V07.ipynb`: the steps described in the report, in order.
- `notebooks/old-versions/version-agent.py`: the agent's script, rebuilt in V05.

Run the notebooks in order. They download the data with `kagglehub`, so you need Kaggle credentials. Data is not in the repo.

## Limits
- About 145 churners in the test set: differences below 0.01 are hard to interpret.
- The test population has more paying users (62% against 50% in training). The learned threshold flags 48.7% of test users, against 37 to 39% in validation.
- Low-activity users churn at 1.8%, and the model catches only 17% of them (V07 analysis).
