\# D. CareTrust

**Reliable triage for diabetes risk prediction with calibration, subgroup guarantees and single-deployment certification**

Rajashree Rudra · Department of CSE, East Delta University

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1D3oRzM_pwWUkYiLh-KbD3fBoV4Gt83DT?usp=sharing)

---

## Overview

Diabetes screening models are usually judged by accuracy or AUC. In practice, the most harmful error is a **silent miss**: a person with diabetes who is released as low risk and never reviewed by a clinician.

D. CareTrust turns a calibrated risk model into a triage system that sends each person to one of three actions (**release**, **flag** or **refer**), and asks:

1. Is the model calibrated well enough to drive decisions?
2. Which referral rule misses the fewest diabetics for the same workload?
3. Does an average error guarantee hold for every age, income, sex and education group?
4. Can a single deployment be certified, and how much calibration data does a clinic need?

## Dataset

[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) (UCI id 891, BRFSS 2015):
253,680 survey respondents, 21 features, binary target `Diabetes_binary` (13.9% positive).

## Method

| Step | Details |
|---|---|
| Split | 64 / 16 / 20 stratified (train / validation / test), seed 42; scaler fitted on train only |
| Model | MLP 64→32 (ReLU, dropout 0.2, Adam, early stopping) |
| Baselines | Logistic regression (unweighted and class-balanced), LightGBM |
| Calibration | Platt scaling on the validation set; threshold τ = 0.25 (F1-optimal) |
| Measures | Silent miss rate (SMR) and referral rate (RR) |
| Triage rules | Risk-band, symmetric, random, Mondrian and group-conditional conformal, cost-based Chow rule |
| Certification | Beta-quantile conformal and Clopper–Pearson with fixed-sequence testing; δ = 0.10, split as δ/G across G groups |

## Key results

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| LR (balanced) | 0.8197 | 0.3926 | 0.1775 | 0.2454 |
| LR (unweighted) | 0.8192 | 0.3943 | 0.1000 | 0.0140 |
| LightGBM | 0.8275 | 0.4240 | 0.0973 | 0.0055 |
| **MLP, calibrated** | 0.8266 | 0.4209 | 0.0975 | **0.0042** |

- **Referral:** at 20% referral, the risk-band rule misses 15.2% of diabetics, against 24.6% (symmetric) and 32.3% (random). With no referral, 40.5% are missed.
- **Uncertainty:** neither 1 − |2p − 1| nor 5-seed ensemble spread adds anything beyond the calibrated probability.
- **Subgroup failure:** conformal triage at α = 0.10 gives an overall miss of 0.100, but **0.379 for age 18–44**.
- **Certification:** the share of deployments above α falls from about 0.47–0.49 to 0.090, at about 1.3 points of extra referral.
- **Equity:** on 9 age × income groups, certified rules keep every group within target in 94.7% of draws (worst-group miss 0.090).
- **Data needs:** about 5,000 calibration cases keep the extra referral from certification below 3 points.

<p align="center">
  <img src="paper/referral_vs_silent_miss.png" width="45%">
  <img src="paper/subgroup_miss_ci.png" width="45%">
</p>

## Repository structure

```
caretrust.py              # triage, certification and audit library
requirements.txt
paper/
  main.tex                # IEEE conference paper (IEEEtran)
  CareTrust_paper.pdf
  *.png                   # figures used in the paper
```

## Using the library

```python
from caretrust import Triage, audit

# certified risk-band rule: P(silent miss <= alpha) >= 1 - delta
rule = Triage("riskband", alpha=0.10, delta=0.10, tau=0.2).fit(p_cal, y_cal)
code = rule.predict(p_test)          # 0 = release, 1 = auto-positive, 2 = refer
report = audit(code, y_test, {"Age": age_labels, "Income": income_labels}, alpha=0.10)
```

Install dependencies with `pip install -r requirements.txt`.

## Limitations

Labels are self-reported in a telephone survey, all data come from one year (2015), and the guarantees assume the deployment population matches the calibration data.

## License

MIT
