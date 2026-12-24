# PARC AI - Predictive Maintenance

Predicts whether a machine is at risk of failure from its operating conditions.

**Live demo:** https://parc-ai-tvdlpp94ssjrjyunnvn2av.streamlit.app

## Dataset
UCI AI4I 2020 Predictive Maintenance (synthetic, 10,000 records, 3.39% failures)

## Model
Random Forest with an alert threshold chosen on validation data

## Test results
- Recall: 84% (57 of 68 failures caught)
- Precision: 50%
- ROC AUC: 0.97

## Tools
Python, Pandas, scikit-learn, Streamlit

## Limitations
This is a learning project, not a certified safety system.
