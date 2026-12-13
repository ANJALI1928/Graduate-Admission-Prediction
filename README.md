# Graduate admission prediction

Notebook-based machine learning experiment exploring graduate admission prediction.

Open `Graduate Admission Prediction.ipynb` in Jupyter. Inspect the data source, dependencies, preprocessing, model assumptions and train/test split before rerunning. No validated metrics are asserted in this README.

This educational experiment should not be used for real admissions decisions without appropriate fairness, validity and governance evaluation.

## Reproducible educational benchmark

Install `python -m pip install -r requirements-benchmark.txt`, then run `python benchmark.py`. The source is Mohan S Acharya's [Graduate Admissions dataset](https://www.kaggle.com/datasets/mohansacharya/graduate-admissions), original `Admission_Predict.csv` (400 rows); cite Acharya, Armaan and Antony, 2019. If public download is unavailable, obtain the original CSV from its author page and pass `--data`. No raw data is committed. This new regression benchmark predicts the supplied continuous score, not an observed admissions decision. A fixed holdout and train-only transformations avoid using test observations in fitting. Historical notebook metrics have not been reproduced.
