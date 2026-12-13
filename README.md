# Graduate Admission Score Prediction

An exploration of the relationship between academic indicators and the admission-chance score in Mohan S Acharya's [Graduate Admissions dataset](https://www.kaggle.com/datasets/mohansacharya/graduate-admissions).

**Contents:** [Modelling approach](#modelling-approach) · [Held-out results](#held-out-results) · [Run](#run)

## Modelling approach

The executable benchmark uses the original 400-row dataset variant. GRE, TOEFL, university rating, SOP, LOR, CGPA and research experience are predictors. The supplied continuous admission-chance score is the target; it is not an observed admission decision.

A fixed 300/100 training/test split compares a mean-prediction baseline with ridge regression. Imputation and scaling are fitted only on the training partition.

## Held-out results

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Mean baseline | 0.1249 | 0.1538 | -0.0021 |
| Ridge regression | 0.0471 | 0.0659 | 0.8159 |

[Recorded benchmark run](https://github.com/ANJALI1928/Machine_Learning-Graduate-Admission-Prediction/actions/runs/49094656576).

## Run

```bash
python -m pip install -r requirements-benchmark.txt
python benchmark.py
python -m unittest discover -s tests -v
```

If the dataset download is unavailable, obtain the original CSV from the author and run `python benchmark.py --data Admission_Predict.csv`.

The [original notebook](Graduate%20Admission%20Prediction.ipynb) remains available as an exploratory analysis. Its historical metrics are separate from the benchmark above. Neither model is intended for real admissions decisions.
