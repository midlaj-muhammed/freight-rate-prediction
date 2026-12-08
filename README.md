# Freight Rate Prediction

LightGBM model on log(rate/distance), validated with forward-chaining time splits.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_predict.py          # time-split validation, writes validation_predictions.csv + december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python make_report_docx.py       # builds report.docx
```

Input CSVs (`train-test.csv`, `validation.csv`, `december-chart-inputs.csv`) are expected in the repo root.
See `report.docx` for approach, validation results, and the December chart.
