"""Build report.docx: written report on approach, validation/split strategy and the December chart."""
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def h(text, level=1):
    doc.add_heading(text, level)


def p(text):
    para = doc.add_paragraph(text)
    para.paragraph_format.space_after = Pt(8)
    return para


def bullets(items):
    for i in items:
        doc.add_paragraph(i, style="List Bullet")


def table(rows, header):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for c, name in zip(t.rows[0].cells, header):
        c.text = name
    for r in rows:
        cells = t.add_row().cells
        for c, val in zip(cells, r):
            c.text = str(val)
    doc.add_paragraph()


doc.add_heading("Freight Rate Prediction: Approach, Validation and December Forecast", 0)

h("1. Overview")
p("The task was to predict the posted rate (in dollars) for 12,000 freight loads in validation.csv, "
  "using 48,000 labeled loads in train-test.csv as development data. This report explains how I "
  "understood the data, how I split it for training and validation, what model I built, how well it "
  "performed on held-out data, and what the fixed December 2025 prediction chart shows.")

h("2. Understanding the Data")
p("The labeled data covers loads picked up between 1 January and 31 October 2025, roughly 4,700 to "
  "5,000 loads per month. The validation file covers 1 November to 31 December 2025, about 6,000 loads "
  "per month. Every load has a pickup and delivery city with coordinates, a distance in miles, an "
  "equipment type (Dry Van, Reefer or Flatbed), a weight, a date, and two market signals, "
  "market_index and quote_signal. Only the labeled file includes the target, posted_rate.")
p("Three observations shaped the modelling decisions:")
bullets([
    "Rate is dominated by distance. The correlation between distance and posted_rate is about 0.91, "
    "and the rate per mile is far more stable (median around $2.15 per mile) than the raw rate, which "
    "ranges from about $57 to over $25,000. Rate per mile also differs by equipment: the median is about "
    "$2.05 for Dry Van, $2.22 for Flatbed and $2.31 for Reefer.",
    "The market moves over time. Average market_index rises from about 0.93 in January to about 1.30 in "
    "May and falls back to about 0.89 in September, so the relationship between features and rate is not "
    "constant across the year.",
    "There are missing values. In the labeled data, 300 weights and 374 market_index values are missing "
    "(the validation file has 165 and 249). There are also a small number of extreme rates: 270 labeled "
    "loads exceed $6 per mile, and the 99.9th percentile of rate per mile is about $10, versus a typical "
    "value near $2.",
])

h("3. Train/Test Split and Validation Strategy")
p("The most important decision in this project was how to split the labeled data. The final validation "
  "set is not a random sample of the same period as the training data. It sits entirely after it in time "
  "(November and December, following training data that ends in October). The real task is therefore "
  "forecasting the future, not interpolating among known days.")
p("A random train/test split would not reflect that. Loads from the same day share the same market_index "
  "and similar quote_signal values, so a random split would put near-duplicates of every test load into "
  "the training set. The model could look accurate simply by memorising the market level of each date, and "
  "the score would be overly optimistic compared with what happens when it meets unseen future dates.")
p("To mimic the real situation, I used forward-chaining (expanding window) time splits, where the model "
  "is always trained on the past and tested on a later block of time:")
table(
    [
        ["Fold 1", "Jan 1 to Jun 30 (28,806 loads)", "Jul 1 to Aug 31 (9,671 loads)"],
        ["Fold 2", "Jan 1 to Aug 31 (38,477 loads)", "Sep 1 to Oct 31 (9,523 loads)"],
    ],
    ["Fold", "Training window", "Test window"],
)
p("Each test window is two months long, which matches the length of the real validation period "
  "(November and December). The folds also stack: the second fold is the closest imitation of the real "
  "task, since it uses nearly all the data to predict the two months that come right after.")
p("Early stopping was applied against each test fold to choose the number of boosting rounds (201 and "
  "143 rounds respectively). Because the test blocks were used to pick the number of rounds, the reported "
  "scores are very slightly optimistic, but only one hyperparameter was selected this way and the learning "
  "rate and tree settings were kept fixed. For the final model I averaged the two round counts and added "
  "10% to account for the larger training set, giving 189 rounds. The final model is retrained on all "
  "48,000 labeled loads before predicting the validation file. No validation.csv row was ever used for "
  "fitting, since it has no labels.")

h("4. Data Preparation and Features")
p("Because rate scales with distance, the model predicts the natural log of rate per mile, "
  "log(posted_rate / distance), and each prediction is converted back with exp() and multiplied by the "
  "load distance. This lets the model concentrate on the market and equipment effects instead of "
  "relearning that longer trips cost more, and it guarantees positive predictions.")
p("Cleaning and features:")
bullets([
    "Missing weight is filled with the training median and a weight_missing flag is added so the model "
    "can learn if missingness itself is informative.",
    "Missing market_index is filled with the median market_index of other loads on the same date, "
    "since the index is a market-wide daily signal.",
    "Distance and log distance, weight, market_index and quote_signal are used directly.",
    "Equipment is encoded as an integer category; day of week and month capture seasonality.",
    "Pickup and delivery coordinates are included, along with the east-west and north-south direction of "
    "the lane (delivery minus pickup), so the model can pick up regional pricing and backhaul patterns.",
    "No rows were removed. The extreme-rate loads look like genuine (if unusual) loads and removing them "
    "would bias predictions on any similar loads in the validation set.",
])

h("5. Model")
p("I used LightGBM gradient boosted trees (learning rate 0.03, 31 leaves, minimum 40 samples per leaf, "
  "80% row and column subsampling, L2 regularisation of 1.0). Gradient boosting handles the non-linear "
  "interactions between equipment, distance, geography and market level without manual feature "
  "crossing, and trains in seconds on this data size. As a "
  "reference point, I compared against a simple baseline: the median rate per mile from the training "
  "window multiplied by the load's distance.")

h("6. Validation Results")
table(
    [
        ["Jul to Aug", "6.1%", "$141", "11.2%", "$249"],
        ["Sep to Oct", "4.6%", "$106", "11.6%", "$257"],
    ],
    ["Test window", "Model MAPE", "Model MAE", "Baseline MAPE", "Baseline MAE"],
)
p("On both held-out windows the model cuts the error by roughly half compared with the distance-only "
  "baseline: the mean absolute percentage error falls from over 11% to between 4.6% and 6.1%, and the "
  "mean absolute error falls from roughly $250 to roughly $105 to $140. The fact that the second fold "
  "is better than the first is consistent with having more history to learn from.")
p("The root mean squared error is still about $630 on both folds. This is expected: RMSE is dominated "
  "by the handful of loads with unusually high rates per mile, which cannot be explained by the supplied "
  "features. Since the typical error is small and the errors concentrated in these outliers, I regard "
  "MAE and MAPE as the more representative summary of day-to-day performance.")
p("Limitations: the test windows are only two months each and both lie inside the observed year, so "
  "they cannot tell us how the model would handle a December market shift that never appeared in the "
  "training data. There is also no way to evaluate the final November and December predictions until "
  "the true rates are revealed.")

h("7. Final Predictions")
p("The final model was fitted on all labeled data and applied to every row in validation.csv. "
  "validation_predictions.csv has exactly two columns, load_id and predicted_rate, with all 12,000 "
  "load_ids from the template and positive predicted values (mean about $2,359, median about $2,034, "
  "similar to the training distribution). The file passes the validation checks in the provided score.py.")

h("8. Fixed December 2025 Prediction Chart")
p("The assessment also asks for predictions for a fixed load, repeated every day in December 2025: "
  "Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb, where only the date changes. "
  "The chart below was produced by running the provided score.py on my predictions.")
doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.4))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
cap = doc.add_paragraph("Figure 1. December 2025 predicted rate for the fixed Lexington to Fort Wayne "
                        "load (generated by score.py).")
cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
p("The December input file has no market_index or quote_signal columns, but the model needs them. "
  "I used the daily average of each signal across the validation.csv loads for that date, since those "
  "loads were observed in the same period. The pickup and delivery coordinates came from the other "
  "files.")
p("The predicted rate stays between about $808 and $816 throughout the month, which works out to "
  "roughly $2.25 per mile and sits close to the typical Dry Van rate for a short haul. The only "
  "variation comes from a repeating weekly pattern, with slightly higher rates on certain weekdays "
  "(for example 3 to 4 December and 24 to 25 December) and lower rates at weekends, plus small "
  "day-to-day movement in the market signals. Both effects are tiny (under 1%). "
  "The flat shape is an honest result of the inputs: a single fixed load with only a mildly moving "
  "market signal does not give the model much to react to, and I did not add artificial seasonality "
  "that the data does not support. The main risk is that a real December holiday effect, which the "
  "training data (January to October) never saw, would not be captured.")

h("9. Reproducibility")
p("All code, dependencies and run instructions are in the GitHub repository. Running "
  "train_predict.py repeats the time-based validation and regenerates the predictions, and score.py "
  "validates the output files and creates the chart.")

doc.save("report.docx")
