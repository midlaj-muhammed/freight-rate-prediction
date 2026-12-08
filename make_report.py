"""Build report.pdf (approach, validation, December chart) with matplotlib."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

TEXT = """Freight Rate Prediction - Approach & Validation

Data
- train-test.csv: 48,000 labeled loads, 2025-01-01 to 2025-10-31.
- validation.csv: 12,000 unlabeled loads, 2025-11-01 to 2025-12-31 (strictly in the future).
- Missing values: weight (~300 rows) median-filled with a missing flag;
  market_index (~374 rows) filled with the same-day median.
- Rate is ~0.91 correlated with distance, so the target is log(rate / distance)
  and predictions are multiplied back by distance.

Train/test split and validation
- The final validation set is later in time than all training data, so a random
  split would leak the market regime and overstate accuracy. I used forward-chaining
  time splits instead:
    Fold 1: train Jan-Jun, test Jul-Aug
    Fold 2: train Jan-Aug, test Sep-Oct
- Early stopping on each test fold chose the number of boosting rounds;
  the final model is refit on all labeled data with the averaged count (+10%).

Model
- LightGBM regressor. Features: distance, log distance, weight (+missing flag),
  market_index, quote_signal, equipment, day of week, month, pickup/delivery
  coordinates, lane direction (dx, dy).

Results (time-based hold-out)
  Period     Model MAPE   Model MAE   Baseline MAPE (median $/mile x distance)
  Jul-Aug    6.1%         $141        11.2%
  Sep-Oct    4.6%         $106        11.6%
- RMSE (~$630) is dominated by a few extreme-rate outliers in the labels.

December chart
- The chart inputs have no market_index / quote_signal, so I used the daily mean of
  these features from validation.csv for each December date. Only the date varies,
  so the predicted curve is nearly flat (~$808-816).
- Limitation: no December labels exist, so seasonality in December is extrapolated
  from the model's month feature and the supplied market signals.
"""

with PdfPages("report.pdf") as pdf:
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.06, 0.96, TEXT, va="top", ha="left", family="monospace", fontsize=8.2)
    pdf.savefig(fig)
    plt.close(fig)
    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(mpimg.imread("scorer_results/candidate_december.png"))
    ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)
