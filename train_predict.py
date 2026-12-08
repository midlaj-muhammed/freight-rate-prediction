"""Freight rate model: time-based validation, then final fit and predictions."""
import numpy as np
import pandas as pd
import lightgbm as lgb

tr = pd.read_csv("train-test.csv", parse_dates=["date"])
va = pd.read_csv("validation.csv", parse_dates=["date"])
dec = pd.read_csv("december-chart-inputs.csv", parse_dates=["date"])

# December chart rows need market_index/quote_signal: use daily means from validation.csv
daily = va.groupby("date")[["market_index", "quote_signal"]].mean()
dec = dec.join(daily, on="date")
dec["pickup_lat"] = dec["pickup_lon"] = dec["delivery_lat"] = dec["delivery_lon"] = np.nan
coords = pd.concat([tr, va]).drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
coords_d = pd.concat([tr, va]).drop_duplicates("delivery").set_index("delivery")[["delivery_lat", "delivery_lon"]]
dec[["pickup_lat", "pickup_lon"]] = coords.loc[dec["pickup"]].values
dec[["delivery_lat", "delivery_lon"]] = coords_d.loc[dec["delivery"]].values

# Medians from labeled data for imputation (weight, market_index)
W_MED = tr["weight"].median()
MI_BY_DATE = pd.concat([tr, va]).groupby("date")["market_index"].median()


def feats(d):
    d = d.copy()
    d["weight_missing"] = d["weight"].isna().astype(int)
    d["weight"] = d["weight"].fillna(W_MED)
    d["market_index"] = d["market_index"].fillna(d["date"].map(MI_BY_DATE))
    d["doy"] = d["date"].dt.dayofyear
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["equip"] = d["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})
    d["log_dist"] = np.log(d["distance"])
    d["lane_dx"] = d["delivery_lon"] - d["pickup_lon"]
    d["lane_dy"] = d["delivery_lat"] - d["pickup_lat"]
    d["pickup_c"] = d["pickup"].astype("category")
    cols = ["distance", "log_dist", "weight", "weight_missing", "market_index", "quote_signal",
            "equip", "dow", "month", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "lane_dx", "lane_dy"]
    return d[cols]


# Target: log rate per mile, so distance scaling is handled by construction
def target(d):
    return np.log(d["posted_rate"] / d["distance"])


P = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=40,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def fit(d, n):
    return lgb.train(P, lgb.Dataset(feats(d), target(d)), n)


def predict(m, d):
    return np.exp(m.predict(feats(d))) * d["distance"].values


def metrics(y, p):
    return dict(MAE=np.mean(np.abs(y - p)), RMSE=np.sqrt(np.mean((y - p) ** 2)),
                MAPE=np.mean(np.abs(y - p) / y) * 100)


if __name__ == "__main__":
    # Forward-chaining time splits (validation set is the future: Nov-Dec)
    cuts = [("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]
    best_n = []
    for s, e in cuts:
        a = tr[tr.date < s]
        b = tr[(tr.date >= s) & (tr.date <= e)]
        dv = lgb.Dataset(feats(b), target(b))
        m = lgb.train(P, lgb.Dataset(feats(a), target(a)), 1500, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        best_n.append(m.best_iteration)
        print(s, "->", e, "iters", m.best_iteration, metrics(b.posted_rate.values, predict(m, b)))
        base = (a.posted_rate / a.distance).median() * b.distance
        print("  baseline median $/mi", metrics(b.posted_rate.values, base.values))
    n = int(np.mean(best_n) * 1.1)
    m = fit(tr, n)
    va["predicted_rate"] = predict(m, va).round(2)
    va[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)
    dec["predicted_rate"] = predict(m, dec).round(2)
    dec[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]].assign(
        date=dec["date"].dt.strftime("%Y-%m-%d")).to_csv("december_predictions.csv", index=False)
    print("final iters", n, va.predicted_rate.describe())
