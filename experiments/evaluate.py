import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

df = pd.read_csv("data/clean/match_features.csv")
df["date"] = pd.to_datetime(df["date"])
feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
LABELS = ["A", "D", "H"]

def wc_matches(year):
    return df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == year)]

def train_and_score(year, window_start):
    wc = wc_matches(year)
    start = wc["date"].min()                                  # tournament start
    train = df[(df["date"] >= window_start) & (df["date"] < start)]   # no peeking
    m = LogisticRegression(max_iter=1000).fit(train[feature_cols], train["result"])
    proba = m.predict_proba(wc[feature_cols])
    order = [list(m.classes_).index(l) for l in LABELS]       # align column order
    proba = proba[:, order]
    ll  = log_loss(wc["result"], proba, labels=LABELS)
    acc = accuracy_score(wc["result"], m.predict(wc[feature_cols]))
    return len(train), len(wc), ll, acc

# ---- 1. Settle the window question: full history vs 2006+ ----
print("=" * 62)
print("TRAINING-WINDOW COMPARISON   (log-loss: LOWER = better)")
print("=" * 62)
print(f"{'WorldCup':9s} {'Window':7s} {'TrainN':>7s} {'WCgames':>8s} {'LogLoss':>9s} {'Acc':>7s}")
for year in [2018, 2022]:
    for win, lbl in [("1872-01-01", "full"), ("2006-01-01", "2006+")]:
        n_tr, n_wc, ll, acc = train_and_score(year, win)
        print(f"{year:<9d} {lbl:7s} {n_tr:7d} {n_wc:8d} {ll:9.4f} {acc:7.3f}")
print(f"\nReference: a clueless 33/33/33 model scores log-loss = {np.log(3):.4f}")
print("Anything well below 1.0986 = the model has real predictive skill.")

# ---- 2. Calibration: does 'X% home win' actually happen X% of the time? ----
print("\n" + "=" * 62)
print("CALIBRATION   (pooled 2018 + 2022 WC matches, 2006+ model)")
print("=" * 62)
rows = []
for year in [2018, 2022]:
    wc = wc_matches(year); start = wc["date"].min()
    train = df[(df["date"] >= "2006-01-01") & (df["date"] < start)]
    m = LogisticRegression(max_iter=1000).fit(train[feature_cols], train["result"])
    proba = m.predict_proba(wc[feature_cols]); iH = list(m.classes_).index("H")
    for k, (_, r) in enumerate(wc.iterrows()):
        rows.append((proba[k][iH], 1 if r["result"] == "H" else 0))
cal = pd.DataFrame(rows, columns=["p", "won"])
cal["bin"] = (cal["p"] * 5).clip(0, 4).astype(int)
print(f"{'model says':>12s} {'actually':>10s} {'matches':>9s}")
for b in range(5):
    s = cal[cal["bin"] == b]
    if len(s):
        print(f"{s['p'].mean()*100:11.0f}% {s['won'].mean()*100:9.0f}% {len(s):9d}")