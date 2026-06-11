import pandas as pd
from collections import deque

# ---- 1. Load and prepare matches (oldest to newest) ----
results = pd.read_csv("data/raw/results.csv")
results["date"] = pd.to_datetime(results["date"])
results = results.sort_values("date").reset_index(drop=True)
played = results[results["home_score"].notna()].copy()

# ---- 2. Elo setup ----
def win_probability(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

ratings = {}
START = 1500
K = 30

# ---- Recent form + goal-difference memory (last 5 matches) ----
N = 5
recent_pts = {}
recent_gd  = {}

def avg(dq, default):
    return default if not dq else sum(dq) / len(dq)

home_elos, away_elos = [], []
home_forms, away_forms = [], []
home_gds, away_gds = [], []

# ---- Freeze team strength at key dates ----
CUTOFFS = {
    "2018": pd.Timestamp("2018-06-14"),   # day the 2018 World Cup began
    "2022": pd.Timestamp("2022-11-20"),   # day the 2022 World Cup began
}
snapshots = {}

def take_snapshot():
    return pd.DataFrame({
        "team": list(ratings.keys()),
        "elo":  [ratings[t] for t in ratings],
        "form": [avg(recent_pts.get(t), 1.0) for t in ratings],
        "gd":   [avg(recent_gd.get(t), 0.0) for t in ratings],
    })

# ---- 3. Walk through every match in time order ----
for row in played.itertuples():
    # if we've just reached a cutoff, freeze everyone's current strength
    for label, cutoff in CUTOFFS.items():
        if label not in snapshots and row.date >= cutoff:
            snapshots[label] = take_snapshot()

    home, away = row.home_team, row.away_team
    rh = ratings.get(home, START)
    ra = ratings.get(away, START)

    home_elos.append(rh);  away_elos.append(ra)
    home_forms.append(avg(recent_pts.get(home), 1.0))
    away_forms.append(avg(recent_pts.get(away), 1.0))
    home_gds.append(avg(recent_gd.get(home), 0.0))
    away_gds.append(avg(recent_gd.get(away), 0.0))

    margin = row.home_score - row.away_score
    if margin > 0:
        actual, home_pts, away_pts = 1.0, 3, 0
    elif margin < 0:
        actual, home_pts, away_pts = 0.0, 0, 3
    else:
        actual, home_pts, away_pts = 0.5, 1, 1

    expected = win_probability(rh, ra)
    change = K * (actual - expected)
    ratings[home] = rh + change
    ratings[away] = ra - change

    recent_pts.setdefault(home, deque(maxlen=N)).append(home_pts)
    recent_pts.setdefault(away, deque(maxlen=N)).append(away_pts)
    recent_gd.setdefault(home, deque(maxlen=N)).append(margin)
    recent_gd.setdefault(away, deque(maxlen=N)).append(-margin)

# current strength (after every match) = for predicting 2026
snapshots["now"] = take_snapshot()

# ---- 4. Build the training feature table ----
played["home_elo"]  = home_elos
played["away_elo"]  = away_elos
played["home_form"] = home_forms
played["away_form"] = away_forms
played["home_gd"]   = home_gds
played["away_gd"]   = away_gds

def match_result(hs, as_):
    if hs > as_:  return "H"
    elif hs < as_: return "A"
    else:          return "D"

played["result"]      = [match_result(h, a) for h, a in zip(played["home_score"], played["away_score"])]
played["elo_diff"]    = played["home_elo"]  - played["away_elo"]
played["form_diff"]   = played["home_form"] - played["away_form"]
played["gd_diff"]     = played["home_gd"]   - played["away_gd"]
played["neutral"]     = played["neutral"].astype(int)
played["is_friendly"] = (played["tournament"] == "Friendly").astype(int)

features = played[["date", "home_team", "away_team", "tournament",
                   "home_elo", "away_elo", "elo_diff",
                   "home_form", "away_form", "form_diff",
                   "home_gd", "away_gd", "gd_diff",
                   "neutral", "is_friendly", "result"]]
features.to_csv("data/clean/match_features.csv", index=False)

# ---- 5. Save the strength snapshots ----
for label, snap in snapshots.items():
    snap = snap.sort_values("elo", ascending=False).reset_index(drop=True)
    snap.to_csv(f"data/clean/team_strength_{label}.csv", index=False)
    print(f"Saved team_strength_{label}.csv  ({len(snap)} teams)")

print()
print("Strongest teams going into 2026:")
print(snapshots["now"].head(8).to_string(index=False))