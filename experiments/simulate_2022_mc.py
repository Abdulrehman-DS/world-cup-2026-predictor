import pandas as pd
import random
from collections import Counter
from sklearn.linear_model import LogisticRegression

# ---- 1. Train on 2006 -> just before the 2022 World Cup ----
df = pd.read_csv("data/clean/match_features.csv")
df["date"] = pd.to_datetime(df["date"])
feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
train = df[(df["date"] >= "2006-01-01") & (df["date"] < "2022-11-20")]
model = LogisticRegression(max_iter=1000)
model.fit(train[feature_cols], train["result"])

# ---- 2. Team strength as of Nov 2022 (as plain dictionaries = fast) ----
strength = pd.read_csv("data/clean/team_strength_2022.csv").set_index("team")
elo  = strength["elo"].to_dict()
form = strength["form"].to_dict()
gd   = strength["gd"].to_dict()

# ---- 3. The 8 groups ----
groups = {
    "A": ["Qatar","Ecuador","Senegal","Netherlands"],
    "B": ["England","Iran","United States","Wales"],
    "C": ["Argentina","Saudi Arabia","Mexico","Poland"],
    "D": ["France","Australia","Denmark","Tunisia"],
    "E": ["Spain","Costa Rica","Germany","Japan"],
    "F": ["Belgium","Canada","Morocco","Croatia"],
    "G": ["Brazil","Serbia","Switzerland","Cameroon"],
    "H": ["Portugal","Ghana","Uruguay","South Korea"],
}
teams = [t for ts in groups.values() for t in ts]

# ---- 4. Pre-compute win/draw/loss odds for EVERY matchup, just once ----
pairs = [(a, b) for a in teams for b in teams if a != b]
X = pd.DataFrame([{
    "elo_diff": elo[a]-elo[b], "form_diff": form[a]-form[b],
    "gd_diff": gd[a]-gd[b], "neutral": 1, "is_friendly": 0,
} for a, b in pairs])
proba = model.predict_proba(X)
c = list(model.classes_)
iH, iD, iA = c.index("H"), c.index("D"), c.index("A")
PROB = {pair: (proba[k][iH], proba[k][iD], proba[k][iA]) for k, pair in enumerate(pairs)}

# ---- 5. Roll the weighted dice ----
def sample_group_match(t1, t2):
    pH, pD, pA = PROB[(t1, t2)]
    r = random.random()
    if r < pH: return t1
    if r < pH + pD: return "draw"
    return t2

def sample_knockout(t1, t2):
    pH, pD, pA = PROB[(t1, t2)]
    return t1 if random.random() < pH + 0.5 * pD else t2

# ---- 6. Simulate ONE whole tournament, return the champion ----
def sim_once():
    standings = {}
    for g, ts in groups.items():
        pts = {t: 0 for t in ts}
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                w = sample_group_match(ts[i], ts[j])
                if w == "draw":
                    pts[ts[i]] += 1; pts[ts[j]] += 1
                else:
                    pts[w] += 3
        standings[g] = sorted(ts, key=lambda t: (pts[t], elo[t], random.random()), reverse=True)

    def slot(g, p): return standings[g][p - 1]
    r16 = [
        (slot("A",1),slot("B",2)), (slot("C",1),slot("D",2)),
        (slot("E",1),slot("F",2)), (slot("G",1),slot("H",2)),
        (slot("D",1),slot("C",2)), (slot("B",1),slot("A",2)),
        (slot("F",1),slot("E",2)), (slot("H",1),slot("G",2)),
    ]
    w = [sample_knockout(a, b) for a, b in r16]            # Round of 16
    w = [sample_knockout(w[i], w[i+1]) for i in range(0, 8, 2)]   # Quarter-finals
    w = [sample_knockout(w[i], w[i+1]) for i in range(0, 4, 2)]   # Semi-finals
    return sample_knockout(w[0], w[1])                    # Final

# ---- 7. Run thousands of tournaments and count champions ----
N = 10000
titles = Counter(sim_once() for _ in range(N))

print(f"\nChampionship probabilities ({N:,} simulations):")
for team, count in titles.most_common(15):
    bar = "#" * round(count / N * 50)
    print(f"  {team:14s} {count/N*100:5.1f}%  {bar}")