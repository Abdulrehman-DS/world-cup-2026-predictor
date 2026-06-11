import pandas as pd
import numpy as np
from sklearn.linear_model import PoissonRegressor

# ---- 1. Recent matches with scores ----
df = pd.read_csv("data/raw/results.csv")
df["date"] = pd.to_datetime(df["date"])
df = df[df["home_score"].notna()]
df = df[df["date"] >= "2010-01-01"].copy()
print("Matches used:", len(df))

# ---- 2. Reshape: one row per team per match ----
home = pd.DataFrame({"team": df["home_team"], "opponent": df["away_team"],
                     "goals": df["home_score"], "is_home": (~df["neutral"]).astype(int)})
away = pd.DataFrame({"team": df["away_team"], "opponent": df["home_team"],
                     "goals": df["away_score"], "is_home": 0})
long = pd.concat([home, away], ignore_index=True)

# ---- 3. Fit: goals ~ attack(team) + defense(opponent) + home advantage ----
X = pd.get_dummies(long[["team", "opponent"]]).astype(float)
X["is_home"] = long["is_home"].values
y = long["goals"].astype(float)
model = PoissonRegressor(alpha=0.01, max_iter=1000)
model.fit(X, y)

# ---- 4. Pull out each team's attack & defense rating ----
coef = dict(zip(X.columns, model.coef_))
teams = sorted(long["team"].unique())
ratings = pd.DataFrame({
    "team":    teams,
    "attack":  [coef.get("team_" + t, 0.0) for t in teams],
    "defense": [coef.get("opponent_" + t, 0.0) for t in teams],
})
ratings.to_csv("data/clean/poisson_ratings.csv", index=False)

print("Home advantage:", round(coef["is_home"], 3), " Baseline:", round(model.intercept_, 3))
print("\nBest ATTACKS (score the most goals):")
print(ratings.sort_values("attack", ascending=False).head(8).to_string(index=False))
print("\nBest DEFENSES (concede the fewest -> most negative):")
print(ratings.sort_values("defense").head(8).to_string(index=False))

# ---- 5. Predict a match from attack & defense ----
from scipy.stats import poisson as pois

ATT  = dict(zip(ratings["team"], ratings["attack"]))
DEF  = dict(zip(ratings["team"], ratings["defense"]))
BASE = model.intercept_
HOME = coef["is_home"]

def predict(a, b, max_goals=8):
    # expected goals for each team (neutral venue)
    ega = np.exp(BASE + ATT[a] + DEF[b])
    egb = np.exp(BASE + ATT[b] + DEF[a])
    pa = [pois.pmf(i, ega) for i in range(max_goals + 1)]   # P(a scores i)
    pb = [pois.pmf(j, egb) for j in range(max_goals + 1)]   # P(b scores j)
    pwin = pdraw = plose = 0.0
    best_p, best_score = 0, (0, 0)
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = pa[i] * pb[j]                                # P(scoreline i-j)
            if p > best_p: best_p, best_score = p, (i, j)
            if   i > j: pwin  += p
            elif i == j: pdraw += p
            else: plose += p
    return ega, egb, pwin, pdraw, plose, best_score

print("\n--- Example match predictions (neutral) ---")
for a, b in [("Spain", "Brazil"), ("Argentina", "France"), ("Brazil", "Morocco")]:
    ega, egb, pw, pdr, pl, score = predict(a, b)
    print(f"\n{a} vs {b}")
    print(f"  expected goals : {a} {ega:.2f} - {egb:.2f} {b}")
    print(f"  likeliest score: {a} {score[0]}-{score[1]} {b}")
    print(f"  {a} win {pw*100:.0f}%  |  draw {pdr*100:.0f}%  |  {b} win {pl*100:.0f}%")