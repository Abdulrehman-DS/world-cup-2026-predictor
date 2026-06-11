import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

app = pd.read_csv("data/raw/appearances.csv", parse_dates=["date"])
players = pd.read_csv("data/raw/players.csv")[["player_id", "country_of_citizenship"]]
app = app.merge(players, on="player_id", how="left")
feat = pd.read_csv("data/clean/match_features.csv"); feat["date"] = pd.to_datetime(feat["date"])

alias = {"South Korea": "Korea, South"}          # results name -> citizenship name
def cit(team): return alias.get(team, team)

# squad attacking strength = goal-contributions of the 26 most-played players of a
# nation in the 12 months BEFORE the tournament (time-appropriate, no peeking)
def squad_strength(start):
    s = app[(app["date"] >= start - pd.Timedelta(days=365)) & (app["date"] < start)].copy()
    s["ga"] = s["goals"] + s["assists"]
    g = (s.groupby(["country_of_citizenship", "player_id"])
           .agg(ga=("ga", "sum"), minutes=("minutes_played", "sum")).reset_index())
    g = g.sort_values("minutes", ascending=False).groupby("country_of_citizenship").head(26)
    return g.groupby("country_of_citizenship")["ga"].sum().to_dict()

# tournaments to test, each using ITS OWN pre-season player stats
TOURN = {"FIFA World Cup": [2022], "UEFA Euro": [2024], "Copa América": [2024],
         "African Cup of Nations": [2024], "AFC Asian Cup": [2024]}
rows = []
for tn, years in TOURN.items():
    for y in years:
        e = feat[(feat["tournament"] == tn) & (feat["date"].dt.year == y)]
        if len(e) < 8: continue
        sq = squad_strength(e["date"].min())
        e = e.copy()
        e["home_sq"] = e["home_team"].map(lambda t: sq.get(cit(t), np.nan))
        e["away_sq"] = e["away_team"].map(lambda t: sq.get(cit(t), np.nan))
        rows.append(e)
data = pd.concat(rows, ignore_index=True)
data["sq_diff"] = np.log1p(data["home_sq"]) - np.log1p(data["away_sq"])
data = data.dropna(subset=["sq_diff"])

base = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
def ll(d, cols):
    s = cross_val_score(LogisticRegression(max_iter=1000), d[cols], d["result"],
                        cv=5, scoring="neg_log_loss")
    return -s.mean()

print(f"All recent tournaments, time-appropriate squad stats ({len(data)} matches), 5-fold CV:")
print("  Elo only           :", round(ll(data, base), 4))
print("  Elo + squad attack :", round(ll(data, base + ['sq_diff']), 4))
wc = data[data["tournament"] == "FIFA World Cup"]
print(f"\n2022 World Cup only ({len(wc)} matches):")
print("  Elo only           :", round(ll(wc, base), 4))
print("  Elo + squad attack :", round(ll(wc, base + ['sq_diff']), 4))
