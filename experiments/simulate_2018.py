import pandas as pd
from sklearn.linear_model import LogisticRegression

# ---- 1. Train the model on matches BEFORE the 2018 World Cup ----
df = pd.read_csv("data/clean/match_features.csv")
df["date"] = pd.to_datetime(df["date"])
feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]

train = df[df["date"] < "2018-06-14"]
model = LogisticRegression(max_iter=1000)
model.fit(train[feature_cols], train["result"])

# ---- 2. Load each team's strength as of June 2018 ----
strength = pd.read_csv("data/clean/team_strength_2018.csv").set_index("team")

def get(team):
    r = strength.loc[team]
    return r["elo"], r["form"], r["gd"]

# ---- 3. Predict the winner of one knockout match ----
def predict_winner(t1, t2):
    e1, f1, g1 = get(t1)
    e2, f2, g2 = get(t2)
    row = pd.DataFrame([{
        "elo_diff": e1 - e2, "form_diff": f1 - f2, "gd_diff": g1 - g2,
        "neutral": 1, "is_friendly": 0,
    }])
    probs = model.predict_proba(row)[0]
    classes = list(model.classes_)                 # ['A', 'D', 'H']
    # chance t1 (the "home" slot) wins, splitting draws like a coin flip
    p_t1 = probs[classes.index("H")] + 0.5 * probs[classes.index("D")]
    winner = t1 if p_t1 >= 0.5 else t2
    return winner, p_t1

# ---- 4. The real 2018 Round-of-16 bracket ----
round_of_16 = [
    ("France", "Argentina"), ("Uruguay", "Portugal"),
    ("Brazil", "Mexico"),    ("Belgium", "Japan"),
    ("Spain", "Russia"),     ("Croatia", "Denmark"),
    ("Sweden", "Switzerland"),("Colombia", "England"),
]

# ---- 5. Play each round, printing who advances ----
def play_round(name, matches):
    print(f"\n=== {name} ===")
    winners = []
    for t1, t2 in matches:
        w, p_t1 = predict_winner(t1, t2)
        p_win = p_t1 if w == t1 else 1 - p_t1
        print(f"{t1:12s} vs {t2:12s}  ->  {w:12s} advances ({p_win*100:.0f}%)")
        winners.append(w)
    return winners

r16 = play_round("Round of 16", round_of_16)
qf  = play_round("Quarter-finals", [(r16[i], r16[i+1]) for i in range(0, 8, 2)])
sf  = play_round("Semi-finals",    [(qf[i],  qf[i+1])  for i in range(0, 4, 2)])
champion = play_round("Final",      [(sf[0],  sf[1])])[0]

print("\n" + "=" * 34)
print(f"   MODEL'S PREDICTED CHAMPION: {champion}")
print("=" * 34)