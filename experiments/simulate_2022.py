import pandas as pd
from sklearn.linear_model import LogisticRegression

# ---- 1. Train on matches BEFORE the 2022 World Cup (no peeking) ----
df = pd.read_csv("data/clean/match_features.csv")
df["date"] = pd.to_datetime(df["date"])
feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
train = df[df["date"] < "2022-11-20"]
model = LogisticRegression(max_iter=1000)
model.fit(train[feature_cols], train["result"])

# ---- 2. Team strength as of Nov 2022 ----
strength = pd.read_csv("data/clean/team_strength_2022.csv").set_index("team")

def probs(t1, t2):
    r1, r2 = strength.loc[t1], strength.loc[t2]
    row = pd.DataFrame([{
        "elo_diff":  r1["elo"]  - r2["elo"],
        "form_diff": r1["form"] - r2["form"],
        "gd_diff":   r1["gd"]   - r2["gd"],
        "neutral": 1, "is_friendly": 0,
    }])
    p = model.predict_proba(row)[0]
    c = list(model.classes_)                         # ['A','D','H']
    return p[c.index("H")], p[c.index("D")], p[c.index("A")]   # t1win, draw, t2win

# ---- 3. The 8 groups ----
groups = {
    "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
    "B": ["England", "Iran", "United States", "Wales"],
    "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "Costa Rica", "Germany", "Japan"],
    "F": ["Belgium", "Canada", "Morocco", "Croatia"],
    "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
    "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
}

# ---- 4. Play a group: each pair plays once, most-likely result ----
def play_group(name, teams):
    print(f"\n--- Group {name} ---")
    points = {t: 0 for t in teams}
    for i in range(len(teams)):
        for j in range(i+1, len(teams)):
            t1, t2 = teams[i], teams[j]
            pH, pD, pA = probs(t1, t2)
            best = max(pH, pD, pA)
            if best == pH:
                points[t1] += 3; res = f"{t1} wins"
            elif best == pA:
                points[t2] += 3; res = f"{t2} wins"
            else:
                points[t1] += 1; points[t2] += 1; res = "draw"
            print(f"  {t1:14s} vs {t2:14s} -> {res}")
    ranked = sorted(teams, key=lambda t: (points[t], strength.loc[t, "elo"]), reverse=True)
    print(f"  -> advance: 1.{ranked[0]}   2.{ranked[1]}")
    return ranked

standings = {g: play_group(g, teams) for g, teams in groups.items()}

# ---- 5. Build the Round of 16 from the group standings ----
def slot(g, pos): return standings[g][pos-1]
r16 = [
    (slot("A",1), slot("B",2)), (slot("C",1), slot("D",2)),
    (slot("E",1), slot("F",2)), (slot("G",1), slot("H",2)),
    (slot("D",1), slot("C",2)), (slot("B",1), slot("A",2)),
    (slot("F",1), slot("E",2)), (slot("H",1), slot("G",2)),
]

# ---- 6. Knockout rounds ----
def knockout_winner(t1, t2):
    pH, pD, pA = probs(t1, t2)
    return t1 if (pH + 0.5 * pD) >= 0.5 else t2     # split draw like penalties

def play_round(name, matches):
    print(f"\n=== {name} ===")
    winners = []
    for t1, t2 in matches:
        w = knockout_winner(t1, t2)
        print(f"  {t1:14s} vs {t2:14s} -> {w} advances")
        winners.append(w)
    return winners

r16w = play_round("Round of 16", r16)
qf   = play_round("Quarter-finals", [(r16w[i], r16w[i+1]) for i in range(0, 8, 2)])
sf   = play_round("Semi-finals",    [(qf[i],  qf[i+1])    for i in range(0, 4, 2)])
champ = play_round("Final",          [(sf[0], sf[1])])[0]

print("\n" + "=" * 42)
print(f"   MODEL'S PREDICTED 2022 CHAMPION: {champ}")
print("=" * 42)