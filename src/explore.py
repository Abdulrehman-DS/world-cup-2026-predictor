import pandas as pd

results = pd.read_csv("data/raw/results.csv")

print("Shape (rows, columns):", results.shape)
print("Column names:", list(results.columns))
print("First 5 rows:")
print(results.head())
print("=" * 40)
print("Last 5 rows (most recent):")
print(results.tail())

print("=" * 40)
print("Column info & missing values:")
print(results.info())

print("=" * 40)
print("Matches with missing scores:")
missing_scores = results[results["home_score"].isna()]
print("How many:", len(missing_scores))
print(missing_scores[["date", "home_team", "away_team", "tournament"]].head(10))

print("=" * 40)

# Pile 1: matches that have been played (score is NOT missing)
played = results[results["home_score"].notna()]

# Pile 2: the future World Cup fixtures (score IS missing)
fixtures_2026 = results[results["home_score"].isna()]

print("Played matches (for training):", len(played))
print("Future 2026 fixtures (to predict):", len(fixtures_2026))
print("Check: do they add up to the total?", len(played) + len(fixtures_2026), "vs", len(results))

print("=" * 40)

# Convert the 'date' text into real dates
results["date"] = pd.to_datetime(results["date"])

# Now sort all matches from oldest to newest
results = results.sort_values("date").reset_index(drop=True)

print("Date column type is now:", results["date"].dtype)
print("Earliest match:", results["date"].min())
print("Latest match:", results["date"].max())

print("=" * 40)

# Rebuild the 'played' pile now that dates are fixed and sorted
played = results[results["home_score"].notna()].copy()

# Turn each match's score into an outcome label (H / D / A)
def match_result(row):
    if row["home_score"] > row["away_score"]:
        return "H"      # home team won
    elif row["home_score"] < row["away_score"]:
        return "A"      # away team won
    else:
        return "D"      # draw

played["result"] = played.apply(match_result, axis=1)

print("How often does each outcome happen?")
print(played["result"].value_counts())
print()
print("As percentages:")
print(played["result"].value_counts(normalize=True).round(3))

# elo.py — building team strength ratings

def win_probability(rating_a, rating_b):
    """Chance that team A beats team B, from their Elo ratings."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

# Test 1: two equal teams
print("Equal (1500 vs 1500):", win_probability(1500, 1500))

# Test 2: a stronger team vs a weaker one
print("Strong vs weak (1800 vs 1500):", win_probability(1800, 1500))

# Test 3: the weak team's chance against the strong one
print("Weak vs strong (1500 vs 1800):", win_probability(1500, 1800))