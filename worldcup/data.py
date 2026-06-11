"""Data loading and the 2026 group draw."""
import pandas as pd
from collections import defaultdict
from .config import DATA


def load_features():
    """The match feature table (one row per played match, with leak-free features)."""
    df = pd.read_csv(DATA / "clean" / "match_features.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_strength(label="now"):
    """A frozen team-strength snapshot: 'now', '2018', or '2022'."""
    return pd.read_csv(DATA / "clean" / f"team_strength_{label}.csv").set_index("team")


def load_2026_fixtures():
    """The 72 unplayed 2026 group-stage fixtures (scores are blank)."""
    fixtures = pd.read_csv(DATA / "raw" / "results.csv")
    return fixtures[fixtures["home_score"].isna()]


def derive_groups(fixtures):
    """Reconstruct the 12 groups: teams that face each other share a group."""
    adj = defaultdict(set)
    for _, r in fixtures.iterrows():
        adj[r["home_team"]].add(r["away_team"])
        adj[r["away_team"]].add(r["home_team"])
    groups, seen, gi = {}, set(), 0
    for team in sorted(adj):
        if team in seen:
            continue
        members = sorted(adj[team] | {team})
        seen.update(members)
        groups[chr(65 + gi)] = members
        gi += 1
    return groups
