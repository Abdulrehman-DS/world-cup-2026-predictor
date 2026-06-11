"""Predict the 2026 World Cup with a Monte-Carlo simulation.

Run from the repo root:  python src/simulate_2026_mc.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from worldcup.data import load_features, load_strength, load_2026_fixtures, derive_groups
from worldcup.model import train_model, build_odds
from worldcup.simulate import monte_carlo, most_likely_bracket, wald_ci
from worldcup.config import N_SIMULATIONS, SEED

features = load_features()
model = train_model(features)
strength = load_strength("now")
elo = strength["elo"].to_dict()
groups = derive_groups(load_2026_fixtures())
teams = [t for ms in groups.values() for t in ms]
odds = build_odds(model, strength, teams)

print("The 12 groups:")
for g, ms in groups.items():
    print(f"  {g}: {ms}")

mc = monte_carlo(groups, odds, elo, n=N_SIMULATIONS, seed=SEED)
n = mc["n"]
print(f"\n2026 prediction ({n:,} simulations, seed={SEED} -> reproducible)")
print(f"{'Team':16s} {'Champion':>10s} {'95% CI':>9s}")
for team, count in mc["champion"].most_common(12):
    p = count / n
    print(f"{team:16s} {p * 100:8.1f}%   +/-{wald_ci(count, n) * 100:.1f}%")

print(f"\nMost-likely bracket champion: {most_likely_bracket(groups, odds, elo)['champion']}")
