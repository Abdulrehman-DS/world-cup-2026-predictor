"""Unit tests for the simulation logic. These use mock data (no CSVs, no model fit),
so they run fast and need almost no memory. Run with:  pytest
"""
from worldcup.simulate import (make_bracket, simulate_once, monte_carlo,
                               most_likely_bracket, wald_ci)


def make_mock():
    """12 groups of 4 (48 teams). Higher Elo = more likely to win."""
    teams = [f"T{i:02d}" for i in range(48)]
    groups = {chr(65 + g): teams[g * 4:(g + 1) * 4] for g in range(12)}
    elo = {t: 2000 - int(t[1:]) for t in teams}        # T00 strongest, T47 weakest

    def odds(t1, t2):
        s1, s2 = elo[t1], elo[t2]
        pH = s1 / (s1 + s2) * 0.8
        pA = s2 / (s1 + s2) * 0.8
        return (pH, 1 - pH - pA, pA)

    return groups, odds, elo


def test_bracket_has_32_unique_seeds():
    b = make_bracket(32)
    assert sorted(b) == list(range(1, 33))             # all 32, no duplicates


def test_seeds_1_and_2_are_in_opposite_halves():
    b = make_bracket(32)
    assert (1 in b[:16]) and (2 in b[16:])             # can only meet in the final


def test_mock_odds_sum_to_one():
    _, odds, _ = make_mock()
    assert abs(sum(odds("T00", "T10")) - 1.0) < 1e-9


def test_simulate_once_is_valid():
    groups, odds, elo = make_mock()
    import random
    r = simulate_once(groups, odds, elo, random.Random(0))
    all_teams = [t for ms in groups.values() for t in ms]
    assert r["champion"] in all_teams
    assert len(r["qualifiers"]) == 32                  # 12 winners + 12 runners + 8 thirds
    assert len(r["semifinalists"]) == 4
    assert len(r["finalists"]) == 2


def test_monte_carlo_is_reproducible():
    groups, odds, elo = make_mock()
    a = monte_carlo(groups, odds, elo, n=300, seed=1)
    b = monte_carlo(groups, odds, elo, n=300, seed=1)
    assert a["champion"] == b["champion"]              # same seed -> identical result


def test_monte_carlo_counts_are_consistent():
    groups, odds, elo = make_mock()
    res = monte_carlo(groups, odds, elo, n=500, seed=1)
    assert sum(res["champion"].values()) == 500        # exactly one champion per sim
    assert sum(res["group_winner"].values()) == 12 * 500   # one winner per group per sim


def test_stronger_teams_win_more():
    groups, odds, elo = make_mock()
    res = monte_carlo(groups, odds, elo, n=500, seed=1)
    assert res["champion"]["T00"] > res["champion"].get("T47", 0)   # T00 strongest


def test_most_likely_bracket_shape():
    groups, odds, elo = make_mock()
    ml = most_likely_bracket(groups, odds, elo)
    assert len(ml["levels"]) == 5                      # R32, R16, QF, SF, Final
    assert len(ml["levels"][0]) == 16                  # 16 Round-of-32 matches
    assert len(ml["best_thirds"]) == 8


def test_wald_ci_is_reasonable():
    ci = wald_ci(190, 1000)                            # ~19% over 1000 sims
    assert 0.02 < ci < 0.03
