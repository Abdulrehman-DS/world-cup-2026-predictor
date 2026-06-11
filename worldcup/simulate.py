"""Tournament simulation: group stage, seeded knockout bracket, Monte Carlo.

Note: the bracket is seeded by strength (a standard single-elimination bracket),
not FIFA's exact 2026 third-place slotting. See README for that caveat.
"""
import math
import random
from collections import Counter
from .config import N_SIMULATIONS, SEED


def make_bracket(n=32):
    """Seed order for a single-elimination bracket so #1 and #2 meet only in the final."""
    seeds = [1, 2]
    while len(seeds) < n:
        m = len(seeds) * 2 + 1
        seeds = [x for v in seeds for x in (v, m - v)]
    return seeds


BRACKET32 = make_bracket(32)


def wald_ci(count, n, z=1.96):
    """95% confidence interval half-width for a proportion (e.g. a title chance)."""
    p = count / n
    return z * math.sqrt(p * (1 - p) / n)


def _ranker(points, elo, rng):
    if rng is None:
        return lambda t: (points[t], elo[t])
    return lambda t: (points[t], elo[t], rng.random())


def _sample_group(odds, t1, t2, rng):
    pH, pD, pA = odds(t1, t2)
    r = rng.random()
    return t1 if r < pH else ("draw" if r < pH + pD else t2)


def _sample_ko(odds, t1, t2, rng):
    pH, pD, pA = odds(t1, t2)
    return t1 if rng.random() < pH + 0.5 * pD else t2


def _best_group(odds, t1, t2, rng=None):
    pH, pD, pA = odds(t1, t2)
    m = max(pH, pD, pA)
    return t1 if m == pH else (t2 if m == pA else "draw")


def _best_ko_prob(odds, t1, t2):
    pH, pD, pA = odds(t1, t2)
    p1 = pH + 0.5 * pD
    return (t1, p1) if p1 >= 0.5 else (t2, 1 - p1)


def _group_stage(groups, odds, elo, pick_match, rng):
    """Play every group with pick_match(odds, t1, t2, rng) deciding each game."""
    points, winners, runners, thirds = {}, [], [], []
    for ms in groups.values():
        pts = {t: 0 for t in ms}
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                w = pick_match(odds, ms[i], ms[j], rng)
                if w == "draw":
                    pts[ms[i]] += 1
                    pts[ms[j]] += 1
                else:
                    pts[w] += 3
        points.update(pts)
        rank = sorted(ms, key=_ranker(pts, elo, rng), reverse=True)
        winners.append(rank[0])
        runners.append(rank[1])
        thirds.append(rank[2])
    return points, winners, runners, thirds


def _seed_32(points, winners, runners, thirds, elo, rng):
    """12 winners + 12 runners-up + 8 best thirds -> 32 seeds -> bracket order."""
    key = _ranker(points, elo, rng)
    best8 = sorted(thirds, key=key, reverse=True)[:8]
    seeds = (sorted(winners, key=key, reverse=True)
             + sorted(runners, key=key, reverse=True)
             + sorted(best8, key=key, reverse=True))
    return [seeds[s - 1] for s in BRACKET32], set(best8)


def simulate_once(groups, odds, elo, rng):
    """One random tournament -> champion, finalists, semifinalists, etc."""
    points, winners, runners, thirds = _group_stage(groups, odds, elo, _sample_group, rng)
    bracket, _ = _seed_32(points, winners, runners, thirds, elo, rng)
    qualifiers = set(bracket)
    final4 = finalists = None
    while len(bracket) > 1:
        if len(bracket) == 4:
            final4 = list(bracket)
        if len(bracket) == 2:
            finalists = list(bracket)
        bracket = [_sample_ko(odds, bracket[i], bracket[i + 1], rng)
                   for i in range(0, len(bracket), 2)]
    return {"champion": bracket[0], "finalists": finalists,
            "semifinalists": final4, "group_winners": winners, "qualifiers": qualifiers}


def monte_carlo(groups, odds, elo, n=N_SIMULATIONS, seed=SEED):
    """Run n tournaments with a fixed seed (reproducible). Returns counters per stage."""
    rng = random.Random(seed)
    out = {k: Counter() for k in ("champion", "final", "semifinal", "group_winner", "qualify")}
    for _ in range(n):
        r = simulate_once(groups, odds, elo, rng)
        out["champion"][r["champion"]] += 1
        for t in r["finalists"]:
            out["final"][t] += 1
        for t in r["semifinalists"]:
            out["semifinal"][t] += 1
        for t in r["group_winners"]:
            out["group_winner"][t] += 1
        for t in r["qualifiers"]:
            out["qualify"][t] += 1
    out["n"] = n
    return out


def most_likely_bracket(groups, odds, elo):
    """Deterministic 'favourite each match' run, for displaying one clean bracket."""
    points, winners, runners, thirds = _group_stage(groups, odds, elo, _best_group, None)
    bracket, best8 = _seed_32(points, winners, runners, thirds, elo, None)
    standings = {g: sorted(ms, key=lambda t: (points[t], elo[t]), reverse=True)
                 for g, ms in groups.items()}
    levels, cur = [], bracket
    while len(cur) > 1:
        matches, nxt = [], []
        for i in range(0, len(cur), 2):
            w, p = _best_ko_prob(odds, cur[i], cur[i + 1])
            matches.append((cur[i], cur[i + 1], w, round(p, 3)))
            nxt.append(w)
        levels.append(matches)
        cur = nxt
    return {"standings": standings, "points": points, "best_thirds": best8,
            "levels": levels, "champion": cur[0]}
