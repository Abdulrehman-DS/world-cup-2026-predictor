"""The match-outcome model and the matchup-odds lookup."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .config import FEATURE_COLS, HOSTS, TRAIN_SINCE


def train_model(features, since=TRAIN_SINCE):
    """Fit Logistic Regression on matches from `since` onward."""
    train = features[features["date"] >= since]
    return LogisticRegression(max_iter=1000).fit(train[FEATURE_COLS], train["result"])


def build_odds(model, strength, teams, hosts=HOSTS):
    """Return an odds(t1, t2) -> (P(t1 win), P(draw), P(t2 win)) function.

    A host team (USA/Mexico/Canada) is given home advantage when it plays a
    non-host; all other matches are treated as neutral.
    """
    elo = strength["elo"].to_dict()
    form = strength["form"].to_dict()
    gd = strength["gd"].to_dict()

    def feat(a, b, neutral):
        return {"elo_diff": elo[a] - elo[b], "form_diff": form[a] - form[b],
                "gd_diff": gd[a] - gd[b], "neutral": neutral, "is_friendly": 0}

    pairs = [(a, b) for a in teams for b in teams if a != b]
    cls = list(model.classes_)
    iH, iD, iA = cls.index("H"), cls.index("D"), cls.index("A")
    pn = model.predict_proba(pd.DataFrame([feat(a, b, 1) for a, b in pairs]))
    ph = model.predict_proba(pd.DataFrame([feat(a, b, 0) for a, b in pairs]))
    neutral = {p: (pn[k][iH], pn[k][iD], pn[k][iA]) for k, p in enumerate(pairs)}
    home = {p: (ph[k][iH], ph[k][iD], ph[k][iA]) for k, p in enumerate(pairs)}

    def odds(t1, t2):
        if t1 in hosts and t2 not in hosts:
            return home[(t1, t2)]
        if t2 in hosts and t1 not in hosts:
            h, d, a = home[(t2, t1)]
            return a, d, h
        return neutral[(t1, t2)]

    return odds
