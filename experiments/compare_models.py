import pandas as pd, numpy as np
from sklearn.linear_model import PoissonRegressor, LogisticRegression
from sklearn.metrics import log_loss
from scipy.stats import poisson as pois

feat = pd.read_csv("data/clean/match_features.csv")
feat["date"] = pd.to_datetime(feat["date"])
res = pd.read_csv("data/raw/results.csv")
res["date"] = pd.to_datetime(res["date"])
res = res[res["home_score"].notna()]

feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
LABELS = ["A", "D", "H"]

def fit_poisson(matches):
    m = matches[matches["date"] >= "2010-01-01"]
    home = pd.DataFrame({"team": m["home_team"], "opponent": m["away_team"],
                         "goals": m["home_score"], "is_home": (~m["neutral"]).astype(int)})
    away = pd.DataFrame({"team": m["away_team"], "opponent": m["home_team"],
                         "goals": m["away_score"], "is_home": 0})
    long = pd.concat([home, away], ignore_index=True)
    X = pd.get_dummies(long[["team", "opponent"]]).astype(float)
    X["is_home"] = long["is_home"].values
    mdl = PoissonRegressor(alpha=0.01, max_iter=1000).fit(X, long["goals"].astype(float))
    coef = dict(zip(X.columns, mdl.coef_))
    teams = set(long["team"])
    att = {t: coef.get("team_" + t, 0.0) for t in teams}
    dfn = {t: coef.get("opponent_" + t, 0.0) for t in teams}
    return att, dfn, mdl.intercept_, coef["is_home"]

def poisson_wdl(att, dfn, base, home, a, b, neutral, mg=8):
    ha = 0 if neutral else home
    ega = np.exp(base + att.get(a, 0) + dfn.get(b, 0) + ha)
    egb = np.exp(base + att.get(b, 0) + dfn.get(a, 0))
    pa = [pois.pmf(i, ega) for i in range(mg + 1)]
    pb = [pois.pmf(j, egb) for j in range(mg + 1)]
    pH = pD = pA = 0.0
    for i in range(mg + 1):
        for j in range(mg + 1):
            p = pa[i] * pb[j]
            if i > j: pH += p
            elif i == j: pD += p
            else: pA += p
    s = pH + pD + pA
    return pA / s, pD / s, pH / s

print(f"{'WC':6s} {'Model':10s} {'LogLoss':>9s}  (lower = better)")
for year in [2018, 2022]:
    wc = feat[(feat["tournament"] == "FIFA World Cup") & (feat["date"].dt.year == year)]
    start = wc["date"].min()
    tr = feat[(feat["date"] >= "2006-01-01") & (feat["date"] < start)]
    lr = LogisticRegression(max_iter=1000).fit(tr[feature_cols], tr["result"])
    order = [list(lr.classes_).index(l) for l in LABELS]
    lr_proba = lr.predict_proba(wc[feature_cols])[:, order]
    ll_lr = log_loss(wc["result"], lr_proba, labels=LABELS)
    att, dfn, base, home = fit_poisson(res[res["date"] < start])
    po = np.array([poisson_wdl(att, dfn, base, home, r["home_team"], r["away_team"], bool(r["neutral"]))
                   for _, r in wc.iterrows()])
    ll_po = log_loss(wc["result"], po, labels=LABELS)
    blend = 0.5 * lr_proba + 0.5 * po                       # average the two models
    ll_bl = log_loss(wc["result"], blend, labels=LABELS)
    print(f"{year:<6d} {'LogReg':10s} {ll_lr:9.4f}")
    print(f"{year:<6d} {'Poisson':10s} {ll_po:9.4f}")
    print(f"{year:<6d} {'Blend':10s} {ll_bl:9.4f}")
