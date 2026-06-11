import pandas as pd, numpy as np, math
from sklearn.linear_model import PoissonRegressor, LogisticRegression
from scipy.stats import poisson as pois

feat = pd.read_csv("data/clean/match_features.csv"); feat["date"] = pd.to_datetime(feat["date"])
res = pd.read_csv("data/raw/results.csv"); res["date"] = pd.to_datetime(res["date"])
res = res[res["home_score"].notna()]
fc = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
LAB = ["A", "D", "H"]

def fit_poisson(matches):
    m = matches[matches["date"] >= "2010-01-01"]
    h = pd.DataFrame({"team": m["home_team"], "opponent": m["away_team"],
                      "goals": m["home_score"], "is_home": (~m["neutral"]).astype(int)})
    a = pd.DataFrame({"team": m["away_team"], "opponent": m["home_team"],
                      "goals": m["away_score"], "is_home": 0})
    lo = pd.concat([h, a], ignore_index=True)
    X = pd.get_dummies(lo[["team", "opponent"]]).astype(float); X["is_home"] = lo["is_home"].values
    md = PoissonRegressor(alpha=0.01, max_iter=1000).fit(X, lo["goals"].astype(float))
    cf = dict(zip(X.columns, md.coef_)); ts = set(lo["team"])
    return ({t: cf.get("team_"+t, 0.) for t in ts}, {t: cf.get("opponent_"+t, 0.) for t in ts},
            md.intercept_, cf["is_home"])

def pois_wdl(P, a, b, neu, mg=8):
    att, dfn, base, home = P; ha = 0 if neu else home
    ega = np.exp(base + att.get(a, 0) + dfn.get(b, 0) + ha); egb = np.exp(base + att.get(b, 0) + dfn.get(a, 0))
    pa = [pois.pmf(i, ega) for i in range(mg+1)]; pb = [pois.pmf(j, egb) for j in range(mg+1)]
    pH = pD = pA = 0.
    for i in range(mg+1):
        for j in range(mg+1):
            p = pa[i]*pb[j]
            if i > j: pH += p
            elif i == j: pD += p
            else: pA += p
    s = pH+pD+pA; return {"A": pA/s, "D": pD/s, "H": pH/s}

TOURN = ["FIFA World Cup", "UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup"]
editions = []
for tn in TOURN:
    sub = feat[feat["tournament"] == tn]
    for y in sorted(sub["date"].dt.year.unique()):
        e = sub[sub["date"].dt.year == y]
        if len(e) >= 8 and e["date"].min() >= pd.Timestamp("2014-01-01"):
            editions.append((tn, y, e))

nll = {"LogReg": 0., "Poisson": 0., "Blend": 0.}; total = 0
for tn, y, e in editions:
    start = e["date"].min()
    tr = feat[(feat["date"] >= "2006-01-01") & (feat["date"] < start)]
    lr = LogisticRegression(max_iter=1000).fit(tr[fc], tr["result"]); lcls = list(lr.classes_)
    P = fit_poisson(res[res["date"] < start])
    lp = lr.predict_proba(e[fc]); e2 = e.reset_index(drop=True)
    for k in range(len(e2)):
        r = e2.iloc[k]; yt = r["result"]
        lprob = {lcls[c]: lp[k][c] for c in range(len(lcls))}
        pprob = pois_wdl(P, r["home_team"], r["away_team"], bool(r["neutral"]))
        bprob = {x: 0.5*lprob[x] + 0.5*pprob[x] for x in LAB}
        nll["LogReg"]  += -math.log(max(lprob[yt], 1e-9))
        nll["Poisson"] += -math.log(max(pprob[yt], 1e-9))
        nll["Blend"]   += -math.log(max(bprob[yt], 1e-9))
        total += 1
    print(f"  tested {tn} {y} ({len(e)} matches)")

print(f"\nPOOLED over {total} matches from {len(editions)} tournaments (log-loss, LOWER=better):")
for m in ["LogReg", "Poisson", "Blend"]:
    print(f"  {m:8s} {nll[m]/total:.4f}")
