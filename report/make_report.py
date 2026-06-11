##start report/worldcup_2026_report.html

"""Generate a premium, self-contained HTML report of the 2026 World Cup prediction.
Open the resulting worldcup_2026_report.html in any browser (or VS Code preview).
Flags come from flagcdn.com (needs internet when viewing).
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from worldcup.data import load_features, load_strength, load_2026_fixtures, derive_groups
from worldcup.model import train_model, build_odds
from worldcup.simulate import monte_carlo, most_likely_bracket
from worldcup.config import N_SIMULATIONS, SEED

features = load_features()
model = train_model(features)
strength = load_strength("now")
elo = strength["elo"].to_dict()
groups = derive_groups(load_2026_fixtures())
teams = [t for ms in groups.values() for t in ms]
odds = build_odds(model, strength, teams)

ml = most_likely_bracket(groups, odds, elo)
stand, best, levels, champion = ml["standings"], ml["best_thirds"], ml["levels"], ml["champion"]
mc = monte_carlo(groups, odds, elo, n=N_SIMULATIONS, seed=SEED)
QUAL = {t: round(mc["group_winner"][t] / mc["n"], 3) for t in teams}   # chance to WIN the group

ISO = {"Algeria":"DZ","Argentina":"AR","Austria":"AT","Jordan":"JO","Australia":"AU","Paraguay":"PY","Turkey":"TR",
"United States":"US","Belgium":"BE","Egypt":"EG","Iran":"IR","New Zealand":"NZ","Bosnia and Herzegovina":"BA","Canada":"CA",
"Qatar":"QA","Switzerland":"CH","Brazil":"BR","Haiti":"HT","Morocco":"MA","Scotland":"GB-SCT","Cape Verde":"CV","Saudi Arabia":"SA",
"Spain":"ES","Uruguay":"UY","Colombia":"CO","DR Congo":"CD","Portugal":"PT","Uzbekistan":"UZ","Croatia":"HR","England":"GB-ENG",
"Ghana":"GH","Panama":"PA","Curaçao":"CW","Ecuador":"EC","Germany":"DE","Ivory Coast":"CI","Czech Republic":"CZ","Mexico":"MX",
"South Africa":"ZA","South Korea":"KR","France":"FR","Iraq":"IQ","Norway":"NO","Senegal":"SN","Japan":"JP","Netherlands":"NL",
"Sweden":"SE","Tunisia":"TN"}
FLAG = {t: f"https://flagcdn.com/w40/{ISO[t].lower()}.png" for t in teams}
DATA = {"groups": {g: [t for t in stand[g]] for g in groups}, "best": sorted(best), "levels": levels, "champion": champion}

HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>World Cup 2026 - Model Prediction</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,-apple-system,sans-serif;background:radial-gradient(1200px 600px at 50% -10%,#1b2647 0%,#0a0f1f 60%);color:#e7ecf5;min-height:100vh;padding:48px 24px 64px}
.wrap{max-width:1420px;margin:0 auto}
.hero{text-align:center;margin-bottom:40px}
.kick{letter-spacing:4px;font-size:13px;color:#7c8db5;text-transform:uppercase}
h1{font-size:46px;font-weight:800;letter-spacing:-1px;margin:6px 0;background:linear-gradient(90deg,#fbbf24,#fde68a);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:#9fb0d4;font-size:15px}
.champ{display:inline-flex;align-items:center;gap:14px;margin-top:22px;padding:14px 26px;border-radius:16px;background:linear-gradient(135deg,#fbbf24,#f59e0b);color:#3a2606;box-shadow:0 10px 30px rgba(245,158,11,.25)}
.champ img{width:46px;height:34px;border-radius:4px;object-fit:cover;box-shadow:0 2px 6px rgba(0,0,0,.3)}
.champ b{font-size:24px}.champ .lab{font-size:11px;letter-spacing:2px;text-transform:uppercase;opacity:.8}
h2{font-size:20px;font-weight:700;margin:44px 0 18px;color:#cdd8ef;display:flex;align-items:center;gap:10px}
h2::before{content:"";width:4px;height:20px;background:#fbbf24;border-radius:3px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:16px}
.card{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:16px 18px}
.card h3{font-size:13px;letter-spacing:2px;text-transform:uppercase;color:#8aa0cc;margin-bottom:12px}
.tr{display:flex;align-items:center;gap:11px;padding:8px 0;border-top:1px solid rgba(255,255,255,.05)}
.tr:first-of-type{border-top:none}
.rk{width:14px;font-size:12px;color:#5f7099;font-weight:700}
.fl{width:28px;height:20px;border-radius:3px;object-fit:cover;box-shadow:0 1px 3px rgba(0,0,0,.45);flex-shrink:0}
.nm{flex:1;font-size:14px}
.pp{font-size:12px;font-weight:700;padding:3px 10px;border-radius:20px;background:rgba(255,255,255,.07);min-width:46px;text-align:center}
.q1 .nm{color:#fff;font-weight:600}.q1 .rk{color:#34d399}.q3 .nm{color:#cfe0ff;font-weight:600}.q3 .rk{color:#60a5fa}.out{opacity:.5}
.q1 .pp{background:rgba(52,211,153,.16);color:#6ee7b7}.q3 .pp{background:rgba(96,165,250,.16);color:#93c5fd}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;color:#9fb0d4;margin-bottom:18px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:middle}
.bracket{padding-bottom:14px}.bracket svg{width:100%;height:auto}
footer{text-align:center;color:#5f7099;font-size:12px;margin-top:40px;line-height:1.7}
</style></head><body><div class="wrap">
<div class="hero"><div class="kick">FIFA World Cup 2026 &middot; United States &middot; Canada &middot; Mexico</div>
<h1>Predicted Tournament</h1>
<div class="sub">Machine-learning forecast &middot; Elo + form + goal-difference model &middot; 10,000 Monte-Carlo simulations</div>
<div class="champ" id="champ"></div></div>
<h2>Group stage &mdash; chance to win the group</h2>
<div class="legend">
<span><span class="dot" style="background:#34d399"></span>Qualify 1st / 2nd</span>
<span><span class="dot" style="background:#60a5fa"></span>Best-8 third place</span>
<span><span class="dot" style="background:#5f7099"></span>Eliminated</span></div>
<div class="grid" id="groups"></div>
<h2>Knockout bracket &mdash; road to the title</h2>
<div class="bracket" id="bracket"></div>
<footer>Model: Logistic Regression on Elo, recent form &amp; goal difference, with home advantage for the three hosts.<br>
Group % = chance to finish 1st in the group over 10,000 simulations (the four add up to 100%). Bracket = most-likely path; % = win probability for that tie.</footer>
</div>
<script>
const DATA=__DATA__, FLAG=__FLAG__, QUAL=__QUAL__, BEST=new Set(DATA.best);
const ch=DATA.champion;
document.getElementById("champ").innerHTML=`<img src="${FLAG[ch]}" alt=""><div style="text-align:left"><div class="lab">Predicted champion</div><b>${ch}</b></div>`;
let gh="";for(const[g,rows]of Object.entries(DATA.groups)){gh+=`<div class="card"><h3>Group ${g}</h3>`;rows.forEach((t,i)=>{let c=i<2?"q1":(BEST.has(t)?"q3":"out");gh+=`<div class="tr ${c}"><span class="rk">${i+1}</span><img class="fl" src="${FLAG[t]}" alt=""><span class="nm">${t}</span><span class="pp">${Math.round(QUAL[t]*100)}%</span></div>`})+"";gh+="</div>"}
document.getElementById("groups").innerHTML=gh;
const lv=DATA.levels,CW=212,CH=54,VG=14,HG=44,COL=CW+HG,M=34;
let cen=[[]];for(let i=0;i<lv[0].length;i++)cen[0].push(M+i*(CH+VG)+CH/2);
for(let r=1;r<lv.length;r++){let p=cen[r-1],c=[];for(let i=0;i<lv[r].length;i++)c.push((p[2*i]+p[2*i+1])/2);cen.push(c)}
const H=M*2+lv[0].length*(CH+VG),W=M+lv.length*COL+CW+60;
const TT=["Round of 32","Round of 16","Quarter-finals","Semi-finals","Final"];
let s=`<svg viewBox="0 0 ${W} ${H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="'Segoe UI',sans-serif">`;
for(let r=0;r<lv.length-1;r++)for(let i=0;i<lv[r].length;i++){let x1=M+r*COL+CW,y1=cen[r][i],x2=M+(r+1)*COL,y2=cen[r+1][(i/2|0)],mx=(x1+x2)/2;s+=`<path d="M${x1} ${y1} H${mx} V${y2} H${x2}" fill="none" stroke="#2b3656" stroke-width="1.4"/>`}
for(let r=0;r<lv.length;r++){let x=M+r*COL;s+=`<text x="${x+CW/2}" y="20" fill="#7c8db5" font-size="12" font-weight="700" letter-spacing="1" text-anchor="middle">${TT[r].toUpperCase()}</text>`;
for(let i=0;i<lv[r].length;i++){let[a,b,w,p]=lv[r][i],y=cen[r][i]-CH/2;
s+=`<rect x="${x}" y="${y}" width="${CW}" height="${CH}" rx="9" fill="#161f38" stroke="#2b3656"/>`;
[[a,y+CH*0.30],[b,y+CH*0.70]].forEach(([tm,ty])=>{let win=tm===w,col=win?"#fbbf24":"#8294b8",fw=win?"700":"400";
s+=`<image href="${FLAG[tm]}" x="${x+12}" y="${ty-9}" width="26" height="18"/><text x="${x+46}" y="${ty+4}" fill="${col}" font-size="12.5" font-weight="${fw}">${tm}</text>`});
s+=`<text x="${x+CW-8}" y="${cen[r][i]+4}" fill="#fbbf24" font-size="11" font-weight="700" text-anchor="end">${Math.round(p*100)}%</text>`}}
let fx=M+lv.length*COL,fy=cen[lv.length-1][0];
s+=`<text x="${fx+CW/2}" y="20" fill="#7c8db5" font-size="12" font-weight="700" letter-spacing="1" text-anchor="middle">CHAMPION</text>`;
s+=`<rect x="${fx}" y="${fy-CH/2}" width="${CW}" height="${CH}" rx="11" fill="#fbbf24"/>`;
s+=`<image href="${FLAG[ch]}" x="${fx+14}" y="${fy-14}" width="38" height="28"/><text x="${fx+60}" y="${fy+6}" fill="#3a2606" font-size="18" font-weight="800">${ch}</text>`;
s+="</svg>";document.getElementById("bracket").innerHTML=s;
</script></body></html>"""

html = (HTML.replace("__DATA__", json.dumps(DATA, ensure_ascii=False))
            .replace("__FLAG__", json.dumps(FLAG, ensure_ascii=False))
            .replace("__QUAL__", json.dumps(QUAL, ensure_ascii=False)))
open("report/worldcup_2026_report.html", "w", encoding="utf-8").write(html)
print("Saved report/worldcup_2026_report.html - champion:", champion)
for g in ["A", "F"]:
    print(f"Group {g} win% (sums to ~100):", {t: f"{QUAL[t]*100:.0f}%" for t in stand[g]})
