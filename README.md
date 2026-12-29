# Predicting the 2026 World Cup ⚽

I wanted to see if I could predict the World Cup from scratch — no fancy tools, just past results and Python. It grew into a full machine-learning project, and the most interesting thing I learned came from *failing* to make it better (more on that below).

**It got the final right.** The predicted bracket had Spain beating Argentina in the final. I published it on 11 June 2026, before the first match was played. On 19 July, [Spain beat Argentina 1-0](https://www.espn.com/story/_/id/49397462) to win the World Cup.

It forecasts the 2026 World Cup: who tops each group, how the knockout rounds play out, and who ends up lifting the trophy.

![Group stage predictions](report/groups.png)

![Predicted knockout bracket](report/knockout_bracket.png)


**Jump to:** [the live dashboard](report/worldcup_2026_report.html) · [the 2026 simulation](src/simulate_2026_mc.py) · [the experiments](experiments/)

## How it works

There are really two parts.

First, a model that looks at any two teams and estimates the chance of a home win, draw, or away win. It learns from about 50,000 past international matches, using three things about each team: their **Elo rating** (overall strength), their **recent form**, and their **recent goal difference**.

Second, a simulation that plays the whole tournament 10,000 times. Each match is a weighted coin-flip based on the model's odds, so upsets happen at roughly the right rate. After 10,000 runs, I just count how often each team won.

That's it — strength ratings feeding a dice-rolling tournament, repeated thousands of times.

## So who wins?

Here are the championship odds across those 10,000 simulations:

| Team | Win the World Cup | |
|---|---:|---|
| Argentina | **19.3%** | █████████████ |
| Spain | **19.1%** | █████████████ |
| France | 6.8% | █████ |
| Portugal | 6.6% | ████ |
| Mexico | 5.6% | ████ |
| Brazil | 5.5% | ████ |
| Germany | 4.4% | ███ |
| Colombia | 3.9% | ███ |

These odds and the bracket are two different views. The simulations had Argentina ahead by 0.2 points, which is almost a tie. The bracket picks the more likely winner of each match, and it gave Spain a 51% chance in the final. So the model called the right final, but the winner was close to a coin flip.

Spain and Argentina come out neck and neck — no shock, they're the two strongest teams going in. Mexico over-performs at ~6%, almost entirely because hosts get a home-field boost (the USA and Canada do too).

One honest caveat: nobody can really predict the World Cup, and these numbers reflect that. The favourite still only has about a 1-in-5 shot. A model that claimed "90% Brazil" would be lying, not smarter.

## Does it actually work?

I didn't want to just trust my own model, so I tested it on the 2022 World Cup and 2018 World Cup — training it only on matches from *before* the tournament, so it couldn't cheat.

It held up well. Its simulations ranked the eventual champion (Argentina) and the eventual finalist (France) among its top three teams, and its single most-likely bracket predicted the exact Argentina–France final. Not bad for something that had never seen a 2022 result.

## The part I'm actually proud of

Honestly, the prediction isn't the interesting bit. The interesting bit is that I spent a long time trying to make the model *better* — and mostly couldn't.

I tried fancier algorithms (random forests, gradient boosting). I built a proper football goal-scoring model (Poisson / Dixon-Coles). I tried blending models together. I tried adding player statistics — squad market values, last-season goals, the lot.

Then I tested all of it properly, on 895 matches across 21 tournaments:

| What I tried | Did it beat the simple model? |
|---|---|
| Random forests, gradient boosting | No — they overfit |
| Recent form, goal difference as extra features | No — already baked into Elo |
| Poisson goal model | No — slightly worse |
| Blending models together | No |
| Player statistics | No reliable gain |
| **Plain Logistic Regression on Elo + form + goal-diff** | **This one won** |

It turns out team strength is most of what's knowable in football, and a simple, well-behaved model already captures it. Every fancier idea I had either added nothing or made things worse. That was humbling — and genuinely the most useful thing the project taught me: test your assumptions, and don't add complexity just because you can.

## Running it

Everything runs from the repo root.

The quick version needs no downloads — the match data and pre-built features are already included:

```bash
pip install -r requirements.txt
python src/simulate_2026_mc.py     # runs the 2026 prediction
python report/make_report.py       # builds report/worldcup_2026_report.html
```

If you want to rebuild everything from the raw data instead:

```bash
python src/elo.py                  # rebuild the features
python src/model.py                # (optional) compare the algorithms
python src/simulate_2026_mc.py
python report/make_report.py
```

And to run the unit tests:

```bash
pytest
```

## How it's organised

```
worldcup/      the reusable core — data loading, the model, the simulation
src/           entry script for the 2026 prediction
experiments/   all the "can I do better?" tests (Poisson, player data, back-tests)
report/        the dashboard and the script that builds it
tests/         unit tests for the simulation logic  (run: pytest)
data/          match results + pre-built features (included); big player files are not
```

The prediction and dashboard scripts both build on the shared `worldcup/` package, so the core logic lives in one place rather than being copy-pasted. The simulation is seeded, so results are reproducible.

## The data

The core pipeline already includes what it needs (`data/raw/results.csv` plus the pre-built features in `data/clean/`), so it runs straight after cloning. You only need extra files to re-run the player experiment, and those are too big for GitHub:

- Match results — [International football results (Kaggle)](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) (already included here)
- Player data — [Player Scores / Transfermarkt (Kaggle)](https://www.kaggle.com/datasets/davidcariboo/player-scores) → drop into `data/raw/`

## A few honest notes

- Football is hard to predict. Even the best models top out around 55–60% on individual matches, and this one is in that range. It won't see a Morocco-style fairytale coming, because genuinely, you can't.
- Built with Python, pandas, scikit-learn, and a lot of trial and error.
