# XAGUSD (Silver) Ensemble EA — How It Works & Long‑Term Viability

**Repo:** `alexandruchirita4192/MLEnsembleScaleInvariantClassifiersMT5`
**Case study:** XAGUSD, M15, "PreciousMetals" run — validated and tested across 2 consecutive out‑of‑sample periods.
**Date:** 2026‑06‑13

---

## 1. Executive summary

The system is a 6‑model machine‑learning ensemble trained in Python, exported to ONNX, and executed live in an MT5 Expert Advisor (EA) that wraps the model output in a layer of classic rule filters (trend, support/resistance, breakout), ATR‑based stops, confidence position sizing and risk guards.

For this specific silver run it produced two profitable out‑of‑sample periods:

| Period | Dates | Net profit (on $1,000) | Profit factor | Trades | Win rate | Max equity drawdown |
|--------|-------|------------------------|---------------|--------|----------|---------------------|
| **Validation** | 2025‑12‑29 → 2026‑03‑04 | **+$7,060 (+706%)** | 2.03 | 12 | 50% | **59.7%** |
| **Test** | 2026‑03‑04 → 2026‑05‑13 | **+$2,140 (+214%)** | 5.86 | 5 | 60% | **81.7%** |

This looks spectacular, but the result rests on a very thin and fragile foundation. **My assessment: the headline returns are not a reliable indicator of long‑term viability.** The edge that actually generated these profits is mostly a *directional short bias aligned with a falling silver market* plus *high leverage and a 3:1 reward/risk stop structure* — not a robust, statistically demonstrated ML predictive edge. Details and evidence below.

---

## 2. How the repository works

### 2.1 Components

- **`train_mt5_ensemble_scale_invariant.py`** — Python trainer. Pulls bars from MT5 (or CSV), builds features, labels, trains 6 models, derives decision thresholds, runs a walk‑forward report, exports each model to ONNX + metadata.
- **`MT5_Ensemble_ScaleInvariant_Professional.mq5`** — the "Pro" EA used for these backtests (`Expert: MT5_Ensemble_ScaleInvariant_Pro_PreciousMetals_M15`). Loads the 6 ONNX models, recomputes the *same* features live, blends model probabilities, and applies rule filters + risk management.
- **`MT5_Ensemble_ScaleInvariant_Strategy.mq5`** — a simpler EA variant.
- **`output_ensemble_PreciousMetals_M15/`** — the trained artifacts: `mlp/lightgbm/hgb/extratrees/ridge/naivebayes.onnx`, `ensemble_scale_invariant_metadata.json`, importance files, and train/valid/test prediction snapshots.

### 2.2 Features (17, deliberately scale‑invariant)

Returns (`ret_1/3/5/10`), volatility (`vol_10`, `vol_20`, `vol_ratio_10_20`), distance to SMAs (`dist_sma_10/20/50/200`), `zscore_20`, `atr_pct_14`, `range_pct_1`, `body_pct_1`, `rsi_14`, `sma_ratio_50_200`. All are **relative/normalized** (ratios, % distances, z‑scores) rather than raw prices — this is the "scale‑invariant" idea, intended to let a model trained at one price level keep working when price moves to never‑seen ranges. This is a genuinely good design choice and the strongest part of the repo.

### 2.3 Labeling (triple‑barrier)

`add_triple_barrier_target` labels each bar by simulating, over the next `horizon_bars = 8` M15 bars, whether a **take‑profit at 3×ATR** or **stop at 1×ATR** would be hit first, for both a hypothetical buy and sell. This is a sound, forward‑looking labeling method and matches the EA's live TP/SL (3×ATR / 1×ATR → **3:1 reward‑to‑risk**).

### 2.4 Models & ensembling

Six diverse models (MLP, LightGBM, HistGradientBoosting, ExtraTrees, Ridge, GaussianNB). Each outputs class probabilities for `{SELL, FLAT, BUY}`; the ensemble takes a **weighted average** of probabilities (`weighted_probabilities`). A trade is taken only when the best‑direction probability ≥ `entry_prob_threshold` **and** the gap to the second‑best class ≥ `min_prob_gap` (`classify_with_thresholds`). Thresholds are derived from training‑set probability quantiles.

### 2.5 The MT5 execution overlay (this is where most of the real behavior lives)

In `OnTick`, after the ML signal is computed, several rule filters can veto or shape the trade:

- **Trend filter (`InpUseTrend=true`):** `GetTrend()` compares **SMA50 vs SMA200**. A BUY signal is dropped unless SMA50 > SMA200; a SELL signal is dropped unless SMA50 < SMA200. → *Trades are forced to align with the prevailing macro trend.*
- **Support/Resistance + Breakout filters:** block buys near resistance / sells near support unless a breakout condition fires (with an unusual `InpBreakoutMeansReversalOfTrend=true` interpretation).
- **Risk management:** ATR stops (SL 1×ATR, TP 3×ATR), `InpMaxBarsInTrade=8` time exit, cooldown after close, adaptive spread guard, and a daily‑loss guard.
- **Confidence position sizing (`InpUseConfidenceSizing=true`):** lot size scales from 0.5× to 3× base lots based on how far probability/gap exceed thresholds.

### 2.6 Important: the live config differs from the trained metadata

The trained metadata (`ensemble_scale_invariant_metadata.json`) used **equal weights (1/6 each)** and produced an almost inert classifier on its own: balanced accuracy ≈ **0.333 (random)**, and on the held‑out valid/test sets it accepted **1 and 0 trades respectively** with **0% directional precision on the validation trade**. In plain terms, *the standalone ML ensemble as trained predicts "FLAT" essentially all the time and shows no measurable directional skill out‑of‑sample.*

The profitable backtests, by contrast, were run with **only 2 of the 6 models active** (`InpHgbWeight=0.5`, `InpNaiveBayesWeight=0.5`, the other four = 0), `InpEntryProbThreshold=0.5`, `InpMinProbGap=0.15` — i.e. a hand‑tuned configuration different from what training selected. So the profits come from a *manually chosen* subset + the rule overlay, not from the ensemble the trainer actually validated.

---

## 3. What actually made money (evidence from the trade logs)

**Every single trade in both periods was a SHORT.** (Reports: "Long Trades (won %): 0 (0.00%)" in both.) Silver fell over the study window — entry prices walk down from ~$102–104 (late Jan) to the mid‑$60s. The SMA50/200 trend filter was in "downtrend" mode, so it only ever let short signals through, and shorting a falling market with a 3:1 RR stop produced the gains.

Concrete test‑period detail: the test report's 5 trades **all occurred in a single week (2026‑03‑19 → 2026‑03‑26)**, then the EA took **no trades at all for the remaining ~7 weeks** of the test window. So "profitable for the whole test period" really means "caught one good week of a silver sell‑off and then sat flat."

So the realized edge decomposes roughly as:
1. **Directional alignment with a strong silver downtrend** (trend filter) — the dominant factor.
2. **Asymmetric 3:1 reward/risk** triple‑barrier stops — a 50% win rate is profitable at 3:1.
3. **High leverage + confidence sizing** — 1:1000 leverage, 0.1–0.25 lots on ~$80 silver against a $1,000 account, which is what turns a handful of trades into +700%.

The ML ensemble's independent contribution to this is unproven (see the random‑level accuracy above).

---

## 4. Long‑term viability assessment

### Strengths
- **Scale‑invariant feature design** is the right idea for an instrument whose price level drifts a lot — it should generalize across price regimes better than raw‑price features.
- **Sound labeling** (triple‑barrier) consistent with live execution.
- **Disciplined risk plumbing**: ATR stops, fixed 3:1 RR, time stop, cooldown, spread guard, daily‑loss guard — these are professional touches.
- **Two consecutive out‑of‑sample profitable periods** with proper chronological train→valid→test separation is methodologically better than a single in‑sample fit.

### Serious concerns (why I would NOT rely on this for the long run as‑is)

1. **Statistically meaningless sample size.** 12 + 5 = **17 trades total**, and the test period is effectively **5 trades in one week**. No conclusion about edge can be drawn from this; results are dominated by luck and a single market move. You would want hundreds of trades across multiple regimes before trusting it.

2. **One‑sided / regime‑dependent.** 100% short trades. The performance is essentially a leveraged bet that silver keeps falling, enforced by the trend filter. In a *rising* silver market it would only take longs (untested here), and in a *choppy/sideways* market the trend filter flips back and forth and the 1×ATR stops tend to bleed. The two "successful" periods were the same regime (downtrend), so they are **not independent evidence** — they are two slices of one trend.

3. **The ML model shows no standalone skill.** Balanced accuracy ≈ 0.333 and ~0 accepted trades out‑of‑sample for the as‑trained ensemble. The working config is a *manually re‑weighted, 2‑model* subset with re‑tuned thresholds. That is parameter selection after seeing data → **overfitting / selection‑bias risk**. The "model" is doing little; the rules and RR are doing the work.

4. **Catastrophic drawdowns.** Max **equity** drawdown was **59.7%** (valid) and **81.7%** (test). An 80%+ equity drawdown means the account was, at a point, within a hair of being wiped out even though it ended up. With this leverage and sizing, **risk of ruin is very high**; a slightly worse entry or a gap could blow the account before the favorable move arrives. The eye‑popping % returns and the near‑ruin drawdowns are two sides of the same leverage coin.

5. **Survivorship / cherry‑picking.** The task framing — "this is the precious metal that *was able to be successful*" — implies other instruments or runs did **not** succeed. Reporting the one winner out of many candidates massively inflates apparent edge. The honest question is the hit rate across *all* instruments/runs attempted, not this single survivor.

6. **Config drift between training and deployment** (Section 2.6) means the validated artifact and the deployed strategy are not the same thing, so the walk‑forward validation in the trainer doesn't actually certify the deployed config.

7. **Non‑stationarity.** Precious‑metals behavior changes with macro regime (rates, USD, risk sentiment). A model trained 2022‑2025 and a downtrend‑tuned filter set have no guarantee of matching the next regime.

### Bottom line
- **As a proof of concept / engineering scaffold: viable and well‑built.** The pipeline (scale‑invariant features → ONNX → MT5 with risk controls) is solid and reusable.
- **As a long‑term money‑making strategy on the strength of this evidence: not demonstrated, and currently high‑risk.** The two profitable periods are too few trades, one‑directional, regime‑dependent, levered to near‑ruin drawdowns, and driven by rules rather than a model with proven skill. I would treat the +706% / +214% as *survivor anecdotes*, not an expectation of future performance.

---

## 5. What would actually de‑risk this (recommended next steps)

1. **Far more data / trades.** Run multi‑year backtests producing **hundreds of trades** across bull, bear and range regimes; report per‑regime stats separately.
2. **Test both directions and the no‑trend‑filter variant** to isolate whether the model adds anything beyond "trade with the trend."
3. **Walk‑forward / rolling re‑training** with the *exact deployed config* (same weights and thresholds used live), so validation certifies what you actually run. Fix the train‑vs‑deploy config mismatch.
4. **Report the full instrument universe**, not just the winner, to remove survivorship bias (how many symbols were tried, how many were profitable OOS).
5. **Size for survival.** Add fixed‑fractional risk per trade (e.g. ≤1–2% account risk), cap leverage, and re‑measure returns at a drawdown you could actually tolerate (target max DD well under ~25%). Expect the headline % returns to drop by an order of magnitude — that is the realistic figure.
6. **Ablation of the ensemble.** Since balanced accuracy is ~random, measure each model's standalone OOS skill; drop or retrain models that add no edge, and confirm the ensemble beats a trend‑filter‑only baseline.
7. **Forward/paper trade** on a demo for a meaningful number of trades before risking capital.
