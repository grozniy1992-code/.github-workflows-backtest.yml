name: backtest
on:
  workflow_dispatch:
jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install pandas numpy yfinance
      - name: Create script
        run: |
          cat > backtest.py <<'PYEOF'
          #!/usr/bin/env python3
          """Swing-система US Equities: пробій з обсягом (BO) + хибний пробій з дивергенцією (FB).
          Залежності: pandas, numpy; yfinance - лише для завантаження даних.
 
            python backtest.py --selftest              # перевірки без мережі
            python backtest.py                         # 1D: база, walk-forward, placebo
            python backtest.py --timeframe all         # порівняння 1D / 4H / 1H
            python backtest.py --signals               # сигнали за останнім ЗАКРИТИМ денним баром
          """
          import argparse, itertools, json, os, sys
          from dataclasses import dataclass, replace, asdict
          import numpy as np
          import pandas as pd
 
          TICKERS = ["AAPL","MSFT","NVDA","AMD","TSLA","AMZN","META","GOOGL",
                     "AVGO","NFLX","JPM","XOM","UNH","CRM","COST"]
          BENCH = "SPY"
 
          @dataclass(frozen=True)
          class P:
              lookback: int = 20          # рівень = екстремум N попередніх барів
              rvol_min: float = 1.5
              clv_min: float = 0.70       # положення close в діапазоні бару
              stop_buf: float = 0.25      # ATR за екстремумом сигнального бару
              min_risk_atr: float = 1.0
              max_risk_atr: float = 2.5
              max_gap_atr: float = 1.0
              target_r: float = 2.0
              time_stop: int = 15         # барів
              trail: bool = False         # chandelier після +1R
              trail_atr: float = 3.0
              min_price: float = 10.0
              min_dollar_vol: float = 100e6
              atr_pct_min: float = 0.015
              atr_pct_max: float = 0.08
              risk_pct: float = 0.005     # ризик на угоду від капіталу
              max_pos_pct: float = 0.20
              max_gross: float = 1.0
              max_positions: int = 8
              slip_bps: float = 5.0       # на кожну сторону
              comm_share: float = 0.005
 
          # ---------------- дані ----------------
          def download(tickers, interval="1d", years=5):
              import yfinance as yf
              period = f"{years}y" if interval == "1d" else "730d"
              raw = yf.download(tickers, period=period, interval=interval, auto_adjust=True,
                                group_by="ticker", progress=False, threads=False)
              out = {}
              for t in tickers:
                  try:
                      d = raw[t].dropna().rename(columns=str.lower)[["open","high","low","close","volume"]]
                  except KeyError:
                      d = pd.DataFrame()
                  if len(d) < 260:
                      print(f"УВАГА: {t}: недостатньо даних ({len(d)} барів), пропущено", file=sys.stderr); continue
                  if d.index.tz is not None:
                      d.index = d.index.tz_convert("America/New_York").tz_localize(None)
                  out[t] = d
              return out
 
          def drop_unfinished_daily(data):
              now = pd.Timestamp.now(tz="America/New_York")
              if now.hour*60 + now.minute < 16*60 + 15:
                  today = now.tz_localize(None).normalize()
                  data = {t: d[d.index.normalize() < today] for t, d in data.items()}
              return data
 
          def to_4h(d):
              """Дві свічки на сесію: 09:30-13:30 і 13:30-16:00."""
              key = [d.index.normalize(), (d.index.hour*60 + d.index.minute >= 13*60+30)]
              g = d.assign(ts=d.index).groupby(key)
              o = g.agg(ts=("ts","first"), open=("open","first"), high=("high","max"),
                        low=("low","min"), close=("close","last"), volume=("volume","sum"))
              return o.set_index("ts")
 
          def daily_of(d):
              return d.groupby(d.index.normalize()).agg(
                  {"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
 
          # ---------------- індикатори ----------------
          def wilder(s, n):
              return s.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
 
          def atr(d, n=14):
              pc = d.close.shift()
              tr = pd.concat([d.high-d.low, (d.high-pc).abs(), (d.low-pc).abs()], axis=1).max(axis=1)
              return wilder(tr, n)
 
          def rsi(c, n=14):
              x = c.diff()
              up, dn = wilder(x.clip(lower=0), n), wilder((-x).clip(lower=0), n)
              return 100 * up / (up + dn)
 
          def regime(bench):
              """+1: SPY > SMA50, -1: SPY < SMA50 (за денними закриттями)."""
              c = daily_of(bench).close
              m = c.rolling(50).mean()
              return pd.Series(np.where(c > m, 1, np.where(c < m, -1, 0)), index=c.index)
 
          def prepare(d, reg, p, intraday=False):
              """Усі значення в рядку i відомі на момент закриття бару i. Вхід - open бару i+1."""
              x = d.copy()
              x["atr"] = atr(x); x["rsi"] = rsi(x.close)
              x["ema50"] = x.close.ewm(span=50, adjust=False, min_periods=50).mean()
              x["ema200"] = x.close.ewm(span=200, adjust=False, min_periods=200).mean()
              n = p.lookback
              x["hh"] = x.high.rolling(n).max().shift()
              x["ll"] = x.low.rolling(n).min().shift()
              x["rvol"] = x.volume / x.volume.rolling(n).mean().shift()
              rng = (x.high - x.low).replace(0, np.nan)
              x["clv"] = (x.close - x.low) / rng
 
              # скринер і режим: для intraday беремо лише ПОПЕРЕДНІЙ завершений день
              dd = daily_of(d)
              scr = pd.DataFrame({"px": dd.close,
                                  "adv": (dd.close*dd.volume).rolling(20).mean(),
                                  "atrp": atr(dd)/dd.close})
              rg = reg.reindex(scr.index).ffill()
              if intraday:
                  scr, rg = scr.shift(), rg.shift()
              days = x.index.normalize()
              s = scr.reindex(days); s.index = x.index
              x["liquid"] = ((s.px > p.min_price) & (s.adv > p.min_dollar_vol)
                             & s.atrp.between(p.atr_pct_min, p.atr_pct_max))
              x["reg"] = rg.reindex(days).fillna(0).values
 
              # дивергенція RSI проти попереднього екстремуму (3..N барів назад)
              lo, hi, r = x.low.values, x.high.values, x.rsi.values
              bull = np.zeros(len(x), bool); bear = np.zeros(len(x), bool)
              for i in range(n, len(x)):
                  a, b = i-n, i-2
                  j = a + int(np.argmin(lo[a:b])); k = a + int(np.argmax(hi[a:b]))
                  bull[i] = lo[i] < lo[j] and r[i] > r[j]
                  bear[i] = hi[i] > hi[k] and r[i] < r[k]
 
              vol = x.rvol >= p.rvol_min
              top, bot = x.clv >= p.clv_min, x.clv <= 1 - p.clv_min
              up = (x.close > x.ema50) & (x.ema50 > x.ema200)
              dn = (x.close < x.ema50) & (x.ema50 < x.ema200)
              base = x.liquid & vol
              bo_l = base & top & up & (x.close > x.hh) & (x.reg == 1)
              bo_s = base & bot & dn & (x.close < x.ll) & (x.reg == -1)
              fb_l = base & top & bull & (x.low < x.ll) & (x.close > x.ll)
              fb_s = base & bot & bear & (x.high > x.hh) & (x.close < x.hh)
              x["side"] = np.select([bo_l | fb_l, bo_s | fb_s], [1, -1], 0)
              x["setup"] = np.select([bo_l | bo_s, fb_l | fb_s], ["BO", "FB"], "")
              return x
 
          # ---------------- виконання ----------------
          def make_entry(sig, o, p):
              """sig = (side, low, high, close, atr). Повертає (ціна, стоп, тейк) або None."""
              side, low, high, close, a = sig
              if not np.isfinite(a) or a <= 0 or side*(o - close) > p.max_gap_atr*a:
                  return None
              px = o * (1 + side*p.slip_bps/1e4)
              stop = low - p.stop_buf*a if side == 1 else high + p.stop_buf*a
              risk = side*(px - stop)
              if risk <= 0 or risk > p.max_risk_atr*a:
                  return None
              if risk < p.min_risk_atr*a:
                  risk = p.min_risk_atr*a; stop = px - side*risk
              return px, stop, px + side*p.target_r*risk
 
          def backtest(prep, p, start=None, end=None, capital=100_000.0):
              arr = {}
              for t, x in prep.items():
                  x = x if end is None else x[x.index < end]
                  arr[t] = dict(ix={ts: i for i, ts in enumerate(x.index)},
                                **{c: x[c].values for c in
                                   ["open","high","low","close","atr","rvol","side","setup"]})
              times = sorted(set().union(*[a["ix"].keys() for a in arr.values()]))
              if start is not None:
                  times = [t for t in times if t >= start]
              cash, pos, trades, curve, last = capital, {}, [], [], {}
              prev_eq = capital
 
              def close_pos(t, ts, price, why):
                  nonlocal cash
                  q = pos.pop(t); s = q["side"]
                  px = price * (1 - s*p.slip_bps/1e4)
                  pnl = s*(px - q["entry"])*q["qty"] - 2*p.comm_share*q["qty"]
                  cash += pnl
                  trades.append(dict(ticker=t, side="LONG" if s == 1 else "SHORT", setup=q["setup"],
                      entry_time=q["time"], exit_time=ts, entry=q["entry"], exit=px, qty=q["qty"],
                      pnl=pnl, R=pnl/(q["risk"]*q["qty"]), ret_pct=100*pnl/(q["entry"]*q["qty"]),
                      reason=why, bars=q["bars"]))
 
              for ts in times:
                  live = {t: a["ix"][ts] for t, a in arr.items() if ts in a["ix"]}
                  # 1) гепи через стоп/тейк на відкритті
                  for t in [t for t in pos if t in live]:
                      q, o = pos[t], arr[t]["open"][live[t]]; s = q["side"]
                      if s*(o - q["stop"]) <= 0:      close_pos(t, ts, o, "gap_stop")
                      elif s*(o - q["target"]) >= 0:  close_pos(t, ts, o, "gap_target")
                  # 2) входи на відкритті за сигналом попереднього бару; пріоритет - RVOL
                  cands = [(arr[t]["rvol"][i-1], t, i) for t, i in live.items()
                           if i > 0 and t not in pos and arr[t]["side"][i-1] != 0]
                  for _, t, i in sorted(cands, reverse=True):
                      if len(pos) >= p.max_positions: break
                      a = arr[t]; j = i-1
                      e = make_entry((int(a["side"][j]), a["low"][j], a["high"][j],
                                      a["close"][j], a["atr"][j]), a["open"][i], p)
                      if e is None: continue
                      px, stop, tgt = e; risk = abs(px - stop)
                      gross = sum(q["qty"]*last.get(k, q["entry"]) for k, q in pos.items())
                      qty = min(prev_eq*p.risk_pct/risk, prev_eq*p.max_pos_pct/px,
                                max(0.0, prev_eq*p.max_gross - gross)/px)
                      if qty*px < 1000: continue
                      pos[t] = dict(side=int(a["side"][j]), entry=px, stop=stop, target=tgt, qty=qty,
                                    risk=risk, time=ts, setup=a["setup"][j], bars=0,
                                    best=px, atr=a["atr"][j])
                  # 3) всередині бару: якщо зачеплено і стоп, і тейк - рахуємо СТОП
                  for t in [t for t in pos if t in live]:
                      a, i, q = arr[t], live[t], pos[t]; s = q["side"]
                      q["bars"] += 1
                      worst, fav = (a["low"][i], a["high"][i]) if s == 1 else (a["high"][i], a["low"][i])
                      if s*(worst - q["stop"]) <= 0:    close_pos(t, ts, q["stop"], "stop")
                      elif s*(fav - q["target"]) >= 0 and not p.trail:
                          close_pos(t, ts, q["target"], "target")
                      elif a["side"][i] == -s:          close_pos(t, ts, a["close"][i], "reverse")
                      elif q["bars"] >= p.time_stop:    close_pos(t, ts, a["close"][i], "time")
                      elif p.trail:                     # новий стоп діє з наступного бару
                          q["best"] = max(q["best"], fav) if s == 1 else min(q["best"], fav)
                          if s*(q["best"] - q["entry"]) >= q["risk"]:
                              new = q["best"] - s*p.trail_atr*a["atr"][i]
                              q["stop"] = max(q["stop"], new) if s == 1 else min(q["stop"], new)
                  if p.trail:
                      for q in pos.values(): q["target"] = np.inf * q["side"]
                  for t, i in live.items(): last[t] = arr[t]["close"][i]
                  prev_eq = cash + sum(q["side"]*(last[t]-q["entry"])*q["qty"] for t, q in pos.items())
                  curve.append((ts, prev_eq))
              # примусове закриття в кінці вікна
              for t in list(pos): close_pos(t, times[-1], last[t], "end")
              if curve: curve[-1] = (curve[-1][0], cash)
              eq = pd.Series(dict(curve), dtype=float)
              return pd.DataFrame(trades), eq
 
          # ---------------- метрики ----------------
          def metrics(tr, eq, capital=100_000.0):
              if len(tr) == 0:
                  return dict(trades=0)
              gain, loss = tr.pnl[tr.pnl > 0].sum(), -tr.pnl[tr.pnl < 0].sum()
              full = np.concatenate([[capital], eq.values])
              dd = (full/np.maximum.accumulate(full) - 1).min()
              return dict(trades=int(len(tr)), win_rate=round(100*(tr.pnl > 0).mean(), 1),
                  profit_factor=round(float(gain/loss), 2) if loss > 0 else float("inf"),
                  avg_R=round(float(tr.R.mean()), 3), avg_trade_pct=round(float(tr.ret_pct.mean()), 2),
                  max_dd_pct=round(100*float(dd), 1),
                  total_return_pct=round(100*float(eq.iloc[-1]/capital - 1), 1))
 
          def boot_ci(r, n=5000, seed=1):
              """95% CI середнього R (bootstrap; не враховує кореляцію угод - реальний інтервал ширший)."""
              g = np.random.default_rng(seed)
              m = g.choice(r, (n, len(r))).mean(axis=1)
              return [round(float(v), 3) for v in np.percentile(m, [2.5, 97.5])]
 
          def placebo(prep, p, start, real_avg_r, runs=200):
              """Випадкові входи (та сама частота long/short, ті самі виходи). Повертає % прогонів гірших за систему."""
              g = np.random.default_rng(7); res = []
              for _ in range(runs):
                  fake = {}
                  for t, x in prep.items():
                      y = x.copy()
                      side = np.zeros(len(y), int)
                      pool = np.flatnonzero(y.liquid.values & (y.index >= start))
                      for s in (1, -1):
                          k = int(((x.side == s) & (x.index >= start)).sum())
                          free = pool[side[pool] == 0]
                          if k and len(free):
                              side[g.choice(free, min(k, len(free)), replace=False)] = s
                      y["side"] = side; y["setup"] = "RND"
                      fake[t] = y
                  tr, _ = backtest(fake, p, start=start)
                  if len(tr): res.append(tr.R.mean())
              return round(100*float(np.mean(np.array(res) < real_avg_r)), 1)
 
          def build(data, p, intraday):
              reg = regime(data[BENCH])
              return {t: prepare(d, reg, p, intraday) for t, d in data.items() if t != BENCH}
 
          GRID = dict(rvol_min=[1.3, 1.5, 2.0], target_r=[2.0, 3.0], time_stop=[10, 20], trail=[False, True])
 
          def walk_forward(data, p, intraday, start, split):
              best, cache = None, {}
              for vals in itertools.product(*GRID.values()):
                  q = replace(p, **dict(zip(GRID, vals)))
                  prep = cache.get(q.rvol_min) or cache.setdefault(q.rvol_min, build(data, q, intraday))
                  tr, eq = backtest(prep, q, start=start, end=split)      # лише IN-SAMPLE
                  if len(tr) < 30: continue
                  score = tr.R.mean()/tr.R.std()*np.sqrt(len(tr))
                  if best is None or score > best[0]: best = (score, q, prep, metrics(tr, eq))
              return best
 
          def report(data, p, tf, runs, outdir):
              intraday = tf != "1d"
              prep = build(data, p, intraday)
              idx = data[BENCH].index
              first = idx[-1] - pd.DateOffset(years=3)
              start = max(first, idx[min(250, len(idx)-1)])
              split = start + (idx[-1] - start)*2/3
              res = {"timeframe": tf, "start": str(start.date()), "split": str(split.date()),
                     "end": str(idx[-1].date())}
              tr, eq = backtest(prep, p, start=start)
              res["baseline_full"] = metrics(tr, eq)
              tr.to_csv(f"{outdir}/trades_{tf}.csv", index=False); eq.to_csv(f"{outdir}/equity_{tf}.csv")
              if len(tr):
                  for col in ["side", "setup", "reason"]:
                      res[f"by_{col}"] = {k: dict(n=int(len(g)), win=round(100*(g.pnl > 0).mean(), 1),
                                                 avg_R=round(float(g.R.mean()), 3)) for k, g in tr.groupby(col)}
              otr, oeq = backtest(prep, p, start=split)
              res["baseline_out_of_sample"] = metrics(otr, oeq)
              wf = walk_forward(data, p, intraday, start, split)
              if wf is None:
                  res["verdict"] = "НЕДОСТАТНЬО УГОД для оптимізації"; return res
              _, q, qprep, ins = wf
              ttr, teq = backtest(qprep, q, start=split)
              res["optimized_params"] = {k: getattr(q, k) for k in GRID}
              res["optimized_in_sample"] = ins
              res["optimized_out_of_sample"] = m = metrics(ttr, teq)
              if len(ttr) > 1:
                  res["oos_avg_R_ci95"] = ci = boot_ci(ttr.R.values)
                  res["oos_beats_random_pct"] = pl = placebo(qprep, q, split, ttr.R.mean(), runs)
                  checks = {"PF>1.5": m["profit_factor"] > 1.5, "угод>=50": m["trades"] >= 50,
                            "CI_нижня>0": ci[0] > 0, "кращий_за_95%_випадкових": pl >= 95}
                  res["checks"] = {k: bool(v) for k, v in checks.items()}
                  res["verdict"] = "ПРОЙДЕНО (далі paper trading)" if all(checks.values()) else "НЕ ПРОЙДЕНО - не торгувати"
              else:
                  res["verdict"] = "НЕДОСТАТНЬО УГОД поза вибіркою"
              return res
 
          def signals(data, p):
              out = []
              for t, x in build(data, p, False).items():
                  r = x.iloc[-1]
                  if r.side == 0: continue
                  s = int(r.side); a = float(r.atr)
                  stop = float(r.low - p.stop_buf*a if s == 1 else r.high + p.stop_buf*a)
                  out.append(dict(ticker=t, date=str(x.index[-1].date()), side="LONG" if s == 1 else "SHORT",
                      setup=str(r.setup), close=round(float(r.close), 2), atr=round(a, 2),
                      stop_ref=round(stop, 2), rvol=round(float(r.rvol), 2),
                      max_entry=round(float(r.close + s*p.max_gap_atr*a), 2)))
              return out
 
          # ---------------- самоперевірка ----------------
          def synthetic(n=1300, seed=0):
              g = np.random.default_rng(seed); out = {}
              idx = pd.bdate_range("2021-01-04", periods=n)
              for t in TICKERS + [BENCH]:
                  c = 100*np.exp(np.cumsum(g.normal(0, 0.02, n)))
                  o = np.r_[c[0], c[:-1]]*np.exp(g.normal(0, 0.005, n))
                  h = np.maximum(o, c)*(1+np.abs(g.normal(0, 0.01, n)))
                  l = np.minimum(o, c)*(1-np.abs(g.normal(0, 0.01, n)))
                  v = g.lognormal(15.5, 0.5, n)
                  out[t] = pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v), index=idx)
              return out
 
          def selftest():
              p = P(); data = synthetic()
              full = build(data, p, False)
              # 1. Look-ahead: обрізання майбутнього не змінює жодного минулого сигналу
              for cut in (500, 800, 1100):
                  short = build({t: d.iloc[:cut] for t, d in data.items()}, p, False)
                  for t in short:
                      assert (short[t].side.values == full[t].side.values[:cut]).all(), f"look-ahead {t}"
              print("OK  look-ahead: сигнали не залежать від майбутніх барів")
              # 2. Виконання: стоп має пріоритет; геп заповнюється за open
              def mk(rows, sig_at=0):
                  x = pd.DataFrame(rows, columns=["open","high","low","close"],
                                   index=pd.bdate_range("2024-01-01", periods=len(rows)))
                  x["atr"] = 2.0; x["rvol"] = 2.0; x["side"] = 0; x["setup"] = ""
                  x.iloc[sig_at, x.columns.get_loc("side")] = 1
                  x.iloc[sig_at, x.columns.get_loc("setup")] = "BO"
                  return {"X": x}
              q = replace(p, slip_bps=0, comm_share=0)
              tr, _ = backtest(mk([(100,101,98,100), (100,120,90,100)]), q)
              assert tr.reason[0] == "stop" and abs(tr.R[0] + 1) < 1e-9
              print("OK  стоп і тейк в одному барі -> стоп (-1R)")
              tr, _ = backtest(mk([(100,101,98,100), (100,101,99,100), (90,91,89,90)]), q)
              assert tr.reason[0] == "gap_stop" and tr.exit[0] == 90 and tr.R[0] < -1
              print("OK  геп через стоп -> виконання за open, збиток > 1R")
              # 3. Випадкові дані не повинні давати стабільного еджу
              allr = []
              for seed in range(5):
                  tr, _ = backtest(build(synthetic(seed=seed), p, False), p)
                  allr += list(tr.R)
              print(f"OK  на випадкових рядах: угод {len(allr)}, середній R = {np.mean(allr):+.3f} "
                    "(очікується ~0 або трохи нижче через витрати)")
              assert len(allr) > 50 and np.mean(allr) < 0.15
 
          def main():
              ap = argparse.ArgumentParser()
              ap.add_argument("--timeframe", default="1d", choices=["1d","4h","1h","all"])
              ap.add_argument("--tickers", nargs="+", default=TICKERS)
              ap.add_argument("--placebo-runs", type=int, default=200)
              ap.add_argument("--outdir", default="results")
              ap.add_argument("--signals", action="store_true")
              ap.add_argument("--selftest", action="store_true")
              a = ap.parse_args()
              if a.selftest: return selftest()
              os.makedirs(a.outdir, exist_ok=True)
              names = list(dict.fromkeys(a.tickers + [BENCH])); p = P()
              if a.signals:
                  data = drop_unfinished_daily(download(names, "1d", 3))
                  s = signals(data, p)
                  json.dump(s, open(f"{a.outdir}/signals.json", "w"), indent=2)
                  print(json.dumps(s, indent=2)); return
              tfs = ["1d","4h","1h"] if a.timeframe == "all" else [a.timeframe]
              results, hourly = [], None
              for tf in tfs:
                  if tf == "1d":
                      data = drop_unfinished_daily(download(names, "1d", 5))
                  else:
                      hourly = hourly or download(names, "1h")
                      data = {t: to_4h(d) for t, d in hourly.items()} if tf == "4h" else hourly
                  if BENCH not in data or len(data) < 2:
                      sys.exit("Дані не завантажені (ліміт Yahoo або мережа). Повторіть пізніше.")
                  res = report(data, p, tf, a.placebo_runs, a.outdir)
                  res["tickers_loaded"] = len(data) - 1
                  results.append(res)
                  print(json.dumps(res, indent=2, ensure_ascii=False))
              with open(f"{a.outdir}/report.json", "w") as f:
                  json.dump(results, f, indent=2, ensure_ascii=False)
 
          if __name__ == "__main__":
              main()
          PYEOF
      - name: Selftest
        run: python backtest.py --selftest
      - name: Backtest
        run: |
          set -o pipefail
          python backtest.py --timeframe all | tee out.txt
          { echo '```'; cat out.txt; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
      - uses: actions/upload-artifact@v4
        with: { name: results, path: results }
 
