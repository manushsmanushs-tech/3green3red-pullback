import yfinance as yf, pandas as pd, numpy as np, re, requests, time
from datetime import datetime
from zoneinfo import ZoneInfo

try:                                   # running in Google Colab
    from google.colab import files
    IN_COLAB = True
except ImportError:                    # running on GitHub Actions / local
    IN_COLAB = False
    import matplotlib
    matplotlib.use("Agg")              # no display on the runner
import matplotlib.pyplot as plt

# ================= SETTINGS =================
MIN_STREAK       = 3          # minimum candles in the strong move
MAX_STREAK       = 25         # maximum candles in the strong move
PULLBACK_WINDOW  = 5          # candles allowed for the breakout after the pullback candle
RR               = 2.0        # target = RR x risk
LAST_ENTRY_TIME  = "15:00"    # no new entries on candles starting after this (use "11:30" to test morning only)
LAST_CANDLE_TIME = "15:10"    # last candle used (closes 15:15); open trades exit at its close
MIN_RISK_PCT     = 0.05       # skip if SL distance < 0.05% of entry
MAX_RISK_PCT     = None       # e.g. 2.0 to skip setups with SL wider than 2%, None = off
EXTRA            = ["BANKINDIA", "DATAPATTNS"]
PERIOD           = "60d"      # Yahoo's maximum for 5-minute data
BATCH            = 40
# ============================================

IST = ZoneInfo("Asia/Kolkata")
now_ist = datetime.now(IST)
INDEX_NAMES = {"NIFTY","BANKNIFTY","FINNIFTY","MIDCPNIFTY","NIFTYNXT50","SENSEX","BANKEX","SYMBOL"}

BACKUP = """RELIANCE TCS HDFCBANK ICICIBANK INFY SBIN BHARTIARTL ITC KOTAKBANK LT
AXISBANK HINDUNILVR BAJFINANCE MARUTI SUNPHARMA TMPV TATASTEEL NTPC POWERGRID
ONGC ADANIENT ADANIPORTS COALINDIA JSWSTEEL HCLTECH WIPRO TECHM ULTRACEMCO
ASIANPAINT TITAN NESTLEIND M&M BAJAJFINSV INDUSINDBK HINDALCO GRASIM DRREDDY
CIPLA EICHERMOT HEROMOTOCO BPCL IOC DIVISLAB APOLLOHOSP TATACONSUM BRITANNIA
SBILIFE HDFCLIFE VEDL BANKBARODA PNB CANBK FEDERALBNK IDFCFIRSTB DLF
GAIL SAIL JINDALSTEL TATAPOWER ETERNAL HAL BEL TRENT PFC RECLTD
LUPIN AUROPHARMA BIOCON MUTHOOTFIN CHOLAFIN BAJAJ-AUTO SHRIRAMFIN LICHSGFIN
IRCTC INDIGO NMDC BHEL PIDILITIND GODREJCP DABUR HAVELLS VOLTAS
BANKINDIA DATAPATTNS UNIONBANK IDEA YESBANK RVNL IRFC NHPC SUZLON
ABCAPITAL ABB AUBANK BANDHANBNK BSE CDSL CGPOWER DIXON HDFCAMC HUDCO
JIOFIN KALYANKJIL KEI LODHA MAXHEALTH MAZDOCK MCX MFSL NYKAA OFSS
PAYTM PERSISTENT PETRONET POLYCAB POWERINDIA PRESTIGE SIEMENS SOLARINDS
SUPREMEIND TATAELXSI TATATECH TIINDIA TORNTPHARM TORNTPOWER UNOMINDA
UPL VBL WAAREEENER INOXWIND PPLPHARMA""".split()

def get_symbols():
    try:
        r = requests.get("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        syms = []
        for line in r.text.splitlines():
            p = line.split(",")
            if len(p) < 2:
                continue
            s = p[1].strip().upper()
            if s and s not in INDEX_NAMES and re.fullmatch(r"[A-Z0-9&\-]+", s):
                syms.append(s)
        syms = list(dict.fromkeys(syms))
        if len(syms) >= 100:
            print("F&O list loaded from NSE:", len(syms), "stocks")
            return syms
    except Exception as e:
        print("NSE list failed:", e)
    print("Using backup list")
    return list(BACKUP)

symbols = get_symbols()
for e in EXTRA:
    if e not in symbols:
        symbols.append(e)
tickers = [s + ".NS" for s in symbols]
print("Total stocks to scan:", len(tickers))

trades = []
stats = dict(setups=0, triggered=0, cancelled=0, risk_skipped=0)

def find_trades(sym, d):
    d = d.between_time("09:15", LAST_CANDLE_TIME)
    n = len(d)
    if n < MIN_STREAK + 2:
        return
    o, h, l, c = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    tm = d.index.strftime("%H:%M")
    # gap5[j] = True if candle j comes exactly 5 minutes after candle j-1
    gap5 = np.concatenate([[True], (d.index[1:] - d.index[:-1]) == pd.Timedelta(minutes=5)])
    col = np.where(c > o, 1, np.where(c < o, -1, 0))

    i = 0
    while i < n - 1:
        sc = col[i]
        if sc == 0:
            i += 1
            continue
        # build the strong move: same colour, each close beyond previous candle's low/high
        e = i
        while (e + 1 < n and gap5[e + 1] and col[e + 1] == sc and
               ((c[e + 1] > h[e]) if sc == 1 else (c[e + 1] < l[e]))):
            e += 1
        L = e - i + 1
        p = e + 1                                   # pullback candle (must be right after the move)

        if not (MIN_STREAK <= L <= MAX_STREAK and p < n and gap5[p] and col[p] == -sc):
            i = p
            continue

        stats["setups"] += 1
        side = "BUY" if sc == 1 else "SELL"
        if side == "SELL":
            level = min(l[p], l[e]); sl = h[p]
        else:
            level = max(h[p], h[e]); sl = l[p]

        # look for the breakout in the next PULLBACK_WINDOW candles
        entry_idx = None
        for k in range(p + 1, min(n - 1, p + PULLBACK_WINDOW) + 1):
            if not gap5[k] or tm[k] > LAST_ENTRY_TIME:
                break
            if (side == "SELL" and l[k] <= level) or (side == "BUY" and h[k] >= level):
                entry_idx = k
                break

        if entry_idx is None:
            stats["cancelled"] += 1
            i = p
            continue

        k = entry_idx
        entry = min(level, o[k]) if side == "SELL" else max(level, o[k])
        risk = abs(sl - entry)
        risk_pct = risk / entry * 100
        if risk <= 0 or risk_pct < MIN_RISK_PCT or (MAX_RISK_PCT is not None and risk_pct > MAX_RISK_PCT):
            stats["risk_skipped"] += 1
            i = p
            continue

        target = entry - RR * risk if side == "SELL" else entry + RR * risk
        exit_price, reason, m_exit = c[n - 1], "EOD", n - 1
        for m in range(k, n):
            if m > k:   # gap through the stop at the open
                if side == "SELL" and o[m] >= sl:
                    exit_price, reason, m_exit = o[m], "SL", m; break
                if side == "BUY" and o[m] <= sl:
                    exit_price, reason, m_exit = o[m], "SL", m; break
            if side == "SELL":
                if h[m] >= sl:
                    exit_price, reason, m_exit = sl, "SL", m; break
                if l[m] <= target:
                    exit_price, reason, m_exit = target, "TARGET", m; break
            else:
                if l[m] <= sl:
                    exit_price, reason, m_exit = sl, "SL", m; break
                if h[m] >= target:
                    exit_price, reason, m_exit = target, "TARGET", m; break

        pnl = (entry - exit_price) if side == "SELL" else (exit_price - entry)
        stats["triggered"] += 1
        trades.append(dict(
            Date=d.index[0].date(), Symbol=sym, Side=side, Streak=L,
            PullbackTime=tm[p], EntryTime=tm[k], CandlesToBreak=k - p,
            Entry=round(entry, 2), SL=round(sl, 2), Target=round(target, 2),
            Exit=round(exit_price, 2), ExitTime=tm[m_exit], Reason=reason,
            R=round(pnl / risk, 2), PnL_pct=round(pnl / entry * 100, 3)))
        i = m_exit + 1

print("Downloading data... (takes a few minutes)")
no_data = []
for b in range(0, len(tickers), BATCH):
    batch = tickers[b:b + BATCH]
    try:
        df = yf.download(batch, period=PERIOD, interval="5m", group_by="ticker",
                         progress=False, auto_adjust=False, threads=True)
    except Exception as ex:
        print("Batch error:", ex); no_data += batch; continue
    if df is None or df.empty:
        no_data += batch; continue
    for tk in batch:
        try:
            x = df[tk].copy() if isinstance(df.columns, pd.MultiIndex) else df.copy()
            x = x.dropna(subset=["Open", "High", "Low", "Close"])
            if x.empty:
                no_data.append(tk); continue
            x.index = x.index.tz_convert(IST) if x.index.tz else x.index.tz_localize("UTC").tz_convert(IST)
            x = x[x.index + pd.Timedelta(minutes=5) <= now_ist]     # drop a candle still forming
            for _, d in x.groupby(x.index.date):
                find_trades(tk.replace(".NS", ""), d)
        except Exception:
            no_data.append(tk)
    print(f"  done {min(b + BATCH, len(tickers))}/{len(tickers)}")
    time.sleep(1)

if no_data:
    print("\nNo data from Yahoo for", len(no_data), "stocks:", ", ".join(x.replace(".NS", "") for x in no_data))

T = pd.DataFrame(trades)
print("\n========== SETUP FUNNEL ==========")
print("Setups found (move + pullback candle):", stats["setups"])
print("Broke out within the window (trades) :", stats["triggered"],
      "(%.1f%%)" % (stats["triggered"] / max(stats["setups"], 1) * 100))
print("Cancelled (no break in time)          :", stats["cancelled"])
print("Skipped (risk filter)                 :", stats["risk_skipped"])

if T.empty:
    print("\nNo trades found.")
else:
    T = T.sort_values(["Date", "EntryTime", "Symbol"]).reset_index(drop=True)
    days = T.Date.nunique()
    wins = T[T.R > 0]
    gp, gl = T[T.R > 0].R.sum(), -T[T.R < 0].R.sum()
    cum = T.R.cumsum()
    maxdd = (cum.cummax() - cum).max()

    print("\n========== BACKTEST SUMMARY (RR 1:%.0f) ==========" % RR)
    print("Period         :", T.Date.min(), "to", T.Date.max(), f"({days} trading days with trades)")
    print("Total trades   :", len(T), "(%.1f per day)" % (len(T) / days))
    print("Win rate       : %.1f%%" % (len(wins) / len(T) * 100))
    print("Total R        : %.1f" % T.R.sum())
    print("Avg R / trade  : %.3f" % T.R.mean())
    print("Avg pct / trade: %.3f%%" % T.PnL_pct.mean())
    print("Profit factor  : %.2f" % (gp / gl if gl > 0 else np.inf))
    print("Max drawdown   : %.1f R" % maxdd)

    def table(g):
        return g.agg(Trades=("R", "count"), WinRate=("R", lambda x: (x > 0).mean() * 100),
                     AvgR=("R", "mean"), TotalR=("R", "sum")).round(2)

    print("\nBy side:\n", table(T.groupby("Side")))
    print("\nBy exit reason:\n", T.Reason.value_counts())
    T["StreakBucket"] = pd.cut(T.Streak, [2, 3, 4, 5, 7, 25], labels=["3", "4", "5", "6-7", "8+"])
    print("\nBy streak length:\n", table(T.groupby("StreakBucket", observed=True)))
    print("\nBy candles taken to break (1 = next candle):\n", table(T.groupby("CandlesToBreak")))
    T["EntryHour"] = T.EntryTime.str[:2]
    print("\nBy entry hour:\n", table(T.groupby("EntryHour")))
    print("\nTop 10 stocks (Total R):\n", T.groupby("Symbol").R.sum().sort_values(ascending=False).head(10).round(1))
    print("\nBottom 10 stocks (Total R):\n", T.groupby("Symbol").R.sum().sort_values().head(10).round(1))
    print("\nLatest 15 trades:\n", T.drop(columns=["StreakBucket", "EntryHour"]).tail(15).to_string(index=False))

    plt.figure(figsize=(10, 4)); plt.plot(cum.values)
    plt.title("Equity curve (cumulative R)"); plt.xlabel("Trade #"); plt.ylabel("R"); plt.grid(True)
    if IN_COLAB:
        plt.show()
    else:
        plt.savefig("equity_curve.png", dpi=120); plt.close()

    T.drop(columns=["StreakBucket", "EntryHour"]).to_csv("pullback_breakout_backtest.csv", index=False)
    if IN_COLAB:
        files.download("pullback_breakout_backtest.csv")
