import os, re, time, requests
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, yfinance as yf

TOKEN   = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
MODE    = os.environ.get("MODE", "live").strip().lower()   # "live" or "test"

# ================= SETTINGS =================
MIN_STREAK      = 3        # opening move: minimum candles (starting at 9:15)
MAX_STREAK      = 25       # opening move: maximum candles
PULLBACK_WINDOW = 5        # candles allowed for the breakout after the pullback candle
RR              = 2.0      # target = RR x risk
MIN_RISK_PCT    = 0.05     # skip if SL distance < 0.05% of entry
MAX_RISK_PCT    = None     # e.g. 2.0 to skip wide-SL setups, None = off
SEND_SETUP_READY = False   # True = also send "setup ready" when the pullback candle closes
SCAN_START = dtime(9, 35)  # earliest possible setup is ready at 9:35
SCAN_END   = dtime(11, 55) # latest possible breakout is around 11:50
EXTRA = ["BANKINDIA", "DATAPATTNS"]
# SL rule: BUY = low of the breakout candle | SELL = high of the breakout candle
# The alert is sent when the breakout candle closes, so the SL is exact.
# ============================================

IST = ZoneInfo("Asia/Kolkata")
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


def send(text):
    for i in range(0, len(text), 3800):
        try:
            r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                              data={"chat_id": CHAT_ID, "text": text[i:i+3800]}, timeout=20)
            if r.status_code != 200:
                print("Telegram error:", r.text)
        except Exception as e:
            print("Telegram send failed:", e)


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
            print("F&O list from NSE:", len(syms))
            return syms
    except Exception as e:
        print("NSE list failed:", e)
    print("Using backup list")
    return list(BACKUP)


def download(tickers):
    """Returns {symbol: DataFrame (IST index)}"""
    out = {}
    for i in range(0, len(tickers), 80):
        batch = tickers[i:i+80]
        try:
            df = yf.download(batch, period="5d", interval="5m", group_by="ticker",
                             progress=False, auto_adjust=False, threads=True)
        except Exception as e:
            print("Download error:", e)
            continue
        if df is None or df.empty:
            continue
        for tk in batch:
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    if tk not in df.columns.get_level_values(0):
                        continue
                    x = df[tk].copy()
                else:
                    x = df.copy()
                x = x.dropna(subset=["Open", "High", "Low", "Close"])
                if x.empty:
                    continue
                x.index = x.index.tz_convert(IST) if x.index.tz else x.index.tz_localize("UTC").tz_convert(IST)
                out[tk.replace(".NS", "")] = x
            except Exception:
                continue
    return out


def sim_exit(side, sl, target, o, h, l, start, last):
    """Did SL or target already get hit from candle 'start' to 'last'? (SL checked first, like the backtest)"""
    for m in range(start, last + 1):
        if side == "SELL" and o[m] >= sl: return "SL"
        if side == "BUY" and o[m] <= sl: return "SL"
        if side == "SELL":
            if h[m] >= sl: return "SL"
            if l[m] <= target: return "TARGET"
        else:
            if l[m] <= sl: return "SL"
            if h[m] >= target: return "TARGET"
    return None


def analyze(sym, d, now, check_stale=True):
    """
    d = candles of ONE day (may include the candle still forming; it is ignored).
    Stage 1: 3-25 candle move starting at the 9:15 candle.
    Stage 2: pullback candle right after it, then breakout within the next 5 candles.
    SL = low (BUY) / high (SELL) of the breakout candle, known once that candle has closed.
    Returns None (no setup) or a dict with status:
      WAITING, BREAKOUT, CANCELLED, SKIPPED, STALE
    """
    d = d.between_time("09:15", "15:25")
    if len(d) < MIN_STREAK + 1 or d.index[0].strftime("%H:%M") != "09:15":
        return None
    nc = int(((d.index + pd.Timedelta(minutes=5)) <= now).sum())   # completed candles
    if nc < MIN_STREAK + 1:
        return None
    o, h, l, c = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    tm = d.index.strftime("%H:%M")
    gap5 = np.concatenate([[True], (d.index[1:] - d.index[:-1]) == pd.Timedelta(minutes=5)])
    col = np.where(c > o, 1, np.where(c < o, -1, 0))

    sc = col[0]
    if sc == 0:
        return None
    e = 0
    while (e + 1 < nc and gap5[e + 1] and col[e + 1] == sc and
           ((c[e + 1] > h[e]) if sc == 1 else (c[e + 1] < l[e]))):
        e += 1
    L = e + 1
    p = e + 1
    if not (MIN_STREAK <= L <= MAX_STREAK) or p >= nc or not gap5[p] or col[p] != -sc:
        return None

    side = "BUY" if sc == 1 else "SELL"
    level = min(l[p], l[e]) if side == "SELL" else max(h[p], h[e])

    r = dict(sym=sym, side=side, streak=L, pullback_time=tm[p], level=level,
             until=(d.index[p] + pd.Timedelta(minutes=5 * (PULLBACK_WINDOW + 1))).strftime("%H:%M"),
             status="WAITING")

    for k in range(p + 1, min(nc - 1, p + PULLBACK_WINDOW) + 1):     # completed candles only
        if not gap5[k]:
            break
        touched = (l[k] <= level) if side == "SELL" else (h[k] >= level)
        if not touched:
            continue
        entry = min(level, o[k]) if side == "SELL" else max(level, o[k])
        sl = h[k] if side == "SELL" else l[k]          # SL = extreme of the breakout candle
        risk = abs(sl - entry)
        risk_pct = risk / entry * 100
        if risk <= 0 or risk_pct < MIN_RISK_PCT or (MAX_RISK_PCT is not None and risk_pct > MAX_RISK_PCT):
            r["status"] = "SKIPPED"
            return r
        target = entry - RR * risk if side == "SELL" else entry + RR * risk
        r.update(entry=entry, sl=sl, target=target, risk_pct=risk_pct,
                 break_time=tm[k], close=c[k], status="BREAKOUT")
        if check_stale and sim_exit(side, sl, target, o, h, l, k + 1, len(d) - 1):
            r["status"] = "STALE"          # trade already finished by the time we noticed
        return r

    if nc - 1 >= p + PULLBACK_WINDOW:
        r["status"] = "CANCELLED"          # all 5 candles closed without a break
    return r


def fmt(r):
    icon = "🟢 BUY" if r["side"] == "BUY" else "🔴 SELL"
    what = "low" if r["side"] == "BUY" else "high"
    return (f"{icon} {r['sym']} | {r['streak']}-candle move | pullback {r['pullback_time']} | breakout candle {r['break_time']}\n"
            f"   Entry {r['entry']:.2f} | SL {r['sl']:.2f} ({what} of breakout candle) | Target {r['target']:.2f}\n"
            f"   Risk {r['risk_pct']:.2f}% (RR 1:{RR:g}) | candle closed at {r['close']:.2f}")


def fmt_ready(r):
    icon = "🟢 BUY" if r["side"] == "BUY" else "🔴 SELL"
    way = "above" if r["side"] == "BUY" else "below"
    what = "low" if r["side"] == "BUY" else "high"
    return (f"👀 SETUP READY {icon} {r['sym']} | {r['streak']}-candle move | trigger: price {way} {r['level']:.2f} | "
            f"SL = {what} of the breakout candle | watching till {r['until']}")


def run_test(symbols):
    now = datetime.now(IST)
    data = download([s + ".NS" for s in symbols])
    if not data:
        send("⚠️ Test: no data received from Yahoo."); return
    day = max(df.index[-1].date() for df in data.values())
    res = []
    for sym, df in data.items():
        r = analyze(sym, df[df.index.date == day], now, check_stale=False)
        if r:
            res.append(r)
    br = sorted([r for r in res if r["status"] == "BREAKOUT"], key=lambda r: r["break_time"])
    msg = f"✅ TEST RUN | date used: {day} | stocks scanned: {len(data)}\n"
    msg += (f"Setups with pullback candle: {len(res)} | Breakouts: {len(br)} | "
            f"Cancelled: {sum(r['status']=='CANCELLED' for r in res)} | "
            f"Still waiting: {sum(r['status']=='WAITING' for r in res)} | "
            f"Skipped (risk): {sum(r['status']=='SKIPPED' for r in res)}\n\n")
    msg += "\n".join(fmt(r) for r in br[:20]) if br else "No breakouts found for that day."
    send(msg)


def run_live(symbols):
    tickers = [s + ".NS" for s in symbols]
    if datetime.now(IST).time() > SCAN_END:
        print("Past scan window, exiting."); return
    while datetime.now(IST).time() < SCAN_START:
        time.sleep(15)
    send(f"🤖 Pullback-breakout bot started ({len(tickers)} stocks). Scanning every minute till {SCAN_END.strftime('%H:%M')}. "
         f"Alerts come when the breakout candle closes.")
    handled, ready_sent = set(), set()
    sent_count = 0
    first_scan = True
    while True:
        t0 = time.time()
        now = datetime.now(IST)
        if now.time() > SCAN_END:
            break
        try:
            data = download(tickers)
            today = now.date()
            if first_scan:
                first_scan = False
                if not any((df.index.date == today).any() for df in data.values()):
                    send("ℹ️ No market data for today (holiday or data not available). Bot stopping.")
                    return
            lines = []
            for sym, df in data.items():
                r = analyze(sym, df[df.index.date == today], now)
                if not r:
                    continue
                if r["status"] == "WAITING" and SEND_SETUP_READY and sym not in ready_sent:
                    ready_sent.add(sym)
                    lines.append(fmt_ready(r))
                elif r["status"] == "BREAKOUT" and sym not in handled:
                    handled.add(sym)
                    sent_count += 1
                    lines.append(fmt(r))
                elif r["status"] in ("STALE", "SKIPPED") and sym not in handled:
                    handled.add(sym)
                    print("Not sent:", sym, r["status"])
            if lines:
                send(f"📊 {now.strftime('%H:%M')} IST\n" + "\n".join(lines))
            print(now.strftime("%H:%M:%S"), "scan done, messages:", len(lines))
        except Exception as e:
            print("Scan error:", e)
        time.sleep(max(1, 60 - (time.time() - t0)))
    send(f"🏁 Scan window over. Breakout signals sent today: {sent_count}")


if __name__ == "__main__":
    syms = get_symbols()
    for e in EXTRA:
        if e not in syms:
            syms.append(e)
    if MODE == "test":
        run_test(syms)
    else:
        run_live(syms)
