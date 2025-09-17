"""
Stock Predictor Pro — v2 Lightweight (Streamlit Cloud friendly)
- Avoids heavy compiled packages (no statsmodels, no lightgbm)
- Includes Linear + GBM ensemble, fundamentals via FMP (optional), light backtest
- Defensive: handles missing data and shows helpful messages
"""

import streamlit as st
import pandas as pd
import numpy as np
import math, time
from datetime import datetime, timedelta
import requests
from sklearn.linear_model import LinearRegression
import yfinance as yf

st.set_page_config(page_title="Stock Predictor Pro v2 (Lightweight)", layout="wide", page_icon="📈")

# Utilities
@st.cache_data(ttl=60*60)
def fetch_price_data(ticker, period="3y", interval="1d"):
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data is None or data.empty:
            return None
        data = data[['Open','High','Low','Close','Volume']].dropna()
        return data
    except Exception as e:
        return None

def safe_get_json(url, params=None, retries=2):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=8)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(0.5*(2**i))
    return None

def compute_momentum(prices, window=21):
    if prices is None or len(prices) < window+1:
        return 0.0
    close = prices['Close'].dropna()
    logret = np.log(close/close.shift(1)).dropna()
    recent = logret.tail(window)
    med = recent.median()
    score = (med + 0.05)/0.10*100
    return float(max(0, min(100, score)))

def linear_forecast(close_series, days_ahead):
    if close_series is None or len(close_series) < 10:
        return None
    y = close_series.values.reshape(-1,1)
    X = np.arange(len(y)).reshape(-1,1)
    model = LinearRegression().fit(X,y)
    future_x = np.array([[len(y)+days_ahead-1]])
    return float(model.predict(future_x)[0,0])

def gbm_forecast(S0, logret_series, days_ahead):
    if S0 is None or logret_series is None or len(logret_series)==0:
        return None
    mu = float(np.median(logret_series))
    return float(S0 * math.exp(mu * days_ahead))

def ensemble_predict(prices_df, horizon_days):
    if prices_df is None or prices_df.empty:
        return None, {}
    close = prices_df['Close'].dropna()
    S0 = float(close.iloc[-1])
    logret = np.log(close/close.shift(1)).dropna()
    preds = {}
    preds['linear'] = linear_forecast(close.tail(365), horizon_days)
    preds['gbm'] = gbm_forecast(S0, logret.tail(252) if len(logret)>=252 else logret, horizon_days)
    valid = {k:v for k,v in preds.items() if v is not None and np.isfinite(v)}
    if not valid:
        return None, preds
    # simple equal-weight ensemble
    w = 1.0/len(valid)
    ensemble = sum(v*w for v in valid.values())
    breakdown = {'preds': valid, 'weights': {k:w for k in valid.keys()}}
    return float(ensemble), breakdown

def compute_confidence(preds_breakdown, prices_df, fundamentals_score=50.0):
    if preds_breakdown is None or prices_df is None:
        return 0.0
    preds = list(preds_breakdown.get('preds', {}).values())
    if not preds: 
        return 0.0
    meanp = np.mean(preds); stdp = np.std(preds)
    agreement = max(0.0, 1 - (stdp / (abs(meanp)+1e-9)))
    close = prices_df['Close'].dropna()
    vol = float(close.pct_change().rolling(21).std().iloc[-1] if len(close)>=22 else 0.0)
    vol_penalty = 1 / (1 + vol*10)
    conf = agreement * vol_penalty * (0.85 + 0.3*(fundamentals_score/100.0))  # gentle fundamentals boost
    return float(max(0.0, min(1.0, conf)))

# Streamlit UI
st.title("📈 Stock Predictor Pro — v2 Lightweight")
st.sidebar.header("Controls")
ticker = st.sidebar.text_input("Ticker (e.g., TCS.NS)", value="TCS.NS")
fmp_key = st.sidebar.text_input("FMP API Key (optional)", type="password")
horizon_choice = st.sidebar.selectbox("Horizon", ["Shortest (3-15 days)","Short (1-3 months)","Mid (3-6 months)","Long (1-3 years)"])
horizon_map = {"Shortest (3-15 days)":15,"Short (1-3 months)":63,"Mid (3-6 months)":180,"Long (1-3 years)":365}
horizon_days = horizon_map[horizon_choice]

st.markdown("Lightweight build: no ARIMA / heavy libs. Suitable for Streamlit Cloud.")
# Fetch data
with st.spinner("Fetching price data..."):
    prices = fetch_price_data(ticker, period="3y")

if prices is None:
    st.error("Price data not available. Check ticker (include .NS) and internet connectivity.")
    st.stop()

current_price = float(prices['Close'].iloc[-1])
prev_close = float(prices['Close'].iloc[-2]) if len(prices)>=2 else current_price
momentum_score = compute_momentum(prices)
fund_score = 50.0
# try to fetch fundamentals if key provided
if fmp_key:
    try:
        prof = safe_get_json(f"https://financialmodelingprep.com/api/v3/profile/{ticker.replace('.NS','')}?apikey={fmp_key}")
        if prof:
            prof = prof[0] if isinstance(prof, list) else prof
            roe = prof.get("returnOnEquity") or prof.get("roe") or 0
            pe = prof.get("pe") or prof.get("peRatio") or 0
            de = prof.get("debtToEquity") or prof.get("debtToEquityRatio") or 0
            # quick normalized score
            try:
                roe_s = max(0,min(30,float(roe)))/30.0
            except:
                roe_s = 0.5
            try:
                pe_s = max(0,min(50,50-float(pe)))/50.0
            except:
                pe_s = 0.5
            try:
                de_s = max(0,min(2,2-float(de)))/2.0
            except:
                de_s = 0.5
            fund_score = (roe_s*0.35 + pe_s*0.25 + de_s*0.10 + 0.30*0.5)*100
    except Exception:
        fund_score = 50.0

# predictions
model_target, breakdown = ensemble_predict(prices, horizon_days)
confidence = compute_confidence(breakdown, prices, fundamentals_score=fund_score)

# recommendation
def format_currency(x):
    try: return f"₹{x:,.2f}"
    except: return str(x)
if model_target is None:
    st.error("Model target unavailable for this ticker/horizon.")
    st.stop()

implied = (model_target/current_price - 1)*100.0
# simple recommendation
if confidence>=0.6 and fund_score>65 and implied>5:
    action = "Strong Buy"
elif implied>3 and fund_score>55 and confidence>0.5:
    action = "Buy"
elif implied<-3 and confidence>0.5:
    action = "Sell"
else:
    action = "Hold"

col1,col2,col3,col4 = st.columns([2,2,2,2])
col1.metric("Current Price", format_currency(current_price), delta=f"{(current_price-prev_close):+.2f}")
col2.metric("Model Target", format_currency(model_target), delta=f"{(model_target-current_price):+.2f}")
col3.metric("Implied Return", f"{implied:+.2f}%")
col4.metric("Confidence", f"{confidence:.2f}")

st.markdown(f"### Recommendation: **{action}**")
st.markdown(f"- Fundamentals score: **{fund_score:.1f}/100**  •  Momentum: **{momentum_score:.1f}/100**  •  Confidence: **{confidence:.2f}**")
st.markdown(f"- Suggested conservative buy: **{format_currency(min(current_price, model_target*0.95))}**  •  Suggested target: **{format_currency(model_target)}**")

st.markdown("#### Model breakdown (predictions & weights)")
st.write(breakdown)

st.markdown("#### Price chart (last 2 years)")
st.line_chart(prices['Close'].tail(730))

st.markdown("---")
st.markdown("**Quick backtest (light)**")
if st.button("Run quick backtest (sample)"):
    data = prices['Close'].dropna()
    lookback = 252
    results = []
    dates = data.index[lookback::14]
    for dt in dates:
        idx = data.index.get_loc(dt)
        train = data.iloc[max(0, idx-lookback):idx]
        if len(train)<60: continue
        S0 = float(data.iloc[idx-1])
        logret = np.log(train/train.shift(1)).dropna()
        for h in [15,63]:
            target_idx = idx-1 + h
            if target_idx>=len(data): continue
            actual = float(data.iloc[target_idx])
            gbm_p = gbm_forecast(S0, logret.tail(252) if len(logret)>=252 else logret, h)
            lin_p = linear_forecast(train.tail(252) if len(train)>=252 else train, h)
            preds = [p for p in (gbm_p, lin_p) if p is not None]
            if not preds: continue
            pred = sum(preds)/len(preds)
            ape = abs((actual-pred)/actual) if actual!=0 else np.nan
            dirc = (pred - S0)*(actual - S0) > 0
            results.append({"date":data.index[idx-1],"horizon":h,"pred":pred,"actual":actual,"ape":ape,"dir_correct":dirc})
    if not results:
        st.warning("Not enough data for backtest with these settings.")
    else:
        df = pd.DataFrame(results)
        summary = df.groupby('horizon').agg(mape=('ape','mean'), dir_acc=('dir_correct','mean'), count=('pred','count'))
        st.write("Backtest summary:")
        st.dataframe(summary)
        st.write(df.tail(50))

st.caption("Lightweight build — no ARIMA/LightGBM. Use Docker full build for maximum accuracy.")