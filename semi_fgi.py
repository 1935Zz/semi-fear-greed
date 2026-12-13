"""美股半导体恐慌贪婪指数 (Semiconductor Fear & Greed Index)

参照 CNN Fear & Greed Index 的编制思路并针对半导体行业特征优化（v3）：
- 8 个分项拆分为「半导体内部情绪（4 项）」与「宏观与跨资产情绪（4 项）」双子指数；
- 每个分项按过去 504 个交易日做滚动分位数打分（0–100），消除波动率/信用利差等偏态指标的分布失真与极端值回声；
- 另计算情绪拐点状态、成分股抱团/结构分化度、多周期与独立事件回测，以及期权权利金 P/C、平值 IV 与偏度。

用法:
    .venv/bin/python semi_fgi.py               # 计算并生成 output/ 下的 HTML、JSON、CSV
    .venv/bin/python semi_fgi.py --no-options  # 跳过期权快照
    .venv/bin/python semi_fgi.py --no-cnn      # 不抓取 CNN 指数做对比
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DATA = ROOT / "data"                      # 需要长期保存、提交到仓库的数据
CACHE = ROOT / "cache" / "prices.pkl"     # 当天的行情缓存，不提交
STOCKS_CACHE = ROOT / "cache_stocks" / "stocks.json"
PUTCALL_LOG = DATA / "putcall_log.csv"
TEMPLATE = ROOT / "template.html"
ET = "America/New_York"

# 半导体成分股：SOXX / SMH / 费城半导体指数的主要成分，加上中小盘设备、材料、模拟芯片公司，
# 让新高新低和成交量广度的统计更稳。已退市（如并入 SWKS 的 QRVO）保留历史，不再计入当前活跃家数
CONSTITUENTS = [
    "NVDA", "AVGO", "AMD", "TSM", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC",
    "INTC", "ADI", "MRVL", "NXPI", "MCHP", "ON", "MPWR", "ASML", "TER", "ENTG",
    "SWKS", "QRVO", "ARM", "GFS", "COHR", "MKSI", "LSCC", "ALAB", "CRDO", "SNPS",
    "CDNS", "AMKR", "RMBS", "SLAB", "SYNA", "CRUS", "DIOD", "FORM", "ONTO", "NVMI",
    "UCTT", "ICHR", "CAMT", "MTSI", "SMTC", "POWI", "SITM", "ALGM", "ACLS", "AOSL",
    "VSH", "STM", "UMC", "ASX",
]
MARKET = ["^SOX", "SPY", "IEF", "HYG", "^VXN", "^VIX", "^VIX3M", "SOXL", "SOXS"]
OPTION_TICKERS = ["SMH", "SOXX", "SOXL"]

Z_WINDOW = 504      # 标准化回看窗口：约两年（504 个交易日）
Z_MIN = 252         # 至少一年数据才开始打分
HISTORY_YEARS = 8
HL_WINDOW = 60      # 股价强度看 60 个交易日（约一个季度）的新高新低

SEMI_KEYS = ["momentum", "strength", "breadth", "leverage"]
MACRO_KEYS = ["options", "volatility", "safe_haven", "junk_bond"]

CNN_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
CNN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/129.0 Safari/537.36",
    "Referer": "https://www.cnn.com/",
    "Origin": "https://www.cnn.com",
    "Accept": "application/json",
}

# CNN 的分档：0-24 极度恐慌，25-44 恐慌，45-55 中性，56-75 贪婪，76-100 极度贪婪
RATINGS = [(25, "extreme_fear"), (45, "fear"), (56, "neutral"), (76, "greed"), (101, "extreme_greed")]


def rating(score: float | None) -> str | None:
    if score is None or not np.isfinite(score):
        return None
    for upper, name in RATINGS:
        if score < upper:
            return name
    return "extreme_greed"


# ---------------------------------------------------------------- 数据获取

def download(tickers: list[str], period: str, attempts: int = 3) -> pd.DataFrame:
    """下载行情。Yahoo 被频繁请求时会让一批代码返回空数据，缺的代码分批重试，重试时放慢、不并发。"""
    yf.set_tz_cache_location(str(OUT / ".yf_cache"))

    def missing_in(df):
        close = df["Close"]
        return [t for t in tickers if t not in close or close[t].notna().sum() == 0]

    df = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
    missing = missing_in(df)
    for i in range(1, attempts):
        if not missing:
            break
        time.sleep(3 * i)
        extra = yf.download(missing, period=period, auto_adjust=True, progress=False, threads=False)
        df = df.drop(columns=missing, level=1, errors="ignore").join(extra, how="outer")
        missing = missing_in(df)
    if "^SOX" in missing:
        raise RuntimeError("费城半导体指数 ^SOX 下载失败，请稍后重试")
    if missing:
        print(f"  ! 重试 {attempts} 次后仍无数据: {', '.join(missing)}")
    return df


LAST_LOAD: dict = {}   # 最近一次 load_prices 的情况，供 ci.py 判断要不要保存缓存
LAST_DF: pd.DataFrame | None = None   # 最近一次 run() 用的行情，供 ci.py 取个股最新价


def load_prices(tickers: list[str]) -> pd.DataFrame:
    """每个交易日第一次运行时下载全部历史并缓存，之后只下载最近 10 天覆盖上去。

    每天重下一次全量，是因为复权价格会随分红、拆股整体调整，不能一直在旧数据后面追加。
    全量下载缺了代码时，沿用上一份缓存里的数据；行情指标有缺或缺得太多时不写缓存，下次运行重新下载。
    """
    today = pd.Timestamp.now(tz=ET).date()
    cached = None
    if CACHE.exists():
        try:
            cached = pickle.loads(CACHE.read_bytes())
        except Exception:
            cached = None
    if (cached and cached.get("built") == today and cached.get("years") == HISTORY_YEARS
            and set(tickers) <= set(cached.get("tickers", []))):
        old = cached["df"]
        # 已退市的（比如 2026-10 并入 Skyworks 的 QRVO）保留历史，但不再请求
        cutoff = pd.Timestamp(today) - pd.Timedelta(days=15)
        active = [t for t in tickers if t in old["Close"] and (old["Close"][t].last_valid_index() or cutoff) > cutoff]
        print(f"  使用今天的历史缓存，只下载最近 10 天（{len(active)} 个代码）")
        recent = download(active, "10d")
        LAST_LOAD.clear(); LAST_LOAD.update(full=False, complete=True)
        return recent.combine_first(old).sort_index()

    print("  下载全部历史行情")
    df = download(tickers, f"{HISTORY_YEARS}y")
    close = df["Close"]
    missing = [t for t in tickers if t not in close or close[t].notna().sum() == 0]
    if missing and cached:
        old = cached["df"]
        keep = [t for t in missing if t in old["Close"] and old["Close"][t].notna().any()]
        if keep:
            cols = [c for c in old.columns if c[1] in keep]
            df = df.drop(columns=keep, level=1, errors="ignore").join(old[cols], how="outer").sort_index()
            print(f"  沿用 {cached.get('built')} 的缓存数据: {', '.join(keep)}")
            missing = [t for t in missing if t not in keep]
    complete = not any(t in MARKET for t in missing) and len(missing) <= 3
    if complete:
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps({"built": today, "years": HISTORY_YEARS, "tickers": tickers, "df": df}))
    else:
        print(f"  ! 数据不完整（缺 {', '.join(missing)}），不写缓存，下次运行重新下载")
    LAST_LOAD.clear(); LAST_LOAD.update(full=True, complete=complete)
    return df


def market_status(now: pd.Timestamp | None = None) -> dict:
    """按纽交所日历判断当前交易状态：open 盘中，pre 盘前，closed 收盘后或休市。"""
    import pandas_market_calendars as mcal

    now = now or pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(ET).date()
    sched = mcal.get_calendar("NYSE").schedule(start_date=today, end_date=today)
    if sched.empty:
        return {"state": "closed", "trading_day": False, "date": str(today)}
    open_, close = sched.iloc[0]["market_open"], sched.iloc[0]["market_close"]
    state = "pre" if now < open_ else "open" if now <= close else "closed"
    return {"state": state, "trading_day": True, "date": str(today),
            "open": open_.isoformat(), "close": close.isoformat()}


def close_time_iso(date_str: str) -> str | None:
    """返回指定交易日纽交所的真实收盘时刻（ISO 格式），用于非盘中时准确显示收盘时间。"""
    try:
        import pandas_market_calendars as mcal
        sched = mcal.get_calendar("NYSE").schedule(start_date=date_str, end_date=date_str)
        if not sched.empty:
            return sched.iloc[0]["market_close"].isoformat()
    except Exception:
        pass
    return None


def fetch_cnn() -> dict | None:
    try:
        r = requests.get(CNN_URL, headers=CNN_HEADERS, timeout=20)
        r.raise_for_status()
        d = r.json()
    except Exception as e:
        print(f"  ! CNN 指数获取失败（不影响计算）: {e}")
        return None
    fg = d.get("fear_and_greed", {})
    hist = d.get("fear_and_greed_historical", {}).get("data", [])
    keys = {
        "market_momentum_sp500": "动能", "stock_price_strength": "股价强度",
        "stock_price_breadth": "股价广度", "put_call_options": "看跌/看涨期权",
        "market_volatility_vix": "波动率", "junk_bond_demand": "垃圾债需求",
        "safe_haven_demand": "避险需求",
    }
    comps = [{"name": n, "score": round(d[k]["score"], 1), "rating": d[k]["rating"].replace(" ", "_")}
             for k, n in keys.items() if k in d and "score" in d[k]]
    return {
        "score": round(fg.get("score", float("nan")), 1),
        "rating": (fg.get("rating") or "").replace(" ", "_"),
        "timestamp": fg.get("timestamp"),
        "prev": {k: round(fg[f"previous_{k}"], 1) for k in ("close", "1_week", "1_month", "1_year")
                 if f"previous_{k}" in fg},
        "components": comps,
        "history": {
            datetime.fromtimestamp(p["x"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d"): round(p["y"], 1)
            for p in hist
        },
    }


def _option_mid(df: pd.DataFrame) -> pd.Series:
    bid = df["bid"].fillna(0)
    ask = df["ask"].fillna(0)
    mid = (bid + ask) / 2
    valid = (bid > 0) & (ask > 0) & (ask >= bid)
    return mid.where(valid, df["lastPrice"].fillna(0))


def _nearest_iv(df: pd.DataFrame, target_strike: float) -> float | None:
    if df is None or df.empty:
        return None
    iv = df["impliedVolatility"]
    valid = df[iv.notna() & (iv > 0.005) & (iv < 5.0)]
    if valid.empty:
        return None
    active = valid[(valid["openInterest"].fillna(0) > 0) | (valid["volume"].fillna(0) > 0)]
    pool = active if not active.empty else valid
    idx = (pool["strike"] - target_strike).abs().idxmin()
    return float(pool.loc[idx, "impliedVolatility"])


def fetch_putcall(max_expiries: int = 6) -> dict:
    """当前期权链快照：张数与权利金 Put/Call、约 30 天到期平值 IV 及 5% 偏度 Skew。
    Yahoo 不提供历史，所以暂不计分，持续记录到 putcall_log.csv 以便满一年后纳入。
    """
    out = {}
    today = pd.Timestamp.now(tz=ET).normalize().tz_localize(None)
    for t in OPTION_TICKERS:
        try:
            tk = yf.Ticker(t)
            exps = list(tk.options or [])
            if not exps:
                continue
            spot = None
            try:
                spot = float(tk.fast_info["lastPrice"])
            except Exception:
                h = tk.history(period="5d")["Close"].dropna()
                if not h.empty:
                    spot = float(h.iloc[-1])

            pv = cv = poi = coi = pp = cp = 0.0
            chains = {}
            for exp in exps[:max_expiries]:
                ch = tk.option_chain(exp)
                chains[exp] = ch
                pvol = ch.puts["volume"].fillna(0)
                cvol = ch.calls["volume"].fillna(0)
                pv += pvol.sum()
                cv += cvol.sum()
                poi += ch.puts["openInterest"].fillna(0).sum()
                coi += ch.calls["openInterest"].fillna(0).sum()
                pp += (pvol * _option_mid(ch.puts) * 100.0).sum()
                cp += (cvol * _option_mid(ch.calls) * 100.0).sum()

            # 找最接近 30 DTE（且 >= 14 天）的到期日计算平值 IV 与 5% OTM 偏度
            atm_iv = iv_skew = None
            if spot and np.isfinite(spot) and spot > 0:
                dtes = [(e, (pd.Timestamp(e) - today).days) for e in exps]
                e30 = min([x for x in dtes if x[1] >= 14] or dtes, key=lambda x: abs(x[1] - 30))[0]
                ch30 = chains.get(e30) or tk.option_chain(e30)
                c_atm = _nearest_iv(ch30.calls, spot)
                p_atm = _nearest_iv(ch30.puts, spot)
                ivs = [v for v in (c_atm, p_atm) if v is not None]
                if ivs:
                    atm_iv = round(float(np.mean(ivs)), 4)
                p_otm = _nearest_iv(ch30.puts, spot * 0.95)
                c_otm = _nearest_iv(ch30.calls, spot * 1.05)
                if p_otm is not None and c_otm is not None:
                    iv_skew = round(float(p_otm - c_otm), 4)

            out[t] = {
                "put_volume": int(pv), "call_volume": int(cv),
                "volume_ratio": round(pv / cv, 3) if cv else None,
                "put_oi": int(poi), "call_oi": int(coi),
                "oi_ratio": round(poi / coi, 3) if coi else None,
                "put_premium": int(round(pp)), "call_premium": int(round(cp)),
                "premium_ratio": round(pp / cp, 3) if cp else None,
                "atm_iv": atm_iv,
                "iv_skew": iv_skew,
            }
        except Exception as e:
            print(f"  ! {t} 期权数据获取失败: {e}")
    return out


# ---------------------------------------------------------------- 指标计算

def pct_rank_score(raw: pd.Series, direction: int, window: int = Z_WINDOW, min_periods: int = Z_MIN) -> pd.Series:
    """滚动经验分位数打分（0–100）。
    相比 z-score + 正态分布映射，能消除波动率、期限结构、信用利差等高度偏态指标的上下不对称，
    也避免单次极端暴跌拉大标准差后污染未来两年的打分尺度。
    """
    arr = raw.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        v = arr[i]
        if not np.isfinite(v):
            continue
        w = arr[max(0, i - window + 1):i + 1]
        w = w[np.isfinite(w)]
        if len(w) < min_periods:
            continue
        p = (np.sum(w < v) + 0.5 * np.sum(w == v)) / len(w) * 100.0
        out[i] = p if direction == 1 else (100.0 - p)
    return pd.Series(out, index=raw.index)


def compute(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    close = df["Close"].ffill(limit=3)
    high = df["High"].ffill(limit=3)
    low = df["Low"].ffill(limit=3)
    volume = df["Volume"]
    sox = close["^SOX"]
    spy = close["SPY"]
    ret20 = close / close.shift(20) - 1

    stocks = [t for t in CONSTITUENTS if t in close and close[t].notna().sum() > 0]
    px = close[stocks]

    # 当前仍在交易的活跃成分股（近 15 天有行情；已并购退市的如 QRVO 保留历史但不计入当前活跃数）
    last_dt = close.index[-1]
    cutoff = last_dt - pd.Timedelta(days=15)
    active_stocks = [t for t in stocks if (close[t].last_valid_index() or cutoff) > cutoff]

    # 股价强度：创 60 日新高的家数减去创新低的家数，占有效家数的比例，取 5 日均值
    hi = px.rolling(HL_WINDOW, min_periods=int(HL_WINDOW * 0.8)).max()
    lo = px.rolling(HL_WINDOW, min_periods=int(HL_WINDOW * 0.8)).min()
    has_range = hi.notna() & px.notna()
    new_hi = ((px >= hi) & has_range).sum(axis=1)
    new_lo = ((px <= lo) & has_range).sum(axis=1)
    net_hl = ((new_hi - new_lo) / has_range.sum(axis=1).replace(0, np.nan)).rolling(5).mean()

    # 股价广度（v3 升级）：先按每只股票自身 20 日均量归一化（上限 5 倍），再算上涨相对成交量减下跌相对成交量。
    # 避免按原始股数相加时 NVDA + INTC 两只股就占去近一半权重的问题，让 54 只成分股公平参与
    chg = px.diff()
    vol = volume[stocks]
    rel_vol = (vol / vol.rolling(20, min_periods=10).mean().replace(0, np.nan)).clip(upper=5.0)
    net_rel_vol = ((rel_vol * (chg > 0)).sum(axis=1) - (rel_vol * (chg < 0)).sum(axis=1)) / rel_vol.sum(axis=1).replace(0, np.nan)
    breadth = net_rel_vol.rolling(10).mean()

    # 板块结构分化（等权中位数 vs SOX 20 日涨幅差，5 日均值）与站上 50 日均线家数占比
    stock_ret20 = px / px.shift(20) - 1
    eq_ret20 = stock_ret20.median(axis=1)
    dispersion = (eq_ret20 - ret20["^SOX"]).rolling(5).mean()
    ma50 = px.rolling(50, min_periods=40).mean()
    has_ma50 = ma50.notna() & px.notna()
    above_ma50 = ((px > ma50) & has_ma50).sum(axis=1) / has_ma50.sum(axis=1).replace(0, np.nan)

    # Yahoo 的 VXN 盘中不更新、偶有缺失：缺失日按 VIX 当天相对上一个 VXN 有值日的涨跌推算
    vix = df["Close"]["^VIX"].ffill()
    if "^VXN" in df["Close"]:
        vxn = df["Close"]["^VXN"]
        est = vxn.ffill() * vix / vix.where(vxn.notna()).ffill()
        vol_idx = vxn.fillna(est)
    else:
        vol_idx = vix

    # 期权情绪：VIX 与 3 个月 VIX 之比
    term = close["^VIX"] / close["^VIX3M"]

    hyg_ief = np.log(close["HYG"] / close["IEF"])

    # 杠杆资金（v3 升级）：结合「SOXL/SOXS 成交额比（5 日 EWM，权重 55%）」与「日内资金流向 CLV（10 日 EWM，权重 45%）」。
    # 纯看成交额比在暴跌日会被散户抄底/止损平仓 SOXL 放量拉高，加入收盘位置流向后能区分放量追涨与放量砸盘
    dollar = (close[["SOXL", "SOXS"]] * volume[["SOXL", "SOXS"]]).replace(0, np.nan)
    lev_ratio = np.log(dollar["SOXL"] / dollar["SOXS"]).ewm(span=5, adjust=False).mean()
    clv_l = ((close["SOXL"] - low["SOXL"]) - (high["SOXL"] - close["SOXL"])) / (high["SOXL"] - low["SOXL"]).replace(0, np.nan)
    clv_s = ((close["SOXS"] - low["SOXS"]) - (high["SOXS"] - close["SOXS"])) / (high["SOXS"] - low["SOXS"]).replace(0, np.nan)
    tot_ldv = (dollar["SOXL"] + dollar["SOXS"]).replace(0, np.nan)
    lev_cmf = ((dollar["SOXL"] * clv_l - dollar["SOXS"] * clv_s) / tot_ldv).ewm(span=10, adjust=False).mean()
    lev_score = 0.55 * pct_rank_score(lev_ratio, 1) + 0.45 * pct_rank_score(lev_cmf, 1)

    # 8 个分项拆为两组：半导体内部情绪（4 项）+ 宏观与跨资产情绪（4 项）
    specs = [
        dict(key="momentum", group="semi", name="板块动能", cnn="Market Momentum",
             raw=sox / sox.rolling(125).mean() - 1, direction=1, fmt="pct",
             label="费城半导体指数 SOX 相对 125 日均线",
             desc="SOX 高于 125 日均线越多，趋势追涨情绪越强。对应 CNN 的 S&P 500 相对 125 日均线。"),
        dict(key="strength", group="semi", name="股价强度", cnn="Stock Price Strength",
             raw=net_hl, direction=1, fmt="pp_share",
             label="创 60 日新高的家数减创新低的家数（5 日均值）",
             desc="按占有效成分股的比例计。54 只样本下 52 周口径常连续多日不动，改看一个季度。"),
        dict(key="breadth", group="semi", name="股价广度", cnn="Stock Price Breadth",
             raw=breadth, direction=1, fmt="pp_share",
             label="个股相对放量涨跌差（10 日均值）",
             desc="每只股票先按自身 20 日均量归一化再统计多空成交强弱，避免被 NVDA、INTC 等高股数成交标的绑架。"),
        dict(key="leverage", group="semi", name="杠杆资金", cnn="（半导体特有）",
             raw=lev_ratio, raw_sub=lev_cmf, score_override=lev_score, direction=1, fmt="x",
             label="SOXL / SOXS 成交额比（结合日内资金流向）",
             desc="55% 看 SOXL/SOXS 成交额比（5 日 EWM），45% 看日内收盘资金流向（10 日 EWM），修正暴跌日放量割肉/抄底导致的虚高。"),
        dict(key="options", group="macro", name="期权情绪", cnn="Put/Call Options",
             raw=term, direction=-1, fmt="ratio",
             label="VIX 与 3 个月 VIX 之比",
             desc="比值高于 1 叫倒挂，说明市场愿为近期保护付更高溢价，是恐慌信号。待半导体 ETF 期权日志满一年后可升级为行业口径。"),
        dict(key="volatility", group="macro", name="波动率", cnn="Market Volatility",
             raw=vol_idx / vol_idx.rolling(50).mean() - 1, direction=-1, fmt="pct",
             label="纳指波动率 VXN 相对 50 日均线",
             desc="VXN 中半导体权重高，高于均线代表恐慌。改用滚动分位数打分后，不再因历史单次暴跌拉伸标准差而长期钝化。"),
        dict(key="safe_haven", group="macro", name="避险需求", cnn="Safe Haven Demand",
             raw=ret20["^SOX"] - ret20["IEF"], direction=1, fmt="pp",
             label="SOX 与中期美债 IEF 的 20 日涨幅差",
             desc="资金从半导体流向 7–10 年美债时为恐慌。改用中期美债 IEF 替代超长久期 TLT，减轻通胀加息周期利率冲击造成的失真。"),
        dict(key="junk_bond", group="macro", name="垃圾债需求", cnn="Junk Bond Demand",
             raw=hyg_ief - hyg_ief.rolling(50).mean(), direction=1, fmt="pct",
             label="高收益债 HYG 与中期美债 IEF 比价，相对 50 日均值",
             desc="信用风险偏好，反映宏观层面的风险胃口。高收益债相对国债走强代表利差收窄、偏贪婪。"),
    ]

    raws = pd.DataFrame({s["key"]: s["raw"] for s in specs})
    scores = pd.DataFrame({
        s["key"]: s["score_override"] if "score_override" in s else pct_rank_score(s["raw"], s["direction"])
        for s in specs
    })
    semi_ok = scores[SEMI_KEYS].notna().sum(axis=1) >= 3
    macro_ok = scores[MACRO_KEYS].notna().sum(axis=1) >= 3
    enough = scores[SEMI_KEYS + MACRO_KEYS].notna().sum(axis=1) >= 6

    scores["semi_index"] = scores[SEMI_KEYS].mean(axis=1, skipna=True).where(semi_ok)
    scores["macro_index"] = scores[MACRO_KEYS].mean(axis=1, skipna=True).where(macro_ok)
    scores["index"] = scores[SEMI_KEYS + MACRO_KEYS].mean(axis=1, skipna=True).where(enough)
    scores["sox"] = sox
    scores = scores[scores["index"].notna()]

    extra = {
        "spy": spy.loc[scores.index],
        "eq_ret20": eq_ret20.loc[scores.index],
        "sox_ret20": ret20["^SOX"].loc[scores.index],
        "dispersion": dispersion.loc[scores.index],
        "above_ma50": above_ma50.loc[scores.index],
        "lev_cmf": lev_cmf.loc[scores.index],
        "active_stocks": active_stocks,
    }
    print(f"  成分股 {len(active_stocks)} 只活跃（历史池 {len(stocks)} 只），指数有效区间 {scores.index[0].date()} ~ {scores.index[-1].date()}")
    return raws.loc[scores.index], scores, specs, extra


def _horizon_metrics(sox: pd.Series, spy: pd.Series, indices: list[int], horizon: int) -> dict:
    rets, mdds, exs = [], [], []
    n = len(sox)
    sox_v = sox.to_numpy(dtype=float)
    spy_v = spy.to_numpy(dtype=float)
    for i in indices:
        if i + horizon < n and np.isfinite(sox_v[i]) and sox_v[i] > 0:
            fut = sox_v[i + 1:i + horizon + 1]
            if not np.isfinite(fut[-1]):
                continue
            r = fut[-1] / sox_v[i] - 1.0
            rets.append(r)
            mdds.append(float(np.nanmin(fut)) / sox_v[i] - 1.0)
            if np.isfinite(spy_v[i]) and np.isfinite(spy_v[i + horizon]) and spy_v[i] > 0:
                exs.append(r - (spy_v[i + horizon] / spy_v[i] - 1.0))
    if not rets:
        return {"days": 0, "mean": None, "median": None, "win_rate": None,
                "avg_mdd": None, "dd10_prob": None, "excess_spy": None}
    arr = np.array(rets)
    mdd_arr = np.array(mdds)
    return {
        "days": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "win_rate": round(float((arr > 0).mean()), 3),
        "avg_mdd": round(float(mdd_arr.mean()), 4),
        "dd10_prob": round(float((mdd_arr < -0.10).mean()), 3),
        "excess_spy": round(float(np.mean(exs)), 4) if exs else None,
    }


def forward_returns(scores: pd.DataFrame, spy: pd.Series, horizons: tuple[int, ...] = (21, 63, 126)) -> dict[str, list[dict]]:
    """按指数分档统计 SOX 之后 1 个月 / 3 个月 / 6 个月的收益、胜率、最大回撤与相对 SPY 超额收益。"""
    zone = scores["index"].map(rating).to_numpy()
    sox = scores["sox"]
    out = {}
    for h in horizons:
        rows = []
        for _, name in RATINGS:
            idxs = [i for i, z in enumerate(zone) if z == name]
            rows.append({"rating": name, **_horizon_metrics(sox, spy, idxs, h)})
        out[str(h)] = rows
    return out


def event_returns(scores: pd.DataFrame, spy: pd.Series, cooldown: int = 20) -> list[dict]:
    """独立拐点事件回测（同类事件冷却期 20 个交易日，避免每日重叠样本放大统计噪音）。"""
    idx = scores["index"]
    sox = scores["sox"]
    defs = [
        ("enter_ef", "跌破 25（进入极度恐慌）", "首次进入极度恐慌区，观察左侧承压与季度修复",
         (idx < 25) & (idx.shift(1) >= 25)),
        ("recover_ef", "重回 25 上方（恐慌拐头）", "从极度恐慌区拐头站上 25，情绪由恶化转修复",
         (idx >= 25) & (idx.shift(1) < 25)),
        ("enter_eg", "突破 76（进入极度贪婪）", "情绪进入极度贪婪区，检验动量加速还是见顶",
         (idx >= 76) & (idx.shift(1) < 76)),
        ("cool_eg", "高位回落跌破 65（贪婪退潮）", "近 20 日曾达极度贪婪后跌破 65，动量降温",
         (idx < 65) & (idx.shift(1) >= 65) & (idx.rolling(20).max() >= 76)),
    ]
    rows = []
    for key, name, desc, cond in defs:
        flags = cond.fillna(False).to_numpy()
        picks = []
        last_i = -999
        for i, flag in enumerate(flags):
            if flag and (i - last_i) >= cooldown:
                picks.append(i)
                last_i = i
        rows.append({
            "key": key, "name": name, "desc": desc, "count": len(picks),
            "h21": _horizon_metrics(sox, spy, picks, 21),
            "h63": _horizon_metrics(sox, spy, picks, 63),
        })
    return rows


def build_diagnostics(scores: pd.DataFrame, extra: dict) -> dict:
    """生成情绪拐点状态、板块结构抱团度、宏观与行业内外背离三组深度诊断。"""
    idx = scores["index"]
    semi = scores["semi_index"]
    macro = scores["macro_index"]
    sox = scores["sox"]

    cur = float(idx.iloc[-1])
    prev5 = float(idx.iloc[-6]) if len(idx) >= 6 else cur
    delta5 = round(cur - prev5, 1)
    max20 = float(idx.tail(20).max())
    min20 = float(idx.tail(20).min())

    # 1. 情绪拐点与趋势
    if cur < 25:
        if delta5 >= 5:
            t_state, t_tone, t_desc = "恐慌修复", "pos", f"仍处极度恐慌区，但较 5 日前回升 {delta5:+.1f} 点，呈现见底拐头特征。"
        elif delta5 <= -5:
            t_state, t_tone, t_desc = "恐慌加深", "neg", f"处于极度恐慌且 5 日续降 {delta5:+.1f} 点，短线仍有惯性承压风险。"
        else:
            t_state, t_tone, t_desc = "低位钝化", "neg", f"停留在极度恐慌区（近 20 日低点 {min20:.0f}），等待情绪回升确认。"
    elif cur < 45 and min20 < 25 and delta5 >= 4:
        t_state, t_tone, t_desc = "走出极恐", "pos", f"从极度恐慌（20 日低点 {min20:.0f}）向上修复，近 5 日变化 {delta5:+.1f} 点。"
    elif cur >= 76:
        if delta5 >= 0:
            t_state, t_tone, t_desc = "主升加速", "pos", f"进入极度贪婪区且 5 日上行 {delta5:+.1f} 点；历史显示半导体高位往往伴随短线动量延续。"
        else:
            t_state, t_tone, t_desc = "高位走平", "neu", f"处于极度贪婪区但 5 日微回 {delta5:+.1f} 点，留意高位动量衰减。"
    elif max20 >= 76 and cur < 68 and (max20 - cur) >= 8:
        t_state, t_tone, t_desc = "高位退潮", "neg", f"近 20 日高点 {max20:.0f} 回落至 {cur:.0f}，高情绪动量正在降温。"
    elif delta5 >= 6:
        t_state, t_tone, t_desc = "情绪回暖", "pos", f"近 5 个交易日回升 {delta5:+.1f} 点，买盘情绪改善。"
    elif delta5 <= -6:
        t_state, t_tone, t_desc = "情绪降温", "neg", f"近 5 个交易日回落 {delta5:+.1f} 点，风险偏好收缩。"
    else:
        t_state, t_tone, t_desc = "中性震荡", "neu", f"近 5 个交易日变化 {delta5:+.1f} 点，情绪平稳拉锯。"

    # 顶背离检测：SOX 仍在 60 日高点 3% 以内，但情绪指数已从 20 日高点回落 >= 12 点
    sox_hi60 = float(sox.tail(60).max())
    bear_div = (float(sox.iloc[-1]) >= sox_hi60 * 0.97) and ((max20 - cur) >= 12) and (max20 >= 65)
    if bear_div:
        t_desc += f" 另监测到价量顶背离：SOX 接近 60 日新高，但情绪已自 {max20:.0f} 回落 {max20 - cur:.0f} 点。"

    # 2. 内外情绪背离（半导体内部 vs 宏观环境）
    semi_v = round(float(semi.iloc[-1]), 1) if pd.notna(semi.iloc[-1]) else None
    macro_v = round(float(macro.iloc[-1]), 1) if pd.notna(macro.iloc[-1]) else None
    gap = round(semi_v - macro_v, 1) if semi_v is not None and macro_v is not None else None
    if gap is not None and gap >= 12 and macro_v < 45:
        d_state, d_tone = "宏观拖累", "pos"
        d_desc = f"宏观分（{macro_v:.0f}）明显低于行业内部分（{semi_v:.0f}），更像大盘波动引发的外部错杀。"
    elif gap is not None and gap <= -12 and semi_v < 45:
        d_state, d_tone = "行业偏弱", "neg"
        d_desc = f"行业内部分（{semi_v:.0f}）明显弱于宏观分（{macro_v:.0f}），说明抛压主要来自半导体板块自身。"
    elif gap is not None and gap >= 12 and semi_v >= 65:
        d_state, d_tone = "行业领涨", "pos"
        d_desc = f"半导体内部（{semi_v:.0f}）显著强于宏观环境（{macro_v:.0f}），资金明显向板块集中。"
    else:
        d_state, d_tone = "内外同步", "neu"
        d_desc = f"行业内部（{semi_v:.0f}）与宏观环境（{macro_v:.0f}）基本一致，情绪由共振主导。" if gap is not None else "数据不足。"

    # 3. 板块结构分化（等权中位数 vs SOX 20 日收益）
    disp_v = float(extra["dispersion"].iloc[-1]) if pd.notna(extra["dispersion"].iloc[-1]) else None
    sox20 = float(extra["sox_ret20"].iloc[-1]) if pd.notna(extra["sox_ret20"].iloc[-1]) else None
    eq20 = float(extra["eq_ret20"].iloc[-1]) if pd.notna(extra["eq_ret20"].iloc[-1]) else None
    ma50_pct = float(extra["above_ma50"].iloc[-1]) if pd.notna(extra["above_ma50"].iloc[-1]) else None
    if disp_v is not None and sox20 is not None:
        if sox20 >= 0 and disp_v <= -0.025:
            s_state, s_tone = "缩圈抱团", "neg"
            s_desc = f"SOX 近 20 日上涨，但成分股中位数跑输 {abs(disp_v) * 100:.1f} 个百分点，主要靠权重龙头撑指数。"
        elif sox20 >= 0 and disp_v >= 0.015:
            s_state, s_tone = "全面普涨", "pos"
            s_desc = f"成分股中位数跑赢 SOX {disp_v * 100:.1f} 个百分点，中小盘设备/模拟股同步走强，参与度健康。"
        elif sox20 < 0 and disp_v <= -0.025:
            s_state, s_tone = "泥沙俱下", "neg"
            s_desc = f"板块下跌且成分股中位数跌幅深于 SOX {abs(disp_v) * 100:.1f} 个百分点，中小票抛压更重。"
        elif sox20 < 0 and disp_v >= 0.02:
            s_state, s_tone = "相对抗跌", "pos"
            s_desc = f"板块回调但成分股中位数跑赢 SOX {disp_v * 100:.1f} 个百分点，非权重股跌幅相对受控。"
        else:
            s_state, s_tone = "结构均衡", "neu"
            s_desc = "成分股中位数与市值加权 SOX 走势接近，大小盘分化不大。"
    else:
        s_state, s_tone, s_desc = "—", "neu", "数据不足。"

    return {
        "trend": {
            "state": t_state, "tone": t_tone, "desc": t_desc,
            "delta_5d": delta5, "max_20d": round(max20, 1), "min_20d": round(min20, 1),
            "bear_divergence": bool(bear_div),
        },
        "divergence": {
            "state": d_state, "tone": d_tone, "desc": d_desc,
            "semi": semi_v, "macro": macro_v, "gap": gap,
        },
        "structure": {
            "state": s_state, "tone": s_tone, "desc": s_desc,
            "dispersion": round(disp_v, 4) if disp_v is not None else None,
            "sox_ret20": round(sox20, 4) if sox20 is not None else None,
            "eq_ret20": round(eq20, 4) if eq20 is not None else None,
            "above_ma50": round(ma50_pct, 4) if ma50_pct is not None else None,
        },
    }


def local_revisions() -> dict | None:
    """本地存在 cache_stocks/stocks.json 时，顺便提取精简版行业 EPS 盈利预期修正供主页展示。"""
    if not STOCKS_CACHE.exists():
        return None
    try:
        d = json.loads(STOCKS_CACHE.read_text(encoding="utf-8"))
        rev = d.get("revisions")
        if not rev:
            return None
        return {
            "period": rev.get("period"),
            "breadth30": rev.get("breadth30"), "breadth7": rev.get("breadth7"),
            "up30": rev.get("up30"), "down30": rev.get("down30"),
            "up7": rev.get("up7"), "down7": rev.get("down7"),
            "net_up": rev.get("net_up"), "net_down": rev.get("net_down"), "net_flat": rev.get("net_flat"),
            "weighted": rev.get("weighted"), "median": rev.get("median"),
            "labels": rev.get("labels"), "n": rev.get("n"),
            "updated": d.get("fundamentals_updated"),
        }
    except Exception:
        return None


# ---------------------------------------------------------------- 输出

def value_ago(s: pd.Series, days: int) -> float | None:
    target = s.index[-1] - pd.Timedelta(days=days)
    past = s[s.index <= target]
    return round(float(past.iloc[-1]), 1) if len(past) else None


def last_putcall() -> tuple[dict, str | None]:
    """不抓期权时，沿用日志里最近一次的快照。"""
    if not PUTCALL_LOG.exists():
        return {}, None
    log = pd.read_csv(PUTCALL_LOG)
    if log.empty:
        return {}, None
    date = log["date"].max()
    rows = log[log["date"] == date]
    snap = {r.pop("ticker"): {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "date"}
            for r in rows.to_dict("records")}
    return snap, date


def build_payload(raws, scores, specs, extra, cnn, putcall, putcall_date, market) -> dict:
    idx = scores["index"]
    semi = scores["semi_index"]
    macro = scores["macro_index"]
    last = scores.index[-1]
    comps = []
    year = scores.index >= last - pd.Timedelta(days=365)
    for s in specs:
        k = s["key"]
        raw_sub = s.get("raw_sub")
        sub_val = None
        if raw_sub is not None:
            sub_s = raw_sub.loc[scores.index]
            if pd.notna(sub_s.iloc[-1]):
                sub_val = round(float(sub_s.iloc[-1]), 4)
        comps.append({
            "key": k, "group": s["group"], "name": s["name"], "cnn": s["cnn"],
            "label": s["label"], "desc": s["desc"], "fmt": s["fmt"], "direction": s["direction"],
            "raw": round(float(raws[k].iloc[-1]), 5) if pd.notna(raws[k].iloc[-1]) else None,
            "raw_sub": sub_val,
            "score": round(float(scores[k].iloc[-1]), 1) if pd.notna(scores[k].iloc[-1]) else None,
            "rating": rating(scores[k].iloc[-1]),
            "week_ago": value_ago(scores[k].dropna(), 7),
            "spark": [None if pd.isna(v) else round(float(v), 1) for v in scores[k][year]],
        })
    score = round(float(idx.iloc[-1]), 1)
    semi_score = round(float(semi.iloc[-1]), 1) if pd.notna(semi.iloc[-1]) else None
    macro_score = round(float(macro.iloc[-1]), 1) if pd.notna(macro.iloc[-1]) else None
    as_of = last.strftime("%Y-%m-%d")
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "as_of": as_of,
        "as_of_close": close_time_iso(as_of),
        "score": score,
        "rating": rating(score),
        "semi_index": semi_score,
        "semi_rating": rating(semi_score),
        "macro_index": macro_score,
        "macro_rating": rating(macro_score),
        "prev": {
            "close": round(float(idx.iloc[-2]), 1),
            "1_week": value_ago(idx, 7),
            "1_month": value_ago(idx, 30),
            "1_year": value_ago(idx, 365),
        },
        "sox_last": round(float(scores["sox"].iloc[-1]), 2),
        "sox_chg": round(float(scores["sox"].iloc[-1] / scores["sox"].iloc[-2] - 1), 4),
        "diagnostics": build_diagnostics(scores, extra),
        "components": comps,
        "history": {
            "dates": [d.strftime("%Y-%m-%d") for d in scores.index],
            "index": [round(float(v), 1) for v in idx],
            "semi": [None if pd.isna(v) else round(float(v), 1) for v in semi],
            "macro": [None if pd.isna(v) else round(float(v), 1) for v in macro],
            "sox": [round(float(v), 2) for v in scores["sox"]],
        },
        "forward": forward_returns(scores, extra["spy"]),
        "events": event_returns(scores, extra["spy"]),
        "revisions": local_revisions(),
        "cnn": cnn,
        "putcall": putcall,
        "putcall_date": putcall_date,
        "market": market,
        # 网页读取最新数据与个股盈利预期的地址（只在 GitHub Actions 里设置，本地运行时为空）
        "live_url": os.environ.get("LIVE_URL"),
        "stocks_url": os.environ.get("STOCKS_URL"),
        "params": {
            "z_window": Z_WINDOW,
            "constituents": CONSTITUENTS,
            "active_constituents": extra["active_stocks"],
        },
    }


def write_outputs(payload: dict, scores: pd.DataFrame, raws: pd.DataFrame) -> Path:
    OUT.mkdir(exist_ok=True)
    (OUT / "semi_fgi.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    table = scores.round(2).join(raws.add_prefix("raw_").round(5))
    table.index.name = "date"
    table.to_csv(OUT / "semi_fgi_history.csv")

    if payload["putcall"] and payload["putcall_date"] == payload["as_of"]:
        DATA.mkdir(exist_ok=True)
        log = PUTCALL_LOG
        rows = [{"date": payload["as_of"], "ticker": t, **v} for t, v in payload["putcall"].items()]
        new = pd.DataFrame(rows)
        if log.exists():
            old = pd.read_csv(log)
            old = old[~((old["date"] == payload["as_of"]) & old["ticker"].isin(new["ticker"]))]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(log, index=False)

    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    path = OUT / "semi_fgi.html"
    path.write_text(html, encoding="utf-8")
    return path


RATING_CN = {"extreme_fear": "极度恐慌", "fear": "恐慌", "neutral": "中性",
             "greed": "贪婪", "extreme_greed": "极度贪婪"}


def run(options: bool = True, cnn: bool = True) -> dict:
    OUT.mkdir(exist_ok=True)
    market = market_status()
    print("下载行情 …")
    global LAST_DF
    df = LAST_DF = load_prices(MARKET + CONSTITUENTS)
    print("计算分项 …")
    raws, scores, specs, extra = compute(df)
    cnn_data = fetch_cnn() if cnn else None
    as_of = scores.index[-1].strftime("%Y-%m-%d")
    if options:
        putcall, putcall_date = fetch_putcall(), as_of
    else:
        putcall, putcall_date = last_putcall()
    payload = build_payload(raws, scores, specs, extra, cnn_data, putcall, putcall_date, market)
    path = write_outputs(payload, scores, raws)

    print(f"\n半导体恐慌贪婪指数  {payload['as_of']}:  {payload['score']:.1f}  "
          f"{RATING_CN[payload['rating']]}  "
          f"（行业内部 {payload['semi_index']} · 宏观环境 {payload['macro_index']}）")
    diag = payload["diagnostics"]
    print(f"  拐点: {diag['trend']['state']} ({diag['trend']['delta_5d']:+.1f}/5d)  "
          f"结构: {diag['structure']['state']}  内外: {diag['divergence']['state']}")
    p = payload["prev"]
    print(f"  前收 {p['close']}  一周前 {p['1_week']}  一月前 {p['1_month']}  一年前 {p['1_year']}")
    for c in payload["components"]:
        print(f"  [{c['group']:<5}] {c['name']:<6} {c['score'] if c['score'] is not None else '-':>5}  "
              f"{RATING_CN.get(c['rating'], '-')}")
    if cnn_data:
        print(f"  CNN 大盘指数 {cnn_data['score']:.1f} {RATING_CN.get(cnn_data['rating'], cnn_data['rating'])}")
    print(f"\n已生成 {path}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="美股半导体恐慌贪婪指数")
    ap.add_argument("--no-options", action="store_true", help="跳过期权快照，沿用最近一次")
    ap.add_argument("--no-cnn", action="store_true", help="不抓取 CNN 指数做对比")
    args = ap.parse_args()
    run(options=not args.no_options, cnn=not args.no_cnn)


if __name__ == "__main__":
    main()
