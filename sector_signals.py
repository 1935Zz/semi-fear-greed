"""行业指数的目标权重、行情衍生值和收盘期权数据。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time
from io import BytesIO, StringIO
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

WEIGHTS = {
    "momentum": 18, "breadth": 18, "relative_strength": 18,
    "vxsmh": 18, "semi_options": 18, "leverage": 10,
}
MIN_COVERAGE = 60  # 四项行情信号齐全时为 64%
VX_RANK_WINDOW = 252
VX_MAX_SPAN = 265  # 最近 265 个交易日内至少有 252 个真实观测
RELATIVE_WINDOW = 60
VXSMH_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VXSMH_History.csv"
OCC_URL = "https://marketdata.theocc.com/volume-query"
# 实测日报和月报都要约 20 秒才开始返回，与文件大小无关
OCC_TIMEOUT = (10, 45)
OPTION_STOCKS = ("NVDA", "AMD", "AVGO", "MU", "INTC", "TSM", "MRVL", "QCOM")


def aggregate(scores: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """按当日实际覆盖的目标权重归一化。宏观分项永远不进入分子或分母。"""
    weights = pd.Series(WEIGHTS)
    components = scores[weights.index]
    coverage = components.notna().astype(int).dot(weights)
    total = components.mul(weights).sum(axis=1)
    return total / coverage.where(coverage >= MIN_COVERAGE), coverage


def relative_volume(volume: pd.DataFrame) -> pd.DataFrame:
    """各股成交量除以自身 20 日均量，最多计 5 倍。原始股数中 NVDA 和 INTC 约占一半，会主导广度。"""
    valid = volume.where(volume > 0)
    return (valid / valid.rolling(20, min_periods=10).mean()).clip(upper=5)


def volume_summation(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """按涨跌成交量比例调整的 McClellan 总和指数，平盘和无有效成交的股票不计入。"""
    change = close.diff()
    valid_volume = volume.where(volume > 0)
    up = valid_volume.where(change > 0).sum(axis=1)
    down = valid_volume.where(change < 0).sum(axis=1)
    total = (up + down).replace(0, np.nan)
    net = 1000 * (up - down) / total
    # 两个 EMA 从中性零点起算。无观测的交易日不更新 EMA，也不重复累加振荡值。
    observations = net.dropna()
    seeded = pd.Series(np.r_[0., observations.to_numpy()])
    fast = seeded.ewm(span=19, adjust=False).mean()
    slow = seeded.ewm(span=39, adjust=False).mean()
    osc = pd.Series((fast - slow).to_numpy()[1:], index=observations.index)
    return pd.DataFrame({
        "breadth_up": up / total, "breadth_down": down / total,
        "breadth_net": net, "breadth_oscillator": osc, "breadth": osc.cumsum(),
    }, index=close.index)


def relative_strength(sox: pd.Series, spy: pd.Series) -> pd.Series:
    """用截至前一日的 126 日 Beta，累加 60 日超额表现。"""
    r, market = sox.pct_change(fill_method=None), spy.pct_change(fill_method=None)
    var = market.rolling(126).var()
    beta = (r.rolling(126).cov(market) / var.where(var > 0)).shift(1)
    excess = r - beta * market
    return excess.rolling(RELATIVE_WINDOW).sum()


def read_vxsmh(source) -> pd.Series:
    df = pd.read_csv(source, usecols=["DATE", "CLOSE"])
    dates = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    close = pd.Series(pd.to_numeric(df["CLOSE"]).to_numpy(), index=dates, name="VXSMH")
    if close.empty or not np.isfinite(close).all() or (close <= 0).any() or not dates.is_unique or dates.isna().any():
        raise ValueError("VXSMH 日期或点位异常")
    return close.sort_index().rename_axis(None)


def save_vxsmh(file: Path, series: pd.Series) -> None:
    if series.empty:
        return
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp")
    series.rename("CLOSE").to_csv(tmp, index_label="DATE", date_format="%m/%d/%Y")
    tmp.replace(file)


def load_vxsmh(cache: Path, through: pd.Timestamp, *, seed: Path | None = None,
               sessions: pd.DatetimeIndex | None = None) -> pd.Series:
    """合并长期存档和缓存。中间有缺口时也请求完整日线，绝不丢弃较早的历史。"""
    prior = pd.Series(dtype=float, index=pd.DatetimeIndex([]), name="VXSMH")
    for file in (seed, cache):
        if file and file.exists():
            try:
                prior = read_vxsmh(file).combine_first(prior).sort_index()
            except (ValueError, OSError) as exc:
                if file == seed:
                    raise
                print(f"  ! VXSMH 缓存无效: {exc}")
    missing = prior.empty or prior.index[-1] < through
    if not missing and sessions is not None:
        expected = sessions[(sessions >= prior.index[0]) & (sessions <= through)]
        missing = not expected.isin(prior.index).all()
    if missing:
        try:
            resp = requests.get(VXSMH_URL, timeout=10)
            resp.raise_for_status()
            fresh = read_vxsmh(BytesIO(resp.content)).loc[:through]
            if fresh.empty:
                raise ValueError("无已收盘数据")
            prior = fresh.combine_first(prior).sort_index()
            save_vxsmh(cache, prior)
        except (requests.RequestException, OSError, ValueError) as exc:
            print(f"  ! VXSMH 更新失败，使用已有收盘数据: {exc}")
    if seed is not None:
        save_vxsmh(seed, prior)
    return prior.loc[:through]


def delta25_iv(chain: pd.DataFrame, spot: float, days: int, put: bool) -> float | None:
    """近似零持有成本的 Black-Scholes Delta。只在有效双边报价之间插值，不外推。"""
    if days <= 0 or spot <= 0 or not np.isfinite(spot):
        return None
    k, iv = chain["strike"], chain["impliedVolatility"]
    ok = ((k < spot) if put else (k > spot)) & (k > 0) & iv.between(.005, 5)
    ok &= (chain["bid"] > 0) & (chain["ask"] >= chain["bid"])
    k, iv = k[ok], iv[ok]
    vol = iv * sqrt(days / 365)
    d1 = np.log(spot / k) / vol + vol / 2
    call_delta = d1.map(lambda x: (1 + erf(x / sqrt(2))) / 2)
    delta = 1 - call_delta if put else call_delta
    points = pd.Series(iv.to_numpy(), index=delta).sort_index()
    lower, upper = points[points.index <= .25], points[points.index >= .25]
    if lower.empty or upper.empty or lower.index[-1] < .10 or upper.index[0] > .40:
        return None
    return float(np.interp(.25, points.index, points.values))


def read_occ(text: str) -> pd.DataFrame:
    """OCC 按客户、券商、做市商分别记录买卖双方，合计后除以 2 才是张数。带数字后缀的 FLEX 和调整合约不计。"""
    if not text.startswith("quantity"):
        raise ValueError(f"OCC 返回异常: {text[:60].strip()}")
    df = pd.read_csv(StringIO(text), index_col=False, usecols=["quantity", "underlying", "symbol", "porc", "actdate"])
    df = df[(df.symbol == df.underlying) & df.porc.isin(["P", "C"])]
    df = df.copy()
    df["quantity"] = pd.to_numeric(df.quantity, errors="raise")
    if df.empty or df.quantity.isna().any() or (df.quantity < 0).any() or (df.quantity % 1 != 0).any():
        raise ValueError("OCC 无有效成交量")
    df["date"] = pd.to_datetime(df.actdate, format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    out = df.pivot_table(index=["date", "underlying"], columns="porc", values="quantity", aggfunc="sum", fill_value=0)
    out = out.reindex(columns=["P", "C"], fill_value=0).div(2).round().astype(int)
    return out.set_axis(["put_volume", "call_volume"], axis=1).rename_axis(["date", "ticker"]).reset_index()


def fetch_occ(ticker: str, day: pd.Timestamp) -> pd.DataFrame:
    """按月报表，一次返回 day 所在月份截至 day 的每日成交量。"""
    params = dict(reportDate=day.strftime("%Y%m%d"), format="csv", volumeQueryType="O", symbolType="U",
                  symbol=ticker, reportType="M", productKind="ALL", porc="BOTH")
    resp = requests.get(OCC_URL, params=params, timeout=OCC_TIMEOUT)
    resp.raise_for_status()
    return read_occ(resp.text)


OCC_COLUMNS = ["date", "ticker", "put_volume", "call_volume"]


def _valid_occ(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[OCC_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame.date, errors="coerce").dt.strftime("%Y-%m-%d")
    cols = ["put_volume", "call_volume"]
    qty = frame[cols].apply(pd.to_numeric, errors="coerce")
    ok = (qty.ge(0) & qty.mod(1).eq(0)).all(axis=1) & (qty.sum(axis=1) > 0)
    frame[cols] = qty
    return frame[ok & frame.date.notna() & frame.ticker.isin(OPTION_STOCKS)].astype(
        {"put_volume": "int64", "call_volume": "int64"})


def save_occ(path: Path, log: pd.DataFrame) -> None:
    """追加已校验的缺失记录，不能用空响应、部分月份或较短的历史覆盖已存档数据。"""
    if log.empty:
        return
    if path.exists():
        log = pd.concat([pd.read_csv(path), log], ignore_index=True)
    log = _valid_occ(log).drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"])
    if not log.empty:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        log.to_csv(tmp, index=False)
        tmp.replace(path)


def load_putcall(seed: Path, cache: Path, through: pd.Timestamp, *,
                 sessions: pd.DatetimeIndex | None = None, full_scan: bool = True) -> pd.DataFrame:
    """按交易日查漏，按标的和月份补齐。盘中增量刷新只检查最近 10 个交易日。"""
    parts = []
    for file in (seed, cache):
        if file.exists():
            try:
                parts.append(_valid_occ(pd.read_csv(file)))
            except (ValueError, KeyError, OSError) as exc:
                if file == seed:
                    raise
                print(f"  ! OCC 缓存无效: {exc}")
    log = (pd.concat(parts).drop_duplicates(["date", "ticker"]) if parts
           else pd.DataFrame(columns=OCC_COLUMNS))
    since = (through - pd.DateOffset(months=23)).replace(day=1)
    if sessions is None:
        import pandas_market_calendars as mcal
        sessions = mcal.get_calendar("NYSE").valid_days(since, through, tz=None)
    days = sessions[(sessions >= since) & (sessions <= through)]
    if not full_scan:
        days = days[-10:]
    wanted = pd.Series(days, index=days.to_period("M")).groupby(level=0).max()
    jobs = []
    for ticker in OPTION_STOCKS:
        have = pd.to_datetime(log.loc[log.ticker == ticker, "date"])
        gaps = days[~days.isin(have)]
        jobs.extend((ticker, wanted.loc[month]) for month in gaps.to_period("M").unique())
    jobs.sort(key=lambda x: x[1], reverse=True)
    pause = cache.with_name("occ_retry_after.txt")
    if jobs and pause.exists():
        try:
            if float(pause.read_text()) > time.time():
                print("  ! OCC 暂缓请求，沿用已保存记录")
                jobs = []
        except ValueError:
            pass

    stopped = Event()
    # 请求总时长受限，避免行情刷新持续等待上游；已发出的请求各自仍有超时。
    deadline = time.monotonic() + (90 if full_scan else 25)

    def get(job):
        ticker, day = job
        for attempt in range(3):
            if stopped.is_set() or time.monotonic() >= deadline:
                return None
            try:
                result = _valid_occ(fetch_occ(ticker, day))
                dates = pd.to_datetime(result.date)
                result = result[(result.ticker == ticker) & dates.isin(days)
                                & (dates.dt.to_period("M") == day.to_period("M"))]
                return result if not result.empty else None
            except (requests.RequestException, ValueError, KeyError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                # 被拒绝或等满读超时都说明上游暂不可用，整批停下，稍后再试
                if status in (403, 429) or isinstance(exc, requests.ReadTimeout):
                    stopped.set()
                transient = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or (
                    status is not None and 500 <= status < 600)
                if transient and attempt < 2 and not stopped.is_set():
                    time.sleep(2 ** attempt)
                    continue
                print(f"  ! OCC {ticker} {day:%Y-%m} 更新失败: {exc}")
                return None

    if jobs:
        cache.parent.mkdir(exist_ok=True, parents=True)
        # 限制单次补数工作量，优先补最新月份，后续轮次再处理剩余缺口。
        with ThreadPoolExecutor(max_workers=2) as pool:
            fetched = [x for x in pool.map(get, jobs[:24]) if x is not None]
        if stopped.is_set():
            pause.write_text(str(time.time() + 1800))
        if fetched:
            log = pd.concat([log, *fetched]).drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"])
            save_occ(cache, log)
    log = log[log.date <= through.strftime("%Y-%m-%d")].reset_index(drop=True)
    expected = len(days) * len(OPTION_STOCKS)
    missing = expected - int(log.date.isin(days.strftime("%Y-%m-%d")).sum())
    if missing:
        print(f"  ! OCC 截至 {through:%Y-%m-%d} 仍缺 {missing} 个标的日，后续继续补齐")
    return log


def putcall_ratios(log: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.DataFrame]:
    """全部股票的 5 日看跌张数合计除以看涨张数合计，以及各股自己的比值。任一股票缺日则当日合计无效，不填充。"""
    log = log[log.ticker.isin(OPTION_STOCKS)].drop_duplicates(["date", "ticker"], keep="last")
    sums = {}
    for col in ("put_volume", "call_volume"):
        table = log.pivot(index="date", columns="ticker", values=col).astype(float)
        table.index = pd.to_datetime(table.index)
        sums[col] = table.reindex(index=dates, columns=list(OPTION_STOCKS)).rolling(5).sum()
    puts, calls = sums["put_volume"], sums["call_volume"]
    pooled = puts.sum(axis=1, skipna=False) / calls.sum(axis=1, skipna=False).replace(0, np.nan)
    return pooled, puts / calls.where(calls > 0)
