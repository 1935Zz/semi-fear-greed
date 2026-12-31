"""生成个股相对强度页。网站复用 CI 行情，本地也可独立运行。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import semi_fgi as fgi
from stocks import STOCKS, TICKERS

BENCHMARKS = {
    "^SOX": ("SOX", "费城半导体"),
    "^GSPC": ("SPX", "标普 500"),
    "^IXIC": ("IXIC", "纳斯达克综合"),
    "^NDX": ("NDX", "纳斯达克 100"),
}
TEMPLATE = Path(__file__).with_name("template_relative_strength.html")
BETA_WINDOW = 126


def lagged_beta(returns: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """交易日 t 只用 t-126 至 t-1 的完整成对收益，基准不动时不估计 Beta。"""
    variance = benchmark.rolling(BETA_WINDOW).var()
    covariance = returns.rolling(BETA_WINDOW).cov(benchmark)
    return covariance.div(variance.where(variance > 1e-14), axis=0).shift(1)


def build_data(df: pd.DataFrame, market: dict) -> dict:
    """以真实 SOX 交易日为共同日历，缺失价格不向前填充。"""
    columns = [*BENCHMARKS, *TICKERS]
    prices = fgi.trading_rows(df)["Close"].reindex(columns=columns)
    prices = prices.where(np.isfinite(prices) & (prices > 0))
    if len(prices) < 2:
        raise ValueError("至少需要两个 SOX 交易日")
    last = str(prices.index[-1].date())
    returns = prices.pct_change(fill_method=None)
    betas = {}
    for bench in BENCHMARKS:
        frame = lagged_beta(returns[TICKERS], returns[bench])
        betas[bench] = {ticker: [round(float(x), 8) if np.isfinite(x) else None for x in series]
                        for ticker, series in frame.items()}
    return {
        "betaWindow": BETA_WINDOW,
        "betas": betas,
        "dates": prices.index.strftime("%Y-%m-%d").tolist(),
        "stocks": [{"symbol": sym, "name": name, "sector": sector} for sym, name, sector in STOCKS],
        "benchmarks": [{"symbol": sym, "code": code, "name": name}
                       for sym, (code, name) in BENCHMARKS.items()],
        "prices": {key: [None if pd.isna(p) else round(float(p), 6) for p in prices[key]]
                   for key in columns},
        "intraday": market.get("date") == last and market.get("state") == "open",
    }


def write_page(data: dict, out: Path = fgi.OUT, *, online: bool = False) -> Path:
    out.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload.replace("<", r"\u003c"))
    if online:
        page = page.replace('href="semi_fgi.html"', 'href="./"').replace(
            "本地快照不自动更新。", "随网站定期更新，刷新页面可查看新数据。")
    path = out / "relative_strength.html"
    path.write_text(page, encoding="utf-8")
    return path


def main() -> None:
    df = fgi.download([*TICKERS, *BENCHMARKS], f"{fgi.HISTORY_YEARS}y")
    data = build_data(df, fgi.market_status())
    print(f"{data['dates'][-1]} · {len(TICKERS)} 只股票 · {len(BENCHMARKS)} 个基准")
    print(write_page(data))


if __name__ == "__main__":
    main()
