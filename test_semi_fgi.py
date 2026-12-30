"""离线验证 v4 的时点、权重、数据缺失与回测口径。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests

import ci
import sector_signals as sector
import semi_fgi as m


class SectorSignalsTest(unittest.TestCase):
    def test_weights_and_no_macro_substitution(self):
        self.assertEqual(sum(sector.WEIGHTS.values()), 100)
        scores = pd.DataFrame(0., index=range(4), columns=m.SEMI_KEYS + m.MACRO_KEYS)
        scores[m.MACRO_KEYS] = 100
        scores["leverage"] = 100
        scores.loc[1:, "semi_options"] = np.nan
        scores.loc[2:, "vxsmh"] = np.nan
        scores.loc[3, "momentum"] = np.nan
        index, coverage = sector.aggregate(scores)
        self.assertEqual(coverage.tolist(), [100, 82, 64, 46])
        np.testing.assert_allclose(index[:3], [10, 1000 / 82, 1000 / 64])
        self.assertTrue(pd.isna(index[3]))

    def test_lagged_beta(self):
        market = pd.Series(np.sin(np.arange(220)) * .01)
        industry = market * 2
        industry.iloc[-1] += .05
        relative = sector.relative_strength((1+industry).cumprod(), (1+market).cumprod())
        self.assertEqual(relative.first_valid_index(), 126 + 60)
        self.assertAlmostEqual(relative.iloc[-2], 0)
        self.assertAlmostEqual(relative.iloc[-1], .05)

    def test_ratio_adjusted_volume_summation(self):
        close = pd.DataFrame({"A": [10, 11, 11, 10], "B": [10, 9, 9, 11], "C": [8]*4})
        volume = pd.DataFrame({"A": [30]*4, "B": [10]*4, "C": [1000]*4})
        out = sector.volume_summation(close, volume)
        # 首日、全平日无有效值。+500 对应 50 - 25；下一有效日 -500 对应 -5 - (-1.25)。
        np.testing.assert_allclose(out.breadth_net, [np.nan,500,np.nan,-500])
        np.testing.assert_allclose(out.breadth_oscillator, [np.nan,25,np.nan,-3.75])
        np.testing.assert_allclose(out.breadth, [np.nan,25,np.nan,21.25])
        pd.testing.assert_frame_equal(sector.volume_summation(close, volume*100), out)

    def test_large_volume_stock_does_not_dominate_breadth(self):
        rng = np.random.default_rng(3)
        close = pd.DataFrame(100 + rng.normal(0, 1, (60, 3)).cumsum(axis=0), columns=list("ABC"))
        volume = pd.DataFrame(rng.uniform(80, 120, (60, 3)), columns=list("ABC"))
        volume.loc[40, "B"] = 1e6
        base = sector.relative_volume(volume)
        self.assertTrue(base.iloc[:9].isna().all().all())
        self.assertEqual(base.loc[40, "B"], 5)
        big = volume.assign(A=volume.A * 1000)
        pd.testing.assert_frame_equal(sector.volume_summation(close, sector.relative_volume(big)),
                                      sector.volume_summation(close, base))

    def test_vxsmh_cache_round_trip(self):
        raw = b"DATE,CLOSE\n12/24/2026,43.05\n12/28/2026,45.58\n"
        with tempfile.TemporaryDirectory() as d, patch.object(sector.requests, "get") as get:
            get.return_value = Mock(content=raw)
            file = Path(d) / "vxsmh.csv"
            a = sector.load_vxsmh(file, pd.Timestamp("2026-12-24"))
            self.assertEqual(a.tolist(), [43.05])
            get.side_effect = requests.Timeout("test")
            b = sector.load_vxsmh(file, pd.Timestamp("2026-12-24"))
            self.assertEqual(get.call_count, 1)
            pd.testing.assert_series_equal(a, b)
            c = sector.load_vxsmh(file, pd.Timestamp("2026-12-28"))
            pd.testing.assert_series_equal(a, c)

    def test_delta_interpolation_requires_quotes(self):
        chain = pd.DataFrame({"strike": [92, 94, 106, 108], "impliedVolatility": .35,
                              "bid": 1., "ask": 1.1})
        for put in [True, False]:
            self.assertAlmostEqual(sector.delta25_iv(chain, 100, 30, put), .35)
        chain["bid"] = 0
        self.assertIsNone(sector.delta25_iv(chain, 100, 30, False))

    def test_legacy_snapshot_and_same_day_update(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "PUTCALL_LOG", Path(d) / "log.csv"):
            m.PUTCALL_LOG.write_text("date,ticker,put_volume,call_volume,iv_skew\n2026-12-28,SMH,1,3,.04\n")
            with patch.object(m, "fetch_putcall", return_value={"SMH": {"iv_skew_25d": .02}}) as fetch:
                log, snap, date, updated = m.prepare_options("2026-12-24", False)
                self.assertFalse(updated)
                self.assertFalse(snap)
                fetch.assert_not_called()
                log, snap, date, updated = m.prepare_options("2026-12-28", True)
                self.assertTrue(updated)
                self.assertEqual(len(log), 1)
                self.assertEqual(snap["SMH"]["iv_skew_25d"], .02)

    def test_occ_report(self):
        text = ("quantity,underlying,symbol,actype,porc,exchange,actdate\n"
                "10,NVDA,NVDA,C,P,CBOE,12/24/2026,\n30,NVDA,NVDA,M,P,AMEX,12/24/2026,\n"
                "80,NVDA,NVDA,C,C,CBOE,12/24/2026,\n999,NVDA,2NVDA,C,P,CBOE,12/24/2026,\n"
                "6,NVDA,NVDA,C,C,CBOE,12/28/2026,\n")
        out = sector.read_occ(text)
        self.assertEqual(out.values.tolist(), [["2026-12-24", "NVDA", 20, 40], ["2026-12-28", "NVDA", 0, 3]])
        with self.assertRaises(ValueError):
            sector.read_occ("Report date cannot be prior to  2 years")

    def test_putcall_backfill_and_failure(self):
        day = pd.Timestamp("2026-12-28")
        def fake(ticker, date):
            if ticker == "AMD":
                raise requests.Timeout("test")
            return pd.DataFrame([dict(date=str(date.date()), ticker=ticker, put_volume=1, call_volume=2)])
        sessions = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-28"])
        with tempfile.TemporaryDirectory() as d, patch.object(sector, "fetch_occ", side_effect=fake) as get, patch("time.sleep"):
            seed, cache = Path(d) / "seed.csv", Path(d) / "c" / "cache.csv"
            pd.DataFrame([dict(date="2026-11-27", ticker=t, put_volume=3, call_volume=4)
                          for t in sector.OPTION_STOCKS]).to_csv(seed, index=False)
            log = sector.load_putcall(seed, cache, day, sessions=sessions)
            # 11 月和 12 月各一次。AMD 失败时保留旧数据
            self.assertEqual(get.call_count, 2 * len(sector.OPTION_STOCKS) + 4)
            self.assertEqual(log[log.ticker == "AMD"].date.tolist(), ["2026-11-27"])
            self.assertEqual(log[log.ticker == "NVDA"].date.max(), "2026-12-28")
            get.reset_mock()
            sector.load_putcall(seed, cache, day, sessions=sessions)
            self.assertEqual({c.args[0] for c in get.call_args_list}, {"AMD"})

    def test_occ_interior_gap_and_partial_month(self):
        dates = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
        seed_data = pd.DataFrame([dict(date=str(day.date()), ticker=t, put_volume=10, call_volume=8)
                                  for t in sector.OPTION_STOCKS for day in dates])
        gap = (seed_data.ticker == "MU") & seed_data.date.isin(["2026-12-21", "2026-12-23"])
        report = seed_data[seed_data.ticker == "MU"].copy()
        report.loc[report.date == "2026-12-24", "put_volume"] = 999
        report.loc[report.date == "2026-12-23", "put_volume"] = -1
        with tempfile.TemporaryDirectory() as d, patch.object(sector, "fetch_occ", return_value=report) as get:
            seed, cache = Path(d)/"seed.csv", Path(d)/"cache.csv"
            seed_data[~gap].to_csv(seed, index=False)
            out = sector.load_putcall(seed, cache, dates[-1], sessions=dates)
            get.assert_called_once_with("MU", dates[-1])
            self.assertEqual(len(out), len(seed_data)-1)
            self.assertTrue((out.put_volume == 10).all())
            self.assertIn("2026-12-21", out.loc[out.ticker == "MU", "date"].values)

    def test_occ_forbidden_cools_down(self):
        day = pd.Timestamp("2026-12-28")
        resp = requests.Response()
        resp.status_code = 403
        with tempfile.TemporaryDirectory() as d, patch.object(sector, "fetch_occ",
                side_effect=requests.HTTPError(response=resp)) as get:
            seed, cache = Path(d)/"seed.csv", Path(d)/"cache.csv"
            for _ in range(2):
                out = sector.load_putcall(seed, cache, day, sessions=pd.DatetimeIndex([day]))
                self.assertTrue(out.empty)
            self.assertLessEqual(get.call_count, 2)
            self.assertTrue((cache.parent / "occ_retry_after.txt").exists())

    def test_occ_read_timeout_cools_down_and_keeps_data(self):
        self.assertGreaterEqual(sector.OCC_TIMEOUT[1], 40)  # OCC 正常响应约 20 秒
        day = pd.Timestamp("2026-12-28")
        with tempfile.TemporaryDirectory() as d, patch.object(sector, "fetch_occ",
                side_effect=requests.ReadTimeout("test")) as get:
            seed, cache = Path(d)/"seed.csv", Path(d)/"cache.csv"
            pd.DataFrame([dict(date="2026-12-24", ticker="MU", put_volume=3, call_volume=4)]).to_csv(seed, index=False)
            for _ in range(2):
                out = sector.load_putcall(seed, cache, day, sessions=pd.DatetimeIndex([day]))
                self.assertEqual(out.date.tolist(), ["2026-12-24"])
            self.assertLessEqual(get.call_count, 2)  # 不原地重试，暂缓期内也不再请求
            self.assertTrue((cache.parent / "occ_retry_after.txt").exists())

    def test_occ_saved_without_yahoo(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "OUT", Path(d)), \
             patch.object(m, "PUTCALL_OCC", Path(d)/"occ.csv"):
            frame = pd.DataFrame([dict(date="2026-12-28", ticker="MU", put_volume=2, call_volume=4)])
            m.write_outputs({}, pd.DataFrame(), pd.DataFrame(), option_log=None, stock_pc=frame)
            sector.save_occ(m.PUTCALL_OCC, frame.iloc[:0])
            self.assertEqual(pd.read_csv(m.PUTCALL_OCC).to_dict("records"), frame.to_dict("records"))

    def test_vx_rank_gap_span_and_no_filling(self):
        values = pd.Series(np.arange(300, dtype=float))
        before = m.vx_rank(values)
        self.assertEqual(before.first_valid_index(), 251)
        values.iloc[263] = np.nan
        result = m.vx_rank(values)
        self.assertTrue(pd.isna(result.iloc[263]))
        self.assertEqual(result.iloc[264], before.iloc[264])
        values.iloc[240:254] = np.nan
        self.assertTrue(pd.isna(m.vx_rank(values).iloc[-1]))

    def test_vx_seed_repairs_interior_gap(self):
        with tempfile.TemporaryDirectory() as d, patch.object(sector.requests, "get") as get:
            seed, cache = Path(d)/"history.csv", Path(d)/"cache.csv"
            seed.write_text("DATE,CLOSE\n12/23/2026,44\n12/28/2026,45\n")
            get.return_value = Mock(content=b"DATE,CLOSE\n12/24/2026,43\n12/29/2026,22\n")
            dates = pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"])
            v = sector.load_vxsmh(cache, dates[-1], seed=seed, sessions=dates)
            self.assertEqual(v.tolist(), [44,43,45])
            self.assertEqual(sector.read_vxsmh(seed).tolist(), v.tolist())
            get.assert_called_once()

    def test_putcall_ratio_needs_five_days(self):
        dates = pd.bdate_range("2026-12-01", periods=7)
        log = pd.DataFrame([dict(date=str(x.date()), ticker=t, put_volume=i+1, call_volume=10)
                            for i, x in enumerate(dates) for t in sector.OPTION_STOCKS if not (t == "AMD" and i == 6)])
        log.loc[log.ticker == "NVDA", ["put_volume", "call_volume"]] *= 100
        log.loc[log.ticker == "NVDA", "put_volume"] *= 2
        pooled, out = sector.putcall_ratios(log, dates)
        self.assertEqual(pooled.first_valid_index(), dates[4])
        others = len(sector.OPTION_STOCKS) - 1
        self.assertAlmostEqual(pooled.iloc[4], 15 * (200 + others) / (50 * (100 + others)))
        self.assertTrue(np.isnan(pooled.iloc[-1]))
        self.assertEqual(out.NVDA.first_valid_index(), dates[4])
        self.assertAlmostEqual(out.NVDA.iloc[4], 30 / 50)
        self.assertTrue(np.isnan(out.AMD.iloc[-1]))

    def test_calendar(self):
        frame = pd.DataFrame({("Close", "^SOX"): [20, 21, 22, np.nan],
                              ("Close", "^VIX"): [1, 2, 3, 4]},
                             index=pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"]))
        self.assertEqual(m.trading_rows(frame).index.day.tolist(), [25, 27])

    def test_mdd_and_event_windows(self):
        prices = pd.Series([100., 150., 110.])
        self.assertEqual(m._horizon_metrics(prices, prices, [0], 2)["avg_mdd"], -.2667)
        scores = pd.DataFrame({"index": np.where(np.arange(130) % 21 == 1, 10, 50), "sox": 100.})
        events = m.event_returns(scores, scores.sox)
        self.assertEqual(events[0]["h21"]["days"], 6)
        self.assertEqual(events[0]["h63"]["days"], 2)


class PublicationTest(unittest.TestCase):
    def test_official_once_and_refresh_guard(self):
        market = {"state":"closed","trading_day":True,"date":"2026-12-29","close":"2026-12-29T21:00:00Z"}
        payload = dict(as_of=market["date"], market=market, generated_at="2026-12-29T21:15:30Z",
                       score=24.2, rating="extreme_fear", version=4, sox_last=9500, coverage=100,
                       fresh_weight=82, carried_weight=18,
                       components=[dict(key="semi_options", score=45., weight=18, effective_weight=18,
                                        source_date="2026-12-28")])
        with tempfile.TemporaryDirectory() as d, patch.object(m, "PUBLISHED", Path(d)/"official.csv"):
            for changes in [dict(as_of="2026-12-28"), dict(generated_at="2026-12-29T21:05Z"),
                            dict(market={**market,"state":"open"})]:
                with self.assertRaises(ValueError):
                    m.record_close({**payload, **changes})
            self.assertFalse(m.PUBLISHED.exists())
            self.assertEqual(ci.decide(pd.Timestamp("2026-12-29T21:05Z"),True), "refresh")
            self.assertEqual(ci.decide(pd.Timestamp("2026-12-29T21:16Z"),False), "final")
            self.assertTrue(m.record_close(payload))
            old = m.PUBLISHED.read_bytes()
            self.assertFalse(m.record_close({**payload, "score":70}))
            self.assertEqual(m.PUBLISHED.read_bytes(), old)
            self.assertEqual(ci.decide(pd.Timestamp("2026-12-29T21:16Z"),True), "refresh")
            self.assertEqual(ci.decide(pd.Timestamp("2026-12-29T21:16Z"),False), "skip")
            self.assertEqual(m.read_published().iloc[0]["semi_options_date"], "2026-12-28")
            self.assertEqual(m.read_published().iloc[0]["index"], 24.2)

    def test_published_horizons_respect_gaps_and_exclude_intraday(self):
        dates = pd.bdate_range("2026-10-01", periods=22)
        prices = pd.DataFrame({"sox":np.arange(100.,122.),"index":80.},index=dates)
        with patch.object(m, "read_published", return_value=pd.DataFrame(
                {"index":[10.,51.],"coverage":[82,100]}, index=dates[[0,5]])):
            result = m.published_view(prices, prices.sox, {})
            self.assertEqual(result["forward"]["21"][0]["mean"], .21)
            self.assertEqual(result["forward"]["21"][-1]["days"], 0)
            self.assertEqual(len(result["points"]), 2)
            self.assertEqual(result["events"][1]["count"],0)
            live = m.published_view(prices, prices.sox, {"state":"open","date":str(dates[-1].date())})
            self.assertEqual(live["forward"]["21"][0]["days"],0)


class PipelineTest(unittest.TestCase):
    def test_only_60_day_relative_strength_is_scored(self):
        dates = mcal.get_calendar("NYSE").valid_days("2024-01-02", "2026-12-28", tz=None)
        rng = np.random.default_rng(5)
        close = pd.DataFrame(100 * np.exp(rng.normal(0, .01, (len(dates), len(m.MARKET)+1)).cumsum(axis=0)),
                             index=dates, columns=m.MARKET+["NVDA"])
        frame = pd.concat({"Close": close, "High": close + 1, "Low": close - .8,
                           "Volume": close * 1000}, axis=1)
        raw, scores, _, extra = m.compute(frame)
        daily = close.pct_change()
        beta = daily["^SOX"].rolling(126).cov(daily.SPY) / daily.SPY.rolling(126).var()
        residual = daily["^SOX"] - beta.shift(1) * daily.SPY
        series = residual.rolling(60).sum()
        rank = m.pct_rank_score(series, 1)
        np.testing.assert_allclose(raw.relative_strength, series.loc[scores.index])
        np.testing.assert_allclose(scores.relative_strength, rank.loc[scores.index])
        self.assertEqual(list(extra["charts"]["relative_strength"][0][2]), ["60 日累计超额表现"])
        self.assertEqual(scores.index[0], dates[126 + 60 + 251])
        np.testing.assert_allclose(raw.breadth.diff().iloc[1:], raw.breadth_oscillator.iloc[1:], atol=1e-10)
        self.assertTrue((scores.coverage == 64).all())

    def test_warmup_carry_and_live_payload(self):
        dates = mcal.get_calendar("NYSE").valid_days("2024-01-02", "2026-12-28", tz=None)
        n = len(dates)
        rng = np.random.default_rng(28)
        close = pd.DataFrame(100 * np.exp(rng.normal(0, .01, (n, len(m.MARKET)+2)).cumsum(axis=0)),
                             index=dates, columns=m.MARKET+["NVDA", "AMD"])
        frame = pd.concat({"Close": close, "High": close + 1, "Low": close - .8,
                           "Volume": close * 1000}, axis=1)
        vx = pd.Series(40 + 5*np.sin(np.arange(305)/7), index=dates[-307:-2])
        log = pd.DataFrame([dict(date=str(day.date()), ticker=t, put_volume=i+1, call_volume=1000)
                            for i, day in enumerate(dates[-263:-3]) for t in sector.OPTION_STOCKS])
        raw, scores, specs, extra = m.compute(frame, vx, log)
        self.assertEqual(scores.vxsmh.first_valid_index(), vx.index[49+251])
        levels = vx.reindex(dates)
        level_rank = m.pct_rank_score(levels, -1, 252, 252)
        ma_rank = m.pct_rank_score(levels.rolling(50).mean(), -1, 252, 252)
        expected = ((level_rank + ma_rank) / 2).ffill(limit=1)
        np.testing.assert_allclose(scores.vxsmh, expected.loc[scores.index])
        self.assertEqual(scores.semi_options.first_valid_index(), dates[-263 + 4 + 251])
        # P/C 持续升高，得分应接近 0
        self.assertLess(scores.semi_options.iloc[-4], 1)
        self.assertEqual(scores.coverage.tail(5).tolist(), [100, 100, 100, 100, 64])
        self.assertEqual(raw.vxsmh_carried.tail(2).tolist(), [1, 0])
        self.assertEqual(raw.semi_options_carried.tail(4).tolist(), [0, 1, 1, 0])
        self.assertTrue(raw.breadth.notna().all())
        payload = m.build_payload(raw, scores, specs, extra, None, {}, None, {})
        json.dumps(payload, allow_nan=False)
        live = ci.slim(payload)
        self.assertEqual(live["last"]["coverage"], 64)
        self.assertEqual([c["key"] for c in live["components"]], m.SEMI_KEYS)
        for source, item in zip(payload["components"], live["components"]):
            self.assertNotIn("charts", item)
            for chart, last in zip(source["charts"], item["chart_last"]):
                for label, line in chart["series"].items():
                    self.assertEqual(len(line), len(scores))
                    self.assertEqual(last[label], line[-1])
        # 改动外部波动率不应改变任何行业分数。删掉尾部数据不应改变此前的结果。
        truncated = frame.iloc[:-3].copy()
        truncated[("Close", "^VIX")] *= 2
        truncated[("Close", "^VXN")] = np.nan
        _, prefix, _, _ = m.compute(truncated, vx, log)
        pd.testing.assert_series_equal(prefix["index"], scores["index"].iloc[:-3])
        self.assertTrue(prefix.vxn.isna().all())


if __name__ == "__main__":
    unittest.main()
