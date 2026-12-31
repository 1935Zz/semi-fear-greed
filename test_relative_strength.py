"""本地相对强度页的交易日、缺数和离线输出检查。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import relative_strength as rs


class RelativeStrengthTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            ("Close", "^SOX"): [100., None, 97., 98., None],
            ("Close", "^VIX"): [15., 15., 16., 17., 19.],
            ("Close", "^GSPC"): [6000., None, 6120., 6060., None],
            ("Close", "^IXIC"): [20000., None, 20100., 20000., None],
            ("Close", "^NDX"): [21000., None, 21000., 21100., None],
            ("Close", "NVDA"): [100., None, 99., 101., None],
            ("Close", "ARM"): [None, None, 90., 0., None],
        }, index=pd.to_datetime(["2026-11-25","2026-11-26","2026-11-27","2026-11-30","2026-12-01"]))

    def test_common_sessions_and_no_stale_fill(self):
        data = rs.build_data(self.frame, {"state":"open","date":"2026-12-01"})
        self.assertEqual(data["dates"],["2026-11-25","2026-11-27","2026-11-30"])
        self.assertEqual(data["prices"]["ARM"], [None, 90., None])
        self.assertEqual(data["prices"]["QCOM"], [None]*3)
        self.assertFalse(data["intraday"])
        self.assertEqual([b["symbol"] for b in data["benchmarks"]], ["^SOX","^GSPC","^IXIC","^NDX"])
        for line in data["prices"].values():
            self.assertEqual(len(line),len(data["dates"]))

    def test_missing_benchmark_and_embedded_page(self):
        frame=self.frame.drop(columns=[("Close","^NDX")])
        data=rs.build_data(frame, {"state":"open","date":"2026-11-30"})
        self.assertTrue(data["intraday"])
        self.assertEqual(data["prices"]["^NDX"], [None]*3)
        with tempfile.TemporaryDirectory() as d:
            html=rs.write_page(data, Path(d)).read_text()
            self.assertNotIn("/*__DATA__*/null",html)
            self.assertNotIn("fetch(",html)
            parsed=json.loads(html.split("const data = ",1)[1].split(";\n",1)[0])
            self.assertEqual(parsed,data)
            online = rs.write_page(data, Path(d), online=True).read_text()
            self.assertIn('href="./"', online)
            self.assertNotIn('href="semi_fgi.html"', online)
            self.assertNotIn("本地快照", online)
            self.assertIn("本地快照", html)

    def test_one_session_insufficient(self):
        with self.assertRaisesRegex(ValueError, "两个 SOX 交易日"):
            rs.build_data(self.frame.iloc[:1],{})

    def test_beta_does_not_use_the_observation_it_scores(self):
        market = pd.Series(np.sin(np.arange(160)) * .01)
        stocks = pd.DataFrame({"high": 2*market, "low": market*.5})
        stocks.iloc[-1] = [.012, .012]
        market.iloc[-1] = .01
        beta = rs.lagged_beta(stocks, market)
        self.assertTrue(beta.iloc[:126].isna().all().all())
        np.testing.assert_allclose(beta.iloc[-1], [2., .5], atol=1e-10)
        excess = 100*(stocks.iloc[-1] - beta.iloc[-1]*market.iloc[-1])
        np.testing.assert_allclose(excess, [-.8, .7], atol=1e-10)

    def test_beta_needs_complete_pair_and_nonconstant_benchmark(self):
        market = pd.Series(np.sin(np.arange(160)) * .01)
        stocks = pd.DataFrame({"full": market, "gap": market})
        stocks.loc[57, "gap"] = np.nan
        beta = rs.lagged_beta(stocks, market)
        self.assertAlmostEqual(beta.iloc[-1]["full"], 1.)
        self.assertTrue(pd.isna(beta.iloc[-1]["gap"]))
        self.assertTrue(rs.lagged_beta(stocks, market*0).isna().all().all())
