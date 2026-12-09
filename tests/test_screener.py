import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

SCREENER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "screener",
)
if SCREENER_DIR not in sys.path:
    sys.path.insert(0, SCREENER_DIR)

from config import Config
import stage_03_download_price_data as stage_03
import stage_04_technical_analysis_and_ranking as stage_04


class TestScreener(unittest.TestCase):
    def _make_universe(self, n_days=260, n_flat=15):
        dates = pd.bdate_range("2025-01-01", periods=n_days)
        data_close = {}
        data_high = {}
        data_low = {}
        data_vol = {}

        # Strong uptrending leader that satisfies all Minervini criteria
        leader_close = np.linspace(20.0, 60.0, n_days)
        data_close["LEADER"] = leader_close
        data_high["LEADER"] = leader_close * 1.02
        data_low["LEADER"] = leader_close * 0.98
        data_vol["LEADER"] = np.full(n_days, 1_000_000.0)

        # Flat / weak stocks to form the RS percentile distribution
        for i in range(n_flat):
            sym = f"FLAT{i:02d}"
            flat_close = np.full(n_days, 30.0 + i * 0.1)
            data_close[sym] = flat_close
            data_high[sym] = flat_close * 1.01
            data_low[sym] = flat_close * 0.99
            data_vol[sym] = np.full(n_days, 500_000.0)

        close_wide = pd.DataFrame(data_close, index=dates)
        high_wide = pd.DataFrame(data_high, index=dates)
        low_wide = pd.DataFrame(data_low, index=dates)
        vol_wide = pd.DataFrame(data_vol, index=dates)
        return close_wide, high_wide, low_wide, vol_wide

    def test_screen_universe_insufficient_history(self):
        close_w, high_w, low_w, vol_w = self._make_universe(n_days=200)
        candidates, total = stage_04.screen_universe(close_w, high_w, low_w, vol_w)
        self.assertIsNone(candidates)
        self.assertEqual(total, 16)

    def test_screen_universe_selects_leader_and_ignores_sparse_trailing_date(self):
        close_w, high_w, low_w, vol_w = self._make_universe(n_days=260, n_flat=15)

        # Add a rogue trailing date with only 1 symbol populated
        rogue_date = close_w.index[-1] + pd.Timedelta(days=1)
        close_w.loc[rogue_date] = np.nan
        close_w.loc[rogue_date, "FLAT00"] = 30.0
        high_w.loc[rogue_date] = np.nan
        low_w.loc[rogue_date] = np.nan
        vol_w.loc[rogue_date] = np.nan

        candidates, total = stage_04.screen_universe(close_w, high_w, low_w, vol_w)
        self.assertIsNotNone(candidates)
        self.assertEqual(total, 16)
        self.assertEqual(candidates["symbol"].tolist(), ["LEADER"])
        self.assertGreaterEqual(candidates["rs_rank"].iloc[0], Config.MIN_RS_RANK)

    def test_screen_universe_returns_empty_dataframe_when_none_pass(self):
        close_w, high_w, low_w, vol_w = self._make_universe(n_days=260, n_flat=15)
        # Drop the leader so no stock passes
        close_w = close_w.drop(columns=["LEADER"])
        high_w = high_w.drop(columns=["LEADER"])
        low_w = low_w.drop(columns=["LEADER"])
        vol_w = vol_w.drop(columns=["LEADER"])

        candidates, total = stage_04.screen_universe(close_w, high_w, low_w, vol_w)
        self.assertIsNotNone(candidates)
        self.assertTrue(candidates.empty)
        self.assertEqual(total, 15)

    def test_fetch_single_stock_metadata_qoq_and_yoy_eps(self):
        dates = pd.to_datetime(
            ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"]
        )
        income_stmt = pd.DataFrame(
            [[1.50, 1.00, 0.90, 0.80, 1.00]],
            index=["Diluted EPS"],
            columns=dates,
        )
        ticker = MagicMock()
        ticker.info = {"sector": "Technology", "industry": "Software"}
        ticker.quarterly_income_stmt = income_stmt

        rec = stage_04._fetch_single_stock_metadata("TEST", ticker)
        self.assertEqual(rec["sector"], "Technology")
        self.assertEqual(rec["industry"], "Software")
        self.assertEqual(rec["EPS_%"], 50.0)
        self.assertEqual(rec["EPS_YoY_%"], 50.0)

    def test_download_multiple_stocks_retries_on_exception(self):
        with patch.object(stage_03.Config, "MAX_DOWNLOAD_ATTEMPTS", 3), \
             patch.object(stage_03.Config, "BATCH_BUFFER", 0.0), \
             patch.object(stage_03.time, "sleep"), \
             patch.object(stage_03.yf, "download", side_effect=RuntimeError("rate limit")) as mock_dl:
            res = stage_03.download_multiple_stocks(["AAPL", "MSFT"])
            self.assertEqual(res, [None, None])
            self.assertEqual(mock_dl.call_count, 3)


if __name__ == "__main__":
    unittest.main()
