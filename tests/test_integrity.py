import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from scripts import history, integrity, silver_monitor, update


class IntegrityTests(unittest.TestCase):
    def test_freshness_boundaries(self):
        monday = date(2026, 12, 28)
        inputs = {key: integrity.freshness(day, monday) for key, day in
                  zip(["a", "b", "c", "d"], ["2026-12-28", "2026-12-25", "2026-12-24", None])}
        self.assertEqual([item["status"] for item in inputs.values()],
                         ["current", "delayed", "stale", "missing"])
        self.assertEqual(integrity.assess(inputs, {"a"})["label"], "Partial")
        self.assertEqual(integrity.assess(inputs, {"c"})["label"], "Degraded")
        with self.assertRaises(ValueError):
            integrity.freshness("2026-12-29", monday)

    def test_baseline_and_regression(self):
        old = {"session": "2026-10-15", "session_baseline": 3}
        self.assertEqual(integrity.baseline(old, "2026-10-15", 4), 3)
        self.assertEqual(integrity.baseline(old, "2026-10-16", 4), 4)
        with self.assertRaises(ValueError):
            integrity.baseline(old, "2026-10-14", 4)

    def test_archives(self):
        for name in history.FILES:
            path = Path("history", name + ".json")
            self.assertEqual(path.read_bytes(), (Path("public") / path).read_bytes())
            rows = json.loads(path.read_text())
            days = [date.fromisoformat(row["updated_at"]) for row in rows]
            self.assertEqual(days, sorted(set(days)))
            self.assertTrue(days)
            self.assertTrue(all(row["state"] for row in rows))
            if name != "dislocation":
                self.assertTrue(any(row["stability"] is not None for row in rows))

    def test_legacy_dates_and_failed_snapshot(self):
        self.assertIsNone(history.snapshot("silver", {"notes": {"fetch_ok": False}}))
        row = history.snapshot("gold", {"updated_at": "2026-12-19T10:00:00", "flag": "RED"})
        self.assertEqual(row["date_basis"], "publication")
        self.assertEqual(row["updated_at"], "2026-12-19")

    def test_silver_unavailable_preserves_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "silver.json")
            path.write_text('{"regime":"RED"}')
            with patch("sys.argv", ["silver", "--output", str(path)]), \
                    patch.object(silver_monitor, "fetch_slv_prices", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    silver_monitor.main()
            self.assertEqual(path.read_text(), '{"regime":"RED"}')

    def test_silver_missing_macro_and_replay(self):
        rows = [(datetime(2025, 1, 1) + timedelta(days=i), 100 + i / 10) for i in range(420)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "silver.json")
            with patch("sys.argv", ["silver", "--output", str(path)]), \
                    patch.dict(os.environ, {"FRED_API_KEY": ""}), \
                    patch.object(integrity, "eastern_day", return_value=rows[-1][0].date()), \
                    patch.object(silver_monitor, "fetch_slv_prices", return_value=rows):
                silver_monitor.main()
                first = json.loads(path.read_text())
                silver_monitor.main()
                self.assertEqual(first, json.loads(path.read_text()))
                self.assertEqual(first["quality"]["label"], "Partial")
                self.assertEqual(len(first["quality"]["issues"]), 3)

    def test_gold_repeat_does_not_advance_red_exit(self):
        rows = [(datetime(2024, 1, 1) + timedelta(days=i), Decimal(100 + i % 3))
                for i in range(420)]
        with tempfile.TemporaryDirectory() as tmp:
            path, status = Path(tmp, "data.json"), Path(tmp, "status")
            path.write_text(json.dumps({"regime": {"state": "RED", "persistence": {"red_exit_streak": 3}}}))
            with patch("sys.argv", ["gold", "--output", str(path), "--status-file", str(status)]), \
                    patch.dict(os.environ, {"FRED_API_KEY": "fixture"}), \
                    patch.object(update, "fetch_gld_prices", return_value=rows), \
                    patch.object(update, "fetch_gld_holdings", return_value=rows), \
                    patch.object(update, "fetch_fred_series", return_value=[(day, Decimal(2)) for day, _ in rows]):
                for _ in range(2):
                    update.main()
                    self.assertTrue(json.loads(status.read_text())["fetch_ok"], status.read_text())
                    regime = json.loads(path.read_text())["regime"]
                    self.assertEqual(regime["persistence"]["red_exit_streak"], 4)
                    self.assertEqual(regime["state"], "RED")
                rows.append((rows[-1][0] + timedelta(days=1), Decimal(101)))
                update.main()
                self.assertNotEqual(json.loads(path.read_text())["regime"]["state"], "RED")

    def test_invalid_output_preserves_last_good_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "data.json")
            path.write_text("{}")
            with self.assertRaises(ValueError):
                integrity.save_snapshot(path, {"bad": float("nan")})
            self.assertEqual(path.read_text(), "{}")

    def test_dislocation_replay_uses_last_distinct_session(self):
        import pandas as pd
        from scripts import dislocation_detector as detector

        idx = pd.bdate_range(end="2026-10-01", periods=800, tz="UTC")
        frame = pd.DataFrame({"Close": [100 + i % 9 for i in range(len(idx))],
                              "Volume": 12345, "High": 110, "Low": 99, "Open": 103}, index=idx)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "dislocation.json")
            path.write_text(json.dumps({"data_dates": {"equity_session_date": "2026-09-30"},
                                        "signals_triggered_count": 7, "status": "dislocation"}))
            with patch("sys.argv", ["detector", "--output", str(path)]), \
                    patch.dict(os.environ, {"FRED_API_KEY": ""}), \
                    patch.object(integrity, "eastern_day", return_value=date(2026, 10, 1)), \
                    patch.object(detector, "fetch_market_daily", return_value=frame), \
                    patch.object(detector, "fetch_gold_cot", return_value=None), \
                    patch.object(detector, "fetch_gold_holdings", return_value=None), \
                    patch("builtins.print"):
                for _ in range(2):
                    detector.main()
                    data = json.loads(path.read_text())
                    self.assertEqual(data["signals_triggered_count_yesterday"], 7)
                    self.assertEqual(data["quality"]["inputs"]["jgb10"]["status"], "missing")
                    self.assertEqual(data["quality"]["label"], "Degraded")
