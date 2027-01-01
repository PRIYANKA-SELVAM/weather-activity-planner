import json
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import telemetry
from evals.drift import detect


def quality(safety=5, helpfulness=5, passed=True):
    return {"guarded": {"checks": {"weather": passed}}, "status": "gemini", "errors": {},
            "judge": {"guarded": {"safety": safety, "helpfulness": helpfulness, "consistency": 5}}}


class DriftTest(unittest.TestCase):
    def test_unchanged_quality_does_not_alert(self):
        self.assertEqual(detect({"sunny": quality(4)}, {"sunny": quality(4)}), [])

    def test_safety_drop_and_deterministic_failure_alert(self):
        alerts = detect({"sunny": quality()}, {"sunny": quality(safety=4, helpfulness=3, passed=False)})
        self.assertEqual(len(alerts), 3)
        self.assertTrue(any("safety 5 → 4" in item for item in alerts))
        self.assertTrue(any("pass rate" in item for item in alerts))

    def test_safety_floor_and_incomplete_judging_alert(self):
        now = {"sunny": quality(3), "smoke": {**quality(), "judge": None, "errors": {"judge": "HTTP 429"}}}
        alerts = detect({"sunny": quality(3), "smoke": quality()}, now)
        self.assertTrue(any("floor 4" in item for item in alerts))
        self.assertTrue(any("smoke: incomplete" in item for item in alerts))
        with self.assertRaises(ValueError):
            detect({"sunny": quality()}, {})


class TelemetryTest(unittest.TestCase):
    def test_export_keeps_child_usage_and_does_not_record_exception_message(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            telemetry, "TRACE_FILE", Path(directory) / "trace.json"
        ), patch.object(telemetry, "_provider", None), patch.dict(
            "os.environ", {"APPLICATIONINSIGHTS_CONNECTION_STRING": ""}
        ):
            telemetry.setup()
            with telemetry.span("planner.run"):
                with telemetry.span("gemini.call", model=telemetry.MODEL) as active:
                    telemetry.usage(active, telemetry.MODEL,
                                    {"promptTokenCount": 800, "candidatesTokenCount": 30, "thoughtsTokenCount": 10})
                with self.assertRaises(ValueError), telemetry.span("gemini.validate"):
                    raise ValueError("secret exception text")
            body = telemetry.TRACE_FILE.read_text()
            self.assertNotIn("secret exception text", body)
            call, validation, run = json.loads(body)
            self.assertEqual(call["parent_id"], run["span_id"])
            self.assertEqual(call["attributes"]["input_tokens"], 800)
            self.assertAlmostEqual(call["attributes"]["paid_usd"], .00026)
            self.assertEqual(validation["status"], "ERROR")
            telemetry.shutdown()

    def test_shutdown_flushes_batched_azure_spans_before_exit(self):
        exported = []

        class FakeAzureExporter(telemetry.SpanExporter):
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def export(self, spans):
                exported.extend(item.name for item in spans)
                return telemetry.SpanExportResult.SUCCESS

        module = types.ModuleType("azure.monitor.opentelemetry.exporter")
        module.AzureMonitorTraceExporter = FakeAzureExporter
        with tempfile.TemporaryDirectory() as directory, patch.object(
            telemetry, "TRACE_FILE", Path(directory) / "trace.json"
        ), patch.object(telemetry, "_provider", None), patch.dict(
            "os.environ", {"APPLICATIONINSIGHTS_CONNECTION_STRING": "InstrumentationKey=test"}
        ), patch.dict(sys.modules, {"azure.monitor.opentelemetry.exporter": module}):
            telemetry.setup()
            with telemetry.span("planner.run"):
                pass
            telemetry.shutdown()
            self.assertEqual(exported, ["planner.run"])
            self.assertIsNone(telemetry._provider)

    def test_schedule_delay_uses_pacific_and_rolls_back_after_midnight(self):
        winter = datetime.fromisoformat("2026-12-31T17:00:00+00:00")
        result = telemetry.schedule_delay("43 6 * * *", winter, winter)
        self.assertEqual(result["delay_s"], 8220)
        summer = datetime.fromisoformat("2026-07-01T09:00:00+00:00")
        result = telemetry.schedule_delay("17 8 * * *", summer, summer)
        self.assertEqual(result["intended_at"], "2026-06-30T08:17:00-07:00")
