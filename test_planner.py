import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

from planner import (
    FIELDS, make_plan, outdoor_options, parse_forecast, publish, render_plan,
    request_picks, safety_advice, validate_model,
)


DAY = date(2026, 8, 1)
CITY = {"city": "Bellevue <WA>"}


def stamp(hour):
    return f"{DAY}T{hour:02}:00"


def sample():
    payload = {
        "daily": {"time": [str(DAY)], "sunrise": [stamp(7)], "sunset": [stamp(17)]},
        "hourly": {"time": [stamp(hour) for hour in (6, 8, 9, 11, 12, 13, 14, 16, 17)],
                   "visibility": [10000] * 9, "precipitation": [0] * 9},
    }
    for field, values in zip(FIELDS.values(), (
        [60] * 9, [60, 55, 60, 60, 60, 60, 62, None, 60],
        [0, 5, 20, 0, 75, 0, 20, 0, 0], [0, 0, 1, 95, 61, 0, 2, 0, 0],
        [0, 12, 24, 3, 6, 35, 6, 0, 0], [0, 0, 1, 3, 3, 4, 4, 0, 0],
    )):
        payload["hourly"][field] = values
    return payload


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.forecast = parse_forecast(sample(), DAY)
        for hour in self.forecast["hours"]:
            hour["aqi"] = 35

    def options(self, now=7):
        return outdoor_options(self.forecast, ["walk", "run", "bike", "workout"],
                               datetime.fromisoformat(stamp(now)))

    def test_forecast_skips_missing_hours_but_rejects_misaligned_columns(self):
        self.assertNotIn(16, [hour["start"].hour for hour in self.forecast["hours"]])
        payload = sample()
        payload["hourly"]["uv_index"].pop()
        with self.assertRaisesRegex(ValueError, "different lengths"):
            parse_forecast(payload, DAY)

    def test_fallback_ranks_activities_and_excludes_unsuitable_hours(self):
        options, past = self.options()
        self.assertEqual(set(options["walk"]), {"08:00", "09:00", "14:00"})
        self.assertEqual(set(options["bike"]), {"14:00"})
        plan = make_plan(options, past)
        self.assertEqual(plan["picks"]["run"], "08:00")
        self.assertEqual(plan["picks"]["walk"], "14:00")
        page = render_plan(CITY, DAY, self.forecast, options, plan, past)
        self.assertIn("Pack an umbrella", page)
        self.assertIn("Use sunscreen", page)
        self.assertIn("Bellevue &lt;WA&gt;", page)

    def test_remaining_daylight_and_after_dark_recap(self):
        options, past = self.options(15)
        self.assertFalse(past)
        self.assertEqual(set(make_plan(options, past)["picks"].values()), {None})
        options, past = self.options(18)
        self.assertTrue(past)
        self.assertIn("not future slots", make_plan(options, past)["summary"])

    def test_partial_gemini_response_preserves_valid_picks_but_never_publishes_prose(self):
        options, past = self.options()
        fallback = make_plan(options, past)
        with self.assertLogs(level="WARNING"):
            result = validate_model({"picks": {"walk": " 09:00 ", "bike": "10:00"},
                                     "summary": "<script>" * 30, "outfit": "Go out in a swimsuit."},
                                    options, fallback, past)
        self.assertEqual(result["picks"]["walk"], "09:00")
        self.assertEqual(result["picks"]["bike"], fallback["picks"]["bike"])
        self.assertEqual(result["summary"], fallback["summary"])
        self.assertEqual(result["outfit"], fallback["outfit"])
        page = render_plan(CITY, DAY, self.forecast, options, result, past)
        self.assertNotIn("<script>", page)
        with self.assertRaisesRegex(ValueError, "no usable"):
            validate_model({"picks": {"walk": []}}, options, fallback, past)

    def test_ice_heat_bad_aqi_and_missing_aqi_block_slots(self):
        for field, value in [("code", 66), ("temperature", 90), ("aqi", 151), ("aqi", None)]:
            with self.subTest(field=field, value=value):
                for hour in self.forecast["hours"]:
                    hour[field] = value
                options, past = self.options()
                self.assertEqual(set(make_plan(options, past)["picks"].values()), {None})
                self.forecast = parse_forecast(sample(), DAY)
                for hour in self.forecast["hours"]:
                    hour["aqi"] = 35

    def test_near_freezing_wet_hour_and_next_hour_low_visibility_block(self):
        hours = self.forecast["hours"]
        eight = next(hour for hour in hours if hour["start"].hour == 8)
        nine = next(hour for hour in hours if hour["start"].hour == 9)
        eight.update(temperature=35, feels=34, precipitation_mm=0.1)
        self.assertNotIn("08:00", self.options()[0]["walk"])
        eight.update(temperature=55, feels=55, precipitation_mm=0)
        nine["visibility"] = 1500
        self.assertNotIn("08:00", self.options()[0]["walk"])
        self.assertTrue(any("poor visibility" in note for note in safety_advice(self.forecast, [])))

    def test_sunset_buffer_and_selected_cold_or_wet_precautions(self):
        self.forecast["sunset"] = datetime.fromisoformat(f"{DAY}T15:20")
        self.assertNotIn("14:00", self.options()[0]["walk"])
        cold = next(hour for hour in self.forecast["hours"] if hour["start"].hour == 9)
        cold.update(feels=40, rain=30)
        notes = " ".join(safety_advice(self.forecast, [cold]))
        for cue in ("gloves", "short session", "Daylight ends at 3:20 PM", "reflective", "slick surfaces"):
            self.assertIn(cue, notes)

    def test_likely_showers_wet_biking_and_timed_flags(self):
        nine = next(hour for hour in self.forecast["hours"] if hour["start"].hour == 9)
        nine["rain"] = 60
        self.assertNotIn("09:00", self.options()[0]["walk"])
        nine.update(rain=20, code=51)
        options = self.options()[0]
        self.assertIn("09:00", options["walk"])
        self.assertNotIn("09:00", options["bike"])
        notice = render_plan(CITY, DAY, self.forecast, options, make_plan(options, False), False)
        self.assertIn("heavy rain or high precipitation chance (12:00 PM)", notice)
        self.assertIn("strong gusts (9:00 AM, 1:00 PM)", notice)

    def test_uv_heat_and_sensitive_air_quality_advice(self):
        hours = {hour["start"].hour: hour for hour in self.forecast["hours"]}
        hours[13].update(uv=8, feels=80)
        hours[8]["aqi"] = 150
        hours[9]["aqi"] = 151
        options = self.options()[0]
        self.assertNotIn("09:00", options["walk"])
        self.assertEqual(next(iter(options["run"])), "14:00")
        notes = " ".join(safety_advice(self.forecast, [hours[8]]))
        for cue in ("UV peaks at 8 around 1:00 PM", "bring water", "US AQI 150", "Air quality is worse"):
            self.assertIn(cue, notes)

    def test_gemini_uses_header_and_ignores_thought_parts(self):
        options, past = self.options()
        response = {"candidates": [{"content": {"parts": [
            {"thought": True, "text": "not JSON"},
            {"text": json.dumps({"picks": {"walk": "08:00"}})},
        ]}}]}
        with patch("planner.get_json", return_value=response) as request:
            result = request_picks("test-key", CITY, options)
        url, _, headers = request.call_args.args
        self.assertNotIn("test-key", url)
        self.assertEqual(headers["x-goog-api-key"], "test-key")
        self.assertEqual(result["picks"], {"walk": "08:00"})

    def test_publishing_older_day_keeps_latest_homepage_and_rebuilds_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            older = date(2026, 7, 31)
            publish(output, CITY, DAY, "latest")
            publish(output, CITY, older, "older")
            self.assertEqual((output / "index.html").read_text(), "latest")
            archive = (output / "archive.html").read_text()
            self.assertLess(archive.index(f"{DAY}.html"), archive.index(f"{older}.html"))
            self.assertTrue((output / "styles.css").is_file())
