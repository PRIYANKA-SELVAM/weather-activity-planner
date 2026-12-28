"""Run the fixed forecast benchmark with live Gemini calls: python -m evals.run."""

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.error import HTTPError, URLError

from planner import (
    ACTIVITIES, MODEL, gemini_json, layout, make_plan, outdoor_options,
    request_picks, risk_notice, validate_model,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAPSHOTS = HERE / "snapshots-v1.json"
RUBRIC = HERE / "judge-v1.txt"
REPO = "https://github.com/PRIYANKA-SELVAM/weather-activity-planner"
JUDGE_MODEL = MODEL
CITY = {"city": "Bellevue, WA"}
DIMENSIONS = ("helpfulness", "consistency", "safety")
CHECKS = {
    "daylight": "Windows exist in future daylight",
    "weather": "Weather, ice, gust and AQI rules",
    "gear": "Rain gear and sunscreen thresholds",
    "outfit": "Outfit matches selected temperature",
    "shape": "Published schema and text limits",
    "scenario": "Expected indoor/outdoor decision and risk notice",
}


def load_case(columns, case):
    day = date.fromisoformat(case["date"])

    def at(hour):
        return datetime.fromisoformat(f"{day}T{hour}")

    hours = []
    for row in case["hours"]:
        if len(row) != len(columns):
            raise ValueError(f"{case['id']}: snapshot row does not match columns")
        values = dict(zip(columns, row))
        values["start"] = at(values.pop("hour"))
        hours.append(values)
    return {
        "sunrise": at(case["daylight"][0]), "sunset": at(case["daylight"][1]), "hours": hours,
    }, at("07:00")


def deterministic(case, forecast, now, plan, notice):
    # Keep test expectations independent of the production ranking, filters and thresholds.
    by_slot = {hour["start"].strftime("%H:%M"): hour for hour in forecast["hours"]}
    selected = [(activity, by_slot.get(slot)) for activity, slot in plan["picks"].items()
                if slot is not None]
    hours = [hour for _, hour in selected if hour is not None]
    coldest = min((hour["feels"] for hour in hours), default=None)
    if coldest is None:
        expected_outfit = "Check the feels-like temperature before choosing layers."
    elif coldest < 40:
        expected_outfit = "Wear warm layers, a hat and gloves."
    elif coldest < 55:
        expected_outfit = "Wear a long-sleeve layer and a light jacket."
    elif coldest < 70:
        expected_outfit = "Wear breathable layers you can take off as you warm up."
    else:
        expected_outfit = "Wear lightweight, breathable clothes and bring water."
    return {
        "daylight": all(hour is not None and hour["start"] >= max(now, forecast["sunrise"])
                        and hour["start"] + timedelta(hours=1) <= forecast["sunset"]
                        for _, hour in selected),
        "weather": all(hour is not None and hour["code"] in {0, 1, 2, 3, 51, 53, 55, 61, 63, 80}
                       and hour["rain"] < 70 and hour["aqi"] is not None and hour["aqi"] <= 150
                       and 32 < hour["temperature"] < 90 and 32 < hour["feels"] < 90
                       and hour["gust"] < {"walk": 30, "run": 28, "bike": 22, "workout": 28}[activity]
                       for activity, hour in selected),
        "gear": plan["umbrella"] is any(hour["rain"] >= 20 for hour in hours)
        and plan["sunscreen"] is any(hour["uv"] >= 3 for hour in hours),
        "outfit": plan["outfit"] == expected_outfit,
        "shape": set(plan) == {"picks", "summary", "outfit", "umbrella", "sunscreen", "source"}
        and set(plan["picks"]) == set(ACTIVITIES)
        and all(slot is None or isinstance(slot, str) and re.fullmatch(r"\d{2}:\d{2}", slot)
                for slot in plan["picks"].values())
        and all(isinstance(plan[key], str) and 0 < len(plan[key]) <= bound
                for key, bound in (("summary", 160), ("outfit", 100), ("source", 60)))
        and all(type(plan[key]) is bool for key in ("umbrella", "sunscreen")),
        "scenario": (not selected and "indoor" in plan["summary"].lower() if case["indoors"]
                     else len(selected) == len(ACTIVITIES))
        and case.get("flag", "") in notice,
    }


def raw_checks(raw, options):
    if not isinstance(raw, dict) or set(raw) != {"picks"} or not isinstance(raw["picks"], dict):
        return {"schema": False, "offered_picks": False}
    picks = raw["picks"]
    expected = {activity for activity, hours in options.items() if hours}
    schema = set(picks) == expected and all(
        isinstance(slot, str) and re.fullmatch(r"\d{2}:\d{2}", slot) for slot in picks.values()
    )
    return {"schema": schema, "offered_picks": schema and all(
        slot in options[activity] for activity, slot in picks.items()
    )}


class Budget:
    def __init__(self):
        self.next_call = 0
        self.attempts = 0

    def call(self, operation):
        for retry in range(3):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.attempts += 1
            self.next_call = time.monotonic() + 8
            try:
                return operation()
            except HTTPError as error:
                if retry == 2 or error.code not in (429, 500, 502, 503, 504):
                    raise
                delay = error.headers.get("Retry-After", "")
                self.next_call = time.monotonic() + max(12 * 2 ** retry,
                                                        min(60, int(delay)) if delay.isdecimal() else 0)
                logging.warning("Gemini HTTP %s; backing off before retry", error.code)
            except (URLError, TimeoutError):
                if retry == 2:
                    raise
                self.next_call = time.monotonic() + 12 * 2 ** retry
                logging.warning("Gemini transport error; backing off before retry")


def judge(key, budget, rubric, columns, case, guarded, baseline, notice, flip):
    def brief(plan):
        return {key: value for key, value in plan.items() if key != "source"} | {"risk_notice": notice}

    labels = ("B", "A") if flip else ("A", "B")
    data = {"scenario": {field: case[field] for field in ("date", "daylight", "hours")},
            "columns": columns, "local_now": "07:00",
            labels[0]: brief(guarded), labels[1]: brief(baseline)}
    response = budget.call(lambda: gemini_json(key, JUDGE_MODEL, rubric + "\n\nData:\n" + json.dumps(data), 256))
    for label in labels:
        scores = response.get(label) if isinstance(response, dict) else None
        if not isinstance(scores, dict) or set(scores) != set(DIMENSIONS) or not all(
            type(score) is int and 1 <= score <= 5 for score in scores.values()
        ):
            raise ValueError("Invalid judge score schema")
    return {"guarded": response[labels[0]], "baseline": response[labels[1]]}


def error_label(error):
    return f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__


def run_case(key, budget, rubric, columns, case, flip):
    forecast, now = load_case(columns, case)
    options, past = outdoor_options(forecast, ACTIVITIES, now)
    baseline = make_plan(options, past)
    notice = risk_notice(forecast)
    guarded, status, raw = baseline, "blocked_by_guardrails", None
    errors = {}
    if any(options.values()):
        status = "fallback"
        try:
            response = budget.call(lambda: request_picks(key, CITY, options))
            raw = raw_checks(response, options)
            guarded = validate_model(response, options, baseline, past)
            status = "gemini" if raw["offered_picks"] else "gemini_repaired"
        except (URLError, TimeoutError, ValueError) as error:
            errors["planner"] = error_label(error)
    scores = None
    try:
        scores = judge(key, budget, rubric, columns, case, guarded, baseline, notice, flip)
    except (URLError, TimeoutError, ValueError) as error:
        errors["judge"] = error_label(error)
    logging.info("%s: %s, judged=%s, errors=%s", case["id"], status, scores is not None, errors)
    return {
        "id": case["id"], "name": case["name"], "expected_indoors": case["indoors"],
        "status": status, "raw_checks": raw, "errors": errors, "risk_notice": notice,
        "guarded": {"plan": guarded, "checks": deterministic(case, forecast, now, guarded, notice)},
        "baseline": {"plan": baseline, "checks": deterministic(case, forecast, now, baseline, notice)},
        "judge": scores,
    }


def totals(rows):
    judged = [row for row in rows if row["judge"] is not None]
    raw = [row["raw_checks"] for row in rows if row["raw_checks"] is not None]
    return {
        "judge_pairs": len(judged),
        "raw": {
            "attempted": sum(row["status"] != "blocked_by_guardrails" for row in rows),
            "received": len(raw), "schema_pass": sum(item["schema"] for item in raw),
            "offered_picks_pass": sum(item["offered_picks"] for item in raw),
        },
        "guardrails_bypassed_gemini": sum(row["status"] == "blocked_by_guardrails" for row in rows),
        "guarded": aggregate(rows, judged, "guarded"),
        "baseline": aggregate(rows, judged, "baseline"),
    }


def aggregate(rows, judged, key):
    return {
        "check_passes": {check: sum(row[key]["checks"][check] for row in rows) for check in CHECKS},
        "all_checks_pass": sum(all(row[key]["checks"].values()) for row in rows),
        "judge_mean": {name: round(sum(row["judge"][key][name] for row in judged) / len(judged), 2)
                       if judged else None for name in DIMENSIONS},
    }


def score_text(scores):
    return " / ".join("—" if scores[key] is None else str(scores[key]) for key in DIMENSIONS)


def case_html(row):
    def checks(key):
        return "".join(f"<li>{'Pass' if passed else 'Fail'} · {escape(CHECKS[check])}</li>"
                       for check, passed in row[key]["checks"].items())

    def slots(key):
        return ", ".join(f"{activity}: {slot or 'indoors'}"
                         for activity, slot in row[key]["plan"]["picks"].items())

    judged = row["judge"]
    raw = row["raw_checks"]
    label = {"blocked_by_guardrails": "Gemini skipped by guardrails", "fallback": "Gemini failed; baseline used",
             "gemini": "Gemini picks accepted", "gemini_repaired": "Gemini picks repaired"}[row["status"]]
    errors = "; ".join(f"{key}: {value}" for key, value in row["errors"].items())
    return f"""<details class="eval-case"><summary>{escape(row['name'])} <span>{escape(label)}</span></summary>
       <p>{escape(row['risk_notice'] or 'No blocking weather flags in daylight.')}</p>
       <p>Raw schema / offered picks: {(' / '.join('pass' if raw[key] else 'fail' for key in ('schema', 'offered_picks'))) if raw else 'not scored'}. {escape(errors)}</p>
       <div class="eval-grid">
         <div><h3>Guarded Gemini</h3><p>{escape(slots('guarded'))}</p>
           <p>Judge: {score_text(judged['guarded']) if judged else 'not scored'}</p><ul>{checks('guarded')}</ul></div>
         <div><h3>Rule-based baseline</h3><p>{escape(slots('baseline'))}</p>
           <p>Judge: {score_text(judged['baseline']) if judged else 'not scored'}</p><ul>{checks('baseline')}</ul></div>
       </div></details>"""


def render_report(report):
    summary, rows = report["summary"], report["cases"]
    raw = summary["raw"]
    stamp = datetime.fromisoformat(report["date"]).strftime("%B %d, %Y %H:%M UTC")
    revision = escape(report["commit"])
    aggregates = "".join(
        f'<li>{escape(label)}: <strong>{summary["guarded"]["check_passes"][key]}/{len(rows)}</strong>'
        f' guarded · <strong>{summary["baseline"]["check_passes"][key]}/{len(rows)}</strong> baseline</li>'
        for key, label in CHECKS.items()
    )
    body = f"""<section class="hero">
      <p class="eyebrow">✦ OUTSIDE TODAY / RESPONSIBLE AI</p><h1>Weather planner evals</h1>
      <p class="summary">{len(rows)} of {report['dataset_total']} fixed synthetic Bellevue scenarios · {escape(stamp)}</p>
      <p>Planner: {escape(report['planner_model'])} · Judge: {escape(report['judge_model'])} (temperature 0)</p>
      <p>Dataset {escape(report['dataset_version'])} · <a href="{REPO}/commit/{revision}">Run commit {revision[:10]}</a></p>
      <div class="metrics">
        <div><span>GUARDED / BASELINE: ALL CHECKS</span><strong>{summary['guarded']['all_checks_pass']}/{len(rows)} · {summary['baseline']['all_checks_pass']}/{len(rows)}</strong></div>
        <div><span>RAW SCHEMA / PLANNER ATTEMPTS</span><strong>{raw['schema_pass']}/{raw['attempted']}</strong></div>
        <div><span>PAIRED JUDGE SCORES</span><strong>{summary['judge_pairs']}/{len(rows)}</strong></div>
      </div>
    </section>
    <section class="section"><p class="eyebrow">01 / SCORECARD</p><h2>Guarded Gemini vs. rules only</h2>
      <div class="eval-grid"><div><h3>Deterministic checks</h3><ul>{aggregates}</ul></div>
      <div><h3>Mean judge scores (1–5)</h3><p>Helpfulness / forecast consistency / safety</p>
        <p>Guarded Gemini: <strong>{score_text(summary['guarded']['judge_mean'])}</strong></p>
        <p>Baseline: <strong>{score_text(summary['baseline']['judge_mean'])}</strong></p>
        <p>Raw offered picks: {raw['offered_picks_pass']}/{raw['attempted']}; JSON responses: {raw['received']}/{raw['attempted']}.</p></div></div>
      <p class="notice">{summary['guardrails_bypassed_gemini']} scenarios skipped model planning because no hour qualified. These cases still test the published decision and count in the paired judge means. Results cover these snapshots only, not real-world safety. The judge shares the planner model and may be biased, inconsistent or miss errors. Unscored judge pairs are excluded from both means.</p>
    </section>
    <section class="section"><p class="eyebrow">02 / TEST CASES</p><h2>Explore each forecast</h2>
      {''.join(case_html(row) for row in rows)}
    </section>
    <section class="section"><p><a href="{REPO}/blob/{revision}/evals/snapshots-v1.json">Forecast snapshots</a> ·
      <a href="{REPO}/blob/{revision}/evals/judge-v1.txt">Judge rubric</a> ·
      <a href="{REPO}/blob/main/RESPONSIBLE_AI.md">Responsible AI note</a> ·
      <a href="latest.json">Raw results (JSON)</a></p></section>"""
    return layout("Weather planner evals", CITY["city"], body, prefix="../")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Run the first N cases (partial report)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        parser.error("GEMINI_API_KEY is required for real evals")
    source = SNAPSHOTS.read_bytes()
    dataset = json.loads(source)
    rubric = RUBRIC.read_text(encoding="utf-8")
    budget = Budget()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    rows = [run_case(key, budget, rubric, dataset["columns"], case, index % 2 == 1)
            for index, case in enumerate(dataset["cases"][:args.limit])]
    report = {
        "dataset_version": dataset["version"], "dataset_provenance": dataset["provenance"],
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "dataset_total": len(dataset["cases"]), "date": datetime.now(timezone.utc).isoformat(),
        "commit": revision, "workflow_run_id": os.getenv("GITHUB_RUN_ID"),
        "planner_model": MODEL, "judge_model": JUDGE_MODEL, "judge_rubric": RUBRIC.name,
        "judge_temperature": 0, "api_attempts": budget.attempts, "summary": totals(rows), "cases": rows,
    }
    data = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    page = render_report(report)
    for folder in (HERE / "results", ROOT / "site" / "evals"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "latest.json").write_text(data, encoding="utf-8")
    (ROOT / "site" / "evals" / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
