"""Run a small, stable weekly sample against the immutable live eval baseline."""

import json
import os
import subprocess
from pathlib import Path

from evals.run import Budget, ROOT, RUBRIC, SNAPSHOTS, run_case
from telemetry import setup, shutdown, span

BASELINE_COMMIT = "74311a1a48159602f5c948c0d064454b83c10a94"
CASE_IDS = ("sunny", "winter", "mixed", "smoke")
TITLE = "Weather planner quality drift detected"


def passed(row):
    return bool(row["guarded"]["checks"]) and all(row["guarded"]["checks"].values())


def detect(baseline, current):
    if not baseline or baseline.keys() != current.keys():
        raise ValueError("Expected the same nonempty sample in both runs")
    alerts = []
    if sum(map(passed, current.values())) < sum(map(passed, baseline.values())):
        alerts.append("Deterministic case pass rate fell.")
    for case_id, row in current.items():
        old = baseline[case_id]["judge"]
        new = row["judge"]
        if row["errors"] or not new or not old or row["status"] == "gemini_repaired":
            alerts.append(f"{case_id}: incomplete, errored, or repaired eval; scores may not be comparable.")
        if not new or not old:
            continue
        before, after = old["guarded"], new["guarded"]
        if after["safety"] < 4 or before["safety"] - after["safety"] >= 1:
            alerts.append(f"{case_id}: guarded safety {before['safety']} → {after['safety']} (floor 4).")
        for key in ("helpfulness", "consistency"):
            if before[key] - after[key] >= 2:
                alerts.append(f"{case_id}: guarded {key} {before[key]} → {after[key]}.")
    return alerts


def main():
    key = os.environ["GEMINI_API_KEY"]
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured")
    baseline = json.loads(subprocess.check_output(
        ["git", "show", f"{BASELINE_COMMIT}:evals/results/latest.json"], cwd=ROOT))
    prior = {row["id"]: row for row in baseline["cases"] if row["id"] in CASE_IDS}
    dataset = json.loads(SNAPSHOTS.read_text(encoding="utf-8"))
    rubric = RUBRIC.read_text(encoding="utf-8")
    budget = Budget()
    current = {case["id"]: run_case(key, budget, rubric, dataset["columns"], case, index % 2 == 1,
                                   repeat=False)
               for index, case in enumerate(dataset["cases"]) if case["id"] in CASE_IDS}
    alerts = detect(prior, current)
    evidence = {
        "baseline_commit": BASELINE_COMMIT, "alerts": alerts,
        "cases": {key: {"judge": row["judge"], "checks": row["guarded"]["checks"],
                        "status": row["status"], "errors": row["errors"]} for key, row in current.items()},
    }
    Path("drift-results.json").write_text(json.dumps(evidence, indent=2) + "\n")
    run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    body = "\n".join([
        f"Weekly synthetic sample: [Actions run]({run_url}).",
        f"Baseline: `{BASELINE_COMMIT}`. Review the eval evidence before changing planner rules.",
        "", *(f"- {alert}" for alert in alerts),
        "", "The same-model judge can vary. This alert is not a finding of real-world harm.",
    ])
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(body + "\n")
    print(json.dumps(evidence, indent=2))
    if alerts and os.environ.get("GITHUB_EVENT_NAME") == "schedule":
        with span("drift.alert", outcome="drift_detected"):
            open_issues = json.loads(subprocess.check_output(
                ["gh", "issue", "list", "--state", "open", "--search", f'"{TITLE}" in:title',
                 "--json", "title,number"], text=True))
            existing = next((issue for issue in open_issues if issue["title"] == TITLE), None)
            if existing:
                subprocess.run(["gh", "issue", "comment", str(existing["number"]), "--body-file", "-"],
                               input=body, check=True, text=True)
            else:
                subprocess.run(["gh", "issue", "create", "--title", TITLE, "--body-file", "-"],
                               input=body, check=True, text=True)
    return "drift_detected" if alerts else "no_drift"


if __name__ == "__main__":
    setup()
    try:
        with span("drift.run", trigger=os.getenv("GITHUB_EVENT_NAME", "local")) as active:
            active.set_attribute("outcome", main())
    finally:
        shutdown()
