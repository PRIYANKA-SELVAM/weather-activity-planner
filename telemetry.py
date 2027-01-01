"""Allowlisted OpenTelemetry traces for the planner and its CI jobs."""

import argparse
import atexit
import json
import logging
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from uuid import uuid4
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

TRACE_FILE = Path(os.getenv("TRACE_FILE", "observability-trace.json"))
PACIFIC = ZoneInfo("America/Los_Angeles")
SCHEDULES = {"43 6 * * *": (6, 43), "17 8 * * *": (8, 17)}
MODEL = "gemini-3.1-flash-lite"
RATES = (.25, 1.50)  # USD per million standard text tokens; output includes thinking.
RUN_KEY = "-".join((os.getenv("GITHUB_RUN_ID", uuid4().hex), os.getenv("GITHUB_RUN_ATTEMPT", "1")))
ALLOWED = {
    "run", "trigger", "model", "fallback", "outcome", "delay_s", "intended_at",
    "input_tokens", "output_tokens", "thinking_tokens", "free_usd", "paid_usd", "retry",
    "http_status", "error_type",
}


class JsonExporter(SpanExporter):
    def export(self, spans):
        existing = json.loads(TRACE_FILE.read_text()) if TRACE_FILE.exists() else []
        for span in spans:
            existing.append({
                "name": span.name, "trace_id": f"{span.context.trace_id:032x}",
                "span_id": f"{span.context.span_id:016x}",
                "parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
                "start_ns": span.start_time, "end_ns": span.end_time,
                "status": span.status.status_code.name,
                "attributes": {key: value for key, value in span.attributes.items() if key in ALLOWED},
            })
        TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = TRACE_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        temporary.replace(TRACE_FILE)
        return SpanExportResult.SUCCESS


_provider = None


class _ReportingExporter(SpanExporter):
    """Delegates to another exporter and reports failed batches without exposing configuration."""

    def __init__(self, exporter, label):
        self._exporter, self._label = exporter, label

    def export(self, spans):
        result = self._exporter.export(spans)
        if result is not SpanExportResult.SUCCESS:
            logging.warning("%s trace export failed for %d spans", self._label, len(spans))
        return result

    def shutdown(self):
        self._exporter.shutdown()

    def force_flush(self, timeout_millis=30000):
        return self._exporter.force_flush(timeout_millis)


def setup():
    global _provider
    shutdown()
    # Explicit shutdown below flushes queued Azure batches before this short-lived process exits.
    _provider = TracerProvider(resource=Resource({"service.name": "outside-today"}), shutdown_on_exit=False)
    _provider.add_span_processor(SimpleSpanProcessor(JsonExporter()))
    atexit.register(shutdown)
    connection = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if connection:
        try:
            from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter

            _provider.add_span_processor(BatchSpanProcessor(_ReportingExporter(
                AzureMonitorTraceExporter(connection_string=connection, disable_offline_storage=True),
                "Azure Monitor")))
        except (ImportError, ValueError):
            logging.warning("Azure trace export is unavailable; JSON trace export remains active")


def shutdown(timeout_millis=15000):
    """Flush every span processor and stop the provider; safe to call more than once."""
    global _provider
    provider, _provider = _provider, None
    if provider is None:
        return
    if not provider.force_flush(timeout_millis):
        logging.warning("Timed out flushing traces after %d ms", timeout_millis)
    provider.shutdown()


@contextmanager
def span(name, *, start_ns=None, **attributes):
    tracer = _provider.get_tracer("outside-today") if _provider else trace.get_tracer("outside-today")
    with tracer.start_as_current_span(
        name, attributes={"run": RUN_KEY, **attributes}, start_time=start_ns,
        record_exception=False, set_status_on_exception=False,
    ) as active:
        try:
            yield active
        except Exception as error:
            active.set_attribute("error_type", type(error).__name__)
            if isinstance(error, HTTPError):
                active.set_attribute("http_status", error.code)
            active.set_status(Status(StatusCode.ERROR))
            raise


def usage(active, model, metadata):
    if not isinstance(metadata, dict):
        return
    counts = [metadata.get(field, default) for field, default in (
        ("promptTokenCount", None), ("candidatesTokenCount", None), ("thoughtsTokenCount", 0))]
    if not all(type(value) is int and value >= 0 for value in counts):
        return
    inputs, outputs, thinking = counts
    active.set_attributes({"input_tokens": inputs, "output_tokens": outputs, "thinking_tokens": thinking})
    if model == MODEL:
        active.set_attributes({"free_usd": 0.0, "paid_usd": (inputs * RATES[0] + (outputs + thinking) * RATES[1]) / 1e6})


def schedule_delay(cron, created, started):
    if cron not in SCHEDULES:
        return {}
    hour, minute = SCHEDULES[cron]
    local = created.astimezone(PACIFIC)
    intended = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if intended > local:
        intended -= timedelta(days=1)
    return {"intended_at": intended.isoformat(), "delay_s": round((started - intended).total_seconds())}


def recent_runs(spans):
    by_run = {}
    for item in spans:
        by_run.setdefault(item["attributes"]["run"], {})[item["span_id"]] = item
    return [sorted(items.values(), key=lambda row: row["start_ns"])
            for items in sorted(by_run.values(), key=lambda items: max(s["end_ns"] for s in items.values()),
                                reverse=True)[:30]]


def render_dashboard(output, sources):
    from planner import layout

    traces = [span for path in sources if path.is_file() for span in json.loads(path.read_text())]
    runs = recent_runs(traces)
    output.mkdir(parents=True, exist_ok=True)
    (output / "traces.json").write_text(json.dumps([s for run in runs for s in run], indent=2) + "\n")
    cards, trend = [], []
    for run in runs:
        attrs = [s["attributes"] for s in run]
        total = lambda key: sum(a.get(key, 0) for a in attrs)
        duration = (max(s["end_ns"] for s in run) - run[0]["start_ns"]) / 1e9
        delay = next((a["delay_s"] for a in attrs if "delay_s" in a), None)
        event = next((a["trigger"] for a in attrs if "trigger" in a), "local")
        outcome = next((a["outcome"] for a in reversed(attrs) if "outcome" in a), "not recorded")
        timestamp = datetime.fromtimestamp(run[0]["start_ns"] / 1e9, timezone.utc).strftime("%b %d %H:%M UTC")
        failures = sum(s["status"] == "ERROR" for s in run)
        paid = f"${total('paid_usd'):.6f}" if any("paid_usd" in a for a in attrs) else "—"
        latency = f"{duration:.2f} s"
        delay_text = "—" if delay is None else f"{delay / 60:.1f} min"
        trend.append(f"<tr><th scope='row'>{timestamp}</th><td>{latency}</td><td>{paid}</td><td>{delay_text}</td></tr>")
        steps = "".join(
            f"<li>{escape(s['name'])}: {(s['end_ns'] - s['start_ns']) / 1e6:.1f} ms"
            f"{' (error)' if s['status'] == 'ERROR' else ''}</li>" for s in run
        )
        models = ", ".join(sorted({a["model"] for a in attrs if "model" in a})) or "—"
        retries = sum(a.get("retry", 0) > 0 for a in attrs)
        tokens = (f"{total('input_tokens')} input / {total('output_tokens')} output / "
                  f"{total('thinking_tokens')} thinking tokens" if any("input_tokens" in a for a in attrs)
                  else "No token usage reported")
        cards.append(f"""<details class="eval-case"><summary>{timestamp} · {escape(event)} · {escape(outcome)}</summary>
          <p>Run {escape(attrs[0]['run'])} · {escape(models)} · {failures} error spans · {retries} retries
          · fallback {'used' if any(a.get('fallback') for a in attrs) else 'not recorded as used'}.</p>
          <p>{tokens}.
          Estimated Gemini cost: {'$0.00' if paid != '—' else '—'} free tier · {paid} paid tier.</p><ul>{steps}</ul></details>""")
    body = f"""<section class="hero"><p class="eyebrow">✦ OUTSIDE TODAY / OPERATIONS</p>
      <h1>Observability</h1><p class="summary">OpenTelemetry traces from the {len(runs)} most recent captured runs.</p></section>
      <section class="section"><h2>Latency and cost trends</h2><table class="eval-table">
        <thead><tr><th>Run start</th><th>Elapsed</th><th>Paid estimate</th><th>Schedule delay</th></tr></thead>
        <tbody>{''.join(reversed(trend))}</tbody></table>
      <p class="notice">Elapsed time is the observed span window, not total GitHub runner time. Schedule delay is
      estimated from the most recent matching Pacific cron before GitHub created the run, measured to its run start.
      Manual runs have no scheduled delay. Cost uses returned usage only; missing usage and retries can undercount,
      and these are list-price estimates, not invoices. Current delivery results appear after the next deployment.</p></section>
      <section class="section"><h2>Recent runs</h2>{''.join(cards)}<p><a href="traces.json">Raw trace JSON</a></p></section>"""
    (output / "index.html").write_text(layout("Observability", "Bellevue, WA", body, prefix="../"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument("name", choices=("schedule.check", "site.deploy", "drift.result"))
    record.add_argument("outcome")
    record.add_argument("start", type=int)
    record.add_argument("--cron", default="")
    record.add_argument("--created")
    record.add_argument("--started")
    dashboard = commands.add_parser("dashboard")
    dashboard.add_argument("previous", type=Path, nargs="*")
    args = parser.parse_args()
    if args.command == "dashboard":
        output = Path("site/observability")
        render_dashboard(output, [output / "traces.json", *args.previous, TRACE_FILE])
        return
    if not re.fullmatch(r"[a-z_]+", args.outcome):
        parser.error("outcome must be a fixed status word")
    setup()
    delay = schedule_delay(args.cron, *(datetime.fromisoformat(value.replace("Z", "+00:00"))
                                      for value in (args.created, args.started))) if args.created and args.started else {}
    try:
        with span(args.name, start_ns=min(args.start, time.time_ns()), outcome=args.outcome,
                  trigger=os.getenv("GITHUB_EVENT_NAME", "local"), **delay) as active:
            if args.outcome in {"failure", "cancelled", "unavailable"}:
                active.set_status(Status(StatusCode.ERROR))
    finally:
        shutdown()


if __name__ == "__main__":
    main()
