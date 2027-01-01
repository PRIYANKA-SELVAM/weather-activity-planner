import argparse
import json
import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
from telemetry import MODEL, setup as setup_tracing, shutdown as shutdown_tracing, span, usage
from opentelemetry.trace import Status, StatusCode


ROOT = Path(__file__).resolve().parent
# Label, icon, preferred feels-like temperature, maximum gust (mph).
ACTIVITIES = {
    "walk": ("Walk", "🚶", 62, 30),
    "run": ("Run", "🏃", 54, 28),
    "bike": ("Bike ride", "🚲", 62, 22),
    "workout": ("Outdoor workout", "💪", 59, 28),
}
FIELDS = {
    "temperature": "temperature_2m",
    "feels": "apparent_temperature",
    "rain": "precipitation_probability",
    "code": "weather_code",
    "gust": "wind_gusts_10m",
    "uv": "uv_index",
}
CONTEXT_FIELDS = {"visibility": "visibility", "precipitation_mm": "precipitation"}
RAIN_GEAR, SUN_PROTECTION, MAX_AQI = 20, 3, 150
LIKELY_RAIN, SENSITIVE_AQI, HIGH_UV = 60, 100, 6
RAINY_CODES = (51, 53, 55, 61, 63, 80)
ELIGIBLE_CODES = (0, 1, 2, 3, *RAINY_CODES)
ALERTS = "https://www.weather.gov/alerts"
DAYLIGHT_MARGIN = timedelta(minutes=30)
LOW_VISIBILITY_METRES = 1609
ICE_CODES = (56, 57, 66, 67, 71, 73, 75, 77, 85, 86)


def get_json(url, data=None, headers=None):
    request = Request(url, data=json.dumps(data).encode() if data is not None else None,
                      headers=headers or {})
    with urlopen(request, timeout=25) as response:
        return json.load(response)


def fetch_forecast(config, day):
    location = {
        "latitude": config["latitude"], "longitude": config["longitude"],
        "timezone": config["timezone"], "start_date": day, "end_date": day,
    }
    query = urlencode({
        **location,
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "hourly": ",".join((*FIELDS.values(), *CONTEXT_FIELDS.values())), "daily": "sunrise,sunset",
    })
    forecast = parse_forecast(get_json(f"https://api.open-meteo.com/v1/forecast?{query}"), day)
    try:
        with span("open_meteo.air_quality"):
            query = urlencode({**location, "hourly": "us_aqi"})
            hourly = get_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{query}")["hourly"]
            if len(hourly["time"]) != len(hourly["us_aqi"]):
                raise ValueError("Air-quality columns have different lengths")
            readings = dict(zip(hourly["time"], hourly["us_aqi"]))
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        logging.warning("Air-quality forecast unavailable (%s); no outdoor windows will be recommended",
                        type(error).__name__)
        readings = {}
    for hour in forecast["hours"]:
        aqi = readings.get(hour["start"].isoformat(timespec="minutes"))
        hour["aqi"] = aqi if type(aqi) in (int, float) and math.isfinite(aqi) and aqi >= 0 else None
    return forecast


def parse_forecast(payload, day):
    daily, hourly = payload["daily"], payload["hourly"]
    index = daily["time"].index(str(day))
    sunrise, sunset = (datetime.fromisoformat(daily[key][index]) for key in ("sunrise", "sunset"))
    fields = {**FIELDS, **CONTEXT_FIELDS}
    columns = [hourly[key] for key in fields.values()]
    if any(len(values) != len(hourly["time"]) for values in columns):
        raise ValueError("Forecast hourly columns have different lengths")
    hours = []
    for stamp, *values in zip(hourly["time"], *columns):
        start = datetime.fromisoformat(stamp)
        if start.date() != day or not all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        ):
            continue
        hours.append(dict(zip(fields, values), start=start))
    if not hours:
        raise ValueError("Forecast has no complete hours for the requested day")
    return {"sunrise": sunrise, "sunset": sunset, "hours": hours}


def end_time(hour):
    return hour["start"] + timedelta(hours=1)


def potential_wet_surface(hour):
    return hour["code"] in (*RAINY_CODES, 65, 81, 82) or hour.get("precipitation_mm", 0) > 0


def hazards(hour, gust_limit=22):
    aqi = hour.get("aqi")
    causes = []
    if aqi is None:
        causes.append("missing air-quality data")
    elif aqi > MAX_AQI:
        causes.append("unhealthy air quality")
    if hour["feels"] >= 90 or hour["temperature"] >= 90:
        causes.append("heat")
    if (min(hour["feels"], hour["temperature"]) <= 32 or hour["code"] in ICE_CODES
            or hour["temperature"] <= 36 and potential_wet_surface(hour)):
        causes.append("freezing conditions or possible ice")
    if hour["rain"] >= LIKELY_RAIN or hour["code"] in (65, 81, 82):
        causes.append("heavy rain or high precipitation chance")
    if hour["gust"] >= gust_limit:
        causes.append("strong gusts")
    if hour["code"] in (95, 96, 99):
        causes.append("thunderstorms")
    if hour.get("visibility", math.inf) < LOW_VISIBILITY_METRES or hour["code"] in (45, 48):
        causes.append("low visibility")
    return causes


def inside_daylight_buffer(hour, forecast):
    return (hour["start"] >= forecast["sunrise"] + DAYLIGHT_MARGIN
            and end_time(hour) <= forecast["sunset"] - DAYLIGHT_MARGIN)


def outdoor_options(forecast, activities, now):
    daylight = [hour for hour in forecast["hours"] if inside_daylight_buffer(hour, forecast)]
    by_time = {hour["start"]: hour for hour in forecast["hours"]}
    remaining = [hour for hour in daylight if hour["start"] >= now]
    past = now >= forecast["sunset"]
    options = {}
    for activity in activities:
        _, _, ideal, gust_limit = ACTIVITIES[activity]
        suitable = [
            hour for hour in (daylight if past else remaining)
            if hour["code"] in ELIGIBLE_CODES and not hazards(hour, gust_limit)
            and not hazards(by_time.get(end_time(hour), hour), gust_limit)
            and not (activity == "bike" and potential_wet_surface(hour))
        ]
        ranked = sorted(suitable, key=lambda hour: (
            hour["rain"] * .45 + abs(hour["feels"] - ideal) + hour["gust"] * .7
            + max(0, hour["aqi"] - 50) * .3 + max(0, hour["uv"] - 5) * 1.5,
            hour["start"],
        ))
        options[activity] = {hour["start"].strftime("%H:%M"): hour for hour in ranked[:3]}
    return options, past


def weather_note(hour):
    return f"Feels like {hour['feels']:.0f}°F · {hour['rain']:.0f}% rain chance · gusts {hour['gust']:.0f} mph"


def activity_window(hour):
    return {"start": clock(hour["start"]), "end": clock(end_time(hour)), "forecast": weather_note(hour)}


def outfit_for(feels):
    if feels < 40:
        return "Wear warm layers, a hat and gloves."
    if feels < 55:
        return "Wear a long-sleeve layer and a light jacket."
    if feels < 70:
        return "Wear breathable layers you can take off as you warm up."
    return "Wear lightweight, breathable clothes and bring water."


def make_plan(options, past, picks=None, source="Rule-based forecast plan"):
    if picks is None:
        picks = {activity: next(iter(hours), None) for activity, hours in options.items()}
    chosen = [options[key][value] for key, value in picks.items() if value is not None]
    if past:
        summary = "Daylight has ended. The times below are today’s best forecast windows in review, not future slots."
    elif not chosen:
        summary = "No suitable full daylight hour remains in this forecast. An indoor session is the better option."
    else:
        summary = "Use the daylight windows below; check actual conditions before leaving and switch indoors if they worsen."
    return {
        "summary": summary,
        "picks": picks,
        "outfit": outfit_for(min(hour["feels"] for hour in chosen)) if chosen else
        "Check the feels-like temperature before choosing layers.",
        "umbrella": any(hour["rain"] >= RAIN_GEAR for hour in chosen),
        "sunscreen": any(hour["uv"] >= SUN_PROTECTION for hour in chosen),
        "source": source,
    }


def validate_model(result, options, fallback, past):
    raw_picks = result.get("picks") if isinstance(result, dict) else None
    if not isinstance(raw_picks, dict):
        raise ValueError("Gemini response has no picks object")
    picks = fallback["picks"].copy()
    usable = 0
    rejected = 0
    for activity, choices in options.items():
        if not choices:
            continue
        choice = raw_picks.get(activity)
        if isinstance(choice, str) and choice.strip() in choices:
            picks[activity] = choice.strip()
            usable += 1
        else:
            rejected += 1
    if not usable:
        raise ValueError("Gemini returned no usable picks")
    if rejected:
        logging.warning("Gemini supplied %s missing or invalid activity picks; kept forecast defaults", rejected)
    return make_plan(options, past, picks, "Gemini-assisted forecast plan")


def request_picks(key, config, options):
    choices = {
        activity: {slot: {field: hour[field] for field in (*FIELDS, *CONTEXT_FIELDS, "aqi") if field in hour}
                   for slot, hour in hours.items()}
        for activity, hours in options.items()
    }
    prompt = (
        f"Plan outdoor activities in {config['city']}. Select only an offered HH:MM key per "
        "activity, or omit the activity if it has no choices. The shortlist is set by "
        "non-negotiable weather and daylight rules. Prefer lower exposure to cold, heat, rain, "
        "gusts, high UV and pollution (prefer US AQI at or below 100), especially for running "
        "or biking; use an earlier slot when "
        "conditions are otherwise comparable. Do not shift, extend, or invent an hour. "
        "Do not give prose, gear, warnings or safety assurances; code supplies those. "
        "Units: °F, mph, percent rain, US AQI, visibility in metres, precipitation in mm. "
        "Return only a picks object with activity keys and five-character HH:MM values. "
        f"Options: {json.dumps(choices)}. Response: {{\"picks\": {{\"activity\": \"HH:MM\"}}}}."
    )
    return gemini_json(key, MODEL, prompt, 256)


def gemini_json(key, model, prompt, max_tokens):
    with span("gemini.call", model=model) as active:
        return _gemini_json(key, model, prompt, max_tokens, active)


def _gemini_json(key, model, prompt, max_tokens, active):
    response = get_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"contents": [{"parts": [{"text": prompt}]}],
         "generationConfig": {"responseMimeType": "application/json",
                              "temperature": 0, "maxOutputTokens": max_tokens,
                              "thinkingConfig": {"thinkingLevel": "minimal"}}},
        {"Content-Type": "application/json", "x-goog-api-key": key},
    )
    if isinstance(response, dict):
        usage(active, model, response.get("usageMetadata"))
    try:
        parts = response["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    except (KeyError, IndexError, TypeError):
        raise ValueError("Gemini response has no readable candidate") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("Gemini candidate is not valid JSON") from None


def clock(value):
    return value.strftime("%I:%M %p").lstrip("0")


def day_label(day):
    return day.strftime("%A, %B %d, %Y").replace(" 0", " ")


def layout(title, city, body, prefix="", eval_link=False):
    eval_nav = f'<a class="nav" href="{prefix}evals/index.html">AI evals</a>' if eval_link else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <meta name="theme-color" content="#16483e">
  <title>{escape(title)} | Outside Today</title>
  <link rel="stylesheet" href="{prefix}styles.css">
</head>
<body>
  <a class="skip" href="#main">Skip to content</a>
  <header class="top wrap">
    <a class="brand" href="{prefix}index.html"><span aria-hidden="true">◈</span> Outside Today</a>
    <nav class="nav-links" aria-label="Site">{eval_nav}
      <a class="nav" href="{prefix}observability/index.html">Observability</a>
      <a class="nav" href="{prefix}archive.html">Past plans <span aria-hidden="true">↗</span></a>
    </nav>
  </header>
  <main id="main" class="wrap">{body}</main>
  <footer class="wrap">Made for {escape(city)} · Forecast by
    <a href="https://open-meteo.com/">Open-Meteo</a> · Forecasts can change. Check <a href="{ALERTS}">official alerts</a>.
  </footer>
</body>
</html>
"""


def risk_notice(forecast):
    times = {}
    for hour in forecast["hours"]:
        if forecast["sunrise"] <= hour["start"] < forecast["sunset"]:
            for cause in hazards(hour):
                times.setdefault(cause, []).append(hour["start"])
    flags = []
    for cause in sorted(times):
        starts = sorted(times[cause])
        if all(later - earlier == timedelta(hours=1) for earlier, later in zip(starts, starts[1:])):
            span = clock(starts[0]) if len(starts) == 1 else f"{clock(starts[0])}–{clock(starts[-1] + timedelta(hours=1))}"
        else:
            span = ", ".join(clock(start) for start in starts)
        flags.append(f"{cause} ({span})")
    return f"Forecast flags today: {'; '.join(flags)}." if flags else ""


def safety_advice(forecast, chosen):
    """Derive actionable precautions from selected hours and the forecast, never model text."""
    notes = []
    daylight = [hour for hour in forecast["hours"]
                if forecast["sunrise"] <= hour["start"] < forecast["sunset"]]
    flags = {cause for hour in daylight for cause in hazards(hour)}
    if "freezing conditions or possible ice" in flags:
        notes.append("Skip icy paths and move indoors if ice is possible on your route. Use traction footwear on untreated surfaces only for necessary walking.")
    if "low visibility" in flags:
        notes.append("Skip outdoor exercise in fog or poor visibility. Lights and reflective gear help on necessary trips but do not make a workout safe.")
    if (forecast["sunset"] - forecast["sunrise"] < timedelta(hours=10)
            or any(forecast["sunset"] - end_time(hour) <= timedelta(hours=1) for hour in chosen)):
        notes.append(f"Daylight ends at {clock(forecast['sunset'])}. Finish before dusk; if delayed, switch indoors. Carry a light and wear reflective gear on any necessary low-light trip.")
    if any(hour["feels"] <= 45 for hour in chosen):
        notes.append("Cold or wind chill: add an insulating layer, a windproof shell and gloves. Start with a short session near shelter, or go indoors if you can't stay warm.")
    if chosen and any("heavy rain or high precipitation chance" in hazards(hour) or potential_wet_surface(hour)
                      or hour["rain"] >= RAIN_GEAR for hour in daylight):
        notes.append("Paths may stay wet after rain, even in a drier window. Avoid puddles and slick surfaces; skip the ride or move indoors if traction or visibility is poor. If it is still raining when you head out, wait or switch indoors.")
    if "strong gusts" in flags:
        notes.append("Avoid exposed routes in strong gusts; switch indoors if winds pick up.")
    peak = max(daylight, key=lambda hour: hour["uv"], default=None)
    if peak is not None and peak["uv"] >= HIGH_UV:
        notes.append(f"UV peaks at {peak['uv']:.0f} around {clock(peak['start'])}. If you are out from late morning to mid-afternoon, use sunscreen, a hat and sunglasses, and favor shade.")
    if any(hour["feels"] >= 70 for hour in chosen) or chosen and any(hour["feels"] >= 75 for hour in daylight):
        notes.append("Warm conditions: bring water and drink before you are thirsty. Slow down or stop if you feel dizzy, nauseated or overheated.")
    sensitive = [hour["aqi"] for hour in chosen if hour.get("aqi") is not None and hour["aqi"] > SENSITIVE_AQI]
    if sensitive:
        notes.append(f"Air quality in a suggested window reaches US AQI {max(sensitive):.0f}, unhealthy for sensitive groups. If you have asthma or a heart or lung condition, or are older or a child, keep it light or go indoors.")
    if chosen and "unhealthy air quality" in flags:
        notes.append("Air quality is worse at other hours. Stay within the suggested window and go indoors if you notice smoke or breathing discomfort.")
    return notes


def render_plan(config, day, forecast, options, plan, past, eval_link=False):
    days_hours = forecast["hours"]
    low, high = (select(hour["temperature"] for hour in days_hours) for select in (min, max))
    daylight = f"{clock(forecast['sunrise'])} – {clock(forecast['sunset'])}"
    cards = []
    for activity, key in sorted(plan["picks"].items(), key=lambda item: item[1] or "99:99"):
        label, icon, _, _ = ACTIVITIES[activity]
        if key is None:
            time = "Indoors suggested"
            note = "No suitable daylight hour in this plan."
        else:
            hour = options[activity][key]
            window = activity_window(hour)
            time = f"{window['start']} – {window['end']}"
            note = window["forecast"]
        cards.append(f"""<li class="activity"><span class="icon" aria-hidden="true">{icon}</span>
          <div><h3>{label}</h3><p>{escape(note)}</p></div>
          <strong class="slot">{escape(time)}</strong></li>""")
    chosen = [options[key][value] for key, value in plan["picks"].items() if value]
    bring = []
    if plan["umbrella"]:
        bring.append("Pack an umbrella for a walk or a rain shell for moving faster.")
    if plan["sunscreen"]:
        bring.append("Use sunscreen and bring sunglasses.")
    if not chosen:
        bring.append("Check rain and UV before stepping out.")
    elif not bring:
        bring.append("Selected hours have low rain chances and UV below 3.")
    risk = risk_notice(forecast)
    risk_html = f'<p class="notice">{escape(risk)}</p>' if risk else ""
    advice = safety_advice(forecast, chosen)
    precautions = ("<section class='section'><p class='eyebrow'>03 / SAFETY</p><h2>Weather precautions</h2>"
                   "<ul class='notice precautions'>" + "".join(f"<li>{escape(note)}</li>" for note in advice)
                   + "</ul></section>") if advice else ""
    provenance = "AI-assisted plan" if plan["source"].startswith("Gemini") else "Rule-based plan"
    body = f"""
    <section class="hero">
      <p class="eyebrow">✦ THE DAILY OUTDOOR BRIEF · {escape(config['city'])}</p>
      <h1>Outside today</h1>
      <p class="date">{escape(day_label(day))}</p>
      <p class="summary">{escape(plan['summary'])}</p>
      <div class="metrics">
        <div><span>DAILY LOW / HIGH</span><strong>{low:.0f}° / {high:.0f}°F</strong></div>
        <div><span>LOCAL DAYLIGHT</span><strong>{daylight}</strong></div>
      </div>
    </section>
    <p class="notice">{provenance}: Forecasts change; check <a href="{ALERTS}">official alerts</a> before heading out.</p>
    {risk_html}
    <section class="section">
      <p class="eyebrow">01 / MOVE</p>
      <div class="section-head"><h2>{'Daytime in review' if past else 'Best windows'}</h2>
        <span class="badge">{escape(plan['source'])}</span></div>
      <ul class="timeline">{''.join(cards)}</ul>
    </section>
    <section class="section">
      <p class="eyebrow">02 / GET READY</p>
      <h2>{'Gear for these conditions' if past else 'Before you go'}</h2>
      <div class="gear">
        <div class="tip"><span class="icon" aria-hidden="true">🧥</span><h3>What to wear</h3><p>{escape(plan['outfit'])}</p></div>
        <div class="tip"><span class="icon" aria-hidden="true">🎒</span><h3>What to bring</h3><p>{escape(' '.join(bring))}</p></div>
      </div>
    </section>
    {precautions}"""
    return layout(day_label(day), config["city"], body, eval_link=eval_link)


def publish(output, config, day, page):
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{day}.html").write_text(page, encoding="utf-8")
    dates = sorted(
        (datetime.strptime(path.stem, "%Y-%m-%d").date() for path in output.glob("*.html")
         if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem)), reverse=True,
    )
    latest = output / f"{dates[0]}.html"
    (output / "index.html").write_text(latest.read_text(encoding="utf-8"), encoding="utf-8")
    links = "".join(
        f'<li><a href="{date}.html">{escape(day_label(date))}<span aria-hidden="true">↗</span></a></li>'
        for date in dates
    )
    archive = f"""<section class="hero"><p class="eyebrow">✦ THE DAILY OUTDOOR BRIEF</p>
        <h1>Past plans</h1><p class="summary">A look back at previous outdoor briefs.</p></section>
        <section class="section"><h2>Daily archive</h2><ul class="archive">{links}</ul></section>"""
    (output / "archive.html").write_text(layout("Past plans", config["city"], archive), encoding="utf-8")
    styles = ROOT / "styles.css"
    (output / styles.name).write_bytes(styles.read_bytes())


def run_planner(active):
    parser = argparse.ArgumentParser(description="Turn a local forecast into a daily outdoor brief.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    parser.add_argument("--dry-run", action="store_true", help="Print the rule-based plan; do not write site pages or call Gemini")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    activities = config["activities"]
    if not activities or len(set(activities)) != len(activities) or any(key not in ACTIVITIES for key in activities):
        parser.error("activities must contain distinct keys from: " + ", ".join(ACTIVITIES))
    now = datetime.now(timezone.utc).astimezone(ZoneInfo(config["timezone"])).replace(tzinfo=None)
    try:
        with span("open_meteo.fetch"):
            forecast = fetch_forecast(config, now.date())
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        active.set_attributes({"outcome": "failure", "error_type": type(error).__name__})
        active.set_status(Status(StatusCode.ERROR))
        logging.error("Could not load today's Open-Meteo forecast (%s); no pages written", error)
        return 1
    options, past = outdoor_options(forecast, activities, now)
    with span("rules.fallback"):
        fallback = make_plan(options, past)
    plan = fallback
    if not args.dry_run:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            logging.warning("GEMINI_API_KEY is not configured; publishing the rule-based forecast plan")
        elif any(options.values()):
            try:
                picks = request_picks(key, config, options)
                with span("gemini.validate"):
                    plan = validate_model(picks, options, fallback, past)
            except (URLError, TimeoutError) as error:
                detail = f"HTTP {error.code}" if hasattr(error, "code") else type(error).__name__
                logging.warning("Gemini request failed (%s); using the rule-based plan", detail)
            except json.JSONDecodeError:
                logging.warning("Gemini API did not return JSON; using the rule-based plan")
            except ValueError as error:
                logging.warning("%s; using the rule-based plan", error)
        else:
            logging.info("No eligible outdoor windows; no Gemini request needed")
        page = render_plan(config, now.date(), forecast, options, plan, past,
                           eval_link=(args.output / "evals/index.html").is_file())
        with span("site.render"):
            publish(args.output, config, now.date(), page)
    active.set_attributes({"fallback": plan is fallback,
                           "outcome": "dry_run" if args.dry_run else "generated"})
    print(f"{config['city']} · {now.date()} · {plan['source']}")
    print(plan["summary"])
    for activity, slot in plan["picks"].items():
        print(f"{ACTIVITIES[activity][0]}: {slot or 'indoors suggested'}")
    print(plan["outfit"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    setup_tracing()
    try:
        with span("planner.run", trigger=os.getenv("GITHUB_EVENT_NAME", "local")) as active:
            result = run_planner(active)
    finally:
        shutdown_tracing()
    raise SystemExit(result)
