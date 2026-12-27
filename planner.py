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


ROOT = Path(__file__).resolve().parent
MODEL = "gemini-3.1-flash-lite"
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


def get_json(url, data=None, headers=None):
    request = Request(url, data=json.dumps(data).encode() if data is not None else None,
                      headers=headers or {})
    with urlopen(request, timeout=25) as response:
        return json.load(response)


def fetch_forecast(config, day):
    query = urlencode({
        "latitude": config["latitude"], "longitude": config["longitude"],
        "timezone": config["timezone"], "start_date": day, "end_date": day,
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "hourly": ",".join(FIELDS.values()), "daily": "sunrise,sunset",
    })
    return parse_forecast(get_json(f"https://api.open-meteo.com/v1/forecast?{query}"), day)


def parse_forecast(payload, day):
    daily, hourly = payload["daily"], payload["hourly"]
    index = daily["time"].index(str(day))
    sunrise, sunset = (datetime.fromisoformat(daily[key][index]) for key in ("sunrise", "sunset"))
    columns = [hourly[key] for key in FIELDS.values()]
    if any(len(values) != len(hourly["time"]) for values in columns):
        raise ValueError("Forecast hourly columns have different lengths")
    hours = []
    for stamp, *values in zip(hourly["time"], *columns):
        start = datetime.fromisoformat(stamp)
        if start.date() != day or not all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        ):
            continue
        hours.append(dict(zip(FIELDS, values), start=start))
    if not hours:
        raise ValueError("Forecast has no complete hours for the requested day")
    return {"sunrise": sunrise, "sunset": sunset, "hours": hours}


def end_time(hour):
    return hour["start"] + timedelta(hours=1)


def outdoor_options(forecast, activities, now):
    daylight = [
        hour for hour in forecast["hours"]
        if forecast["sunrise"] <= hour["start"] and end_time(hour) <= forecast["sunset"]
    ]
    remaining = [hour for hour in daylight if hour["start"] >= now]
    past = now >= forecast["sunset"]
    options = {}
    for activity in activities:
        _, _, ideal, gust_limit = ACTIVITIES[activity]
        suitable = [
            hour for hour in (daylight if past else remaining)
            if hour["code"] in (0, 1, 2, 3, 51, 53, 55, 61, 63, 80)
            and hour["rain"] < 70 and hour["gust"] < gust_limit
            and 32 <= hour["feels"] < 90
        ]
        ranked = sorted(suitable, key=lambda hour: (
            hour["rain"] * .45 + abs(hour["feels"] - ideal) + hour["gust"] * .7,
            hour["start"],
        ))
        options[activity] = {hour["start"].strftime("%H:%M"): hour for hour in ranked[:3]}
    return options, past


def weather_note(hour):
    return f"Feels like {hour['feels']:.0f}°F · {hour['rain']:.0f}% rain chance · gusts {hour['gust']:.0f} mph"


def outfit_for(feels):
    if feels < 40:
        return "Wear warm layers, a hat and gloves."
    if feels < 55:
        return "Wear a long-sleeve layer and a light jacket."
    if feels < 70:
        return "Wear breathable layers you can take off as you warm up."
    return "Wear lightweight, breathable clothes and bring water."


def make_plan(options, past):
    picks = {activity: next(iter(hours), None) for activity, hours in options.items()}
    chosen = [options[key][value] for key, value in picks.items() if value is not None]
    if past:
        summary = "Daylight has ended. The times below are today’s best forecast windows in review, not future slots."
    elif not chosen:
        summary = "No suitable full daylight hour remains in this forecast. An indoor session is the better option."
    else:
        summary = "Start with the forecast windows below, then check conditions again before heading out."
    return {
        "summary": summary,
        "picks": picks,
        "outfit": outfit_for(min(hour["feels"] for hour in chosen)) if chosen else
        "Check the feels-like temperature before choosing layers.",
        "source": "Rule-based forecast plan",
    }


def trim_text(value, limit):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[:limit - 1].rstrip() + "…"


def validate_model(result, options, fallback, past):
    if not isinstance(result, dict):
        raise ValueError("Gemini response is not a JSON object")
    raw_picks = result.get("picks")
    picks = fallback["picks"].copy()
    usable = 0
    rejected = 0
    if isinstance(raw_picks, dict):
        for activity, choices in options.items():
            if not choices:
                continue
            choice = raw_picks.get(activity)
            if isinstance(choice, str) and choice.strip() in choices:
                picks[activity] = choice.strip()
                usable += 1
            else:
                rejected += 1
    summary = "" if past or not any(options.values()) else trim_text(result.get("summary"), 160)
    outfit = trim_text(result.get("outfit"), 100) if any(options.values()) else ""
    if not (usable or summary or outfit):
        raise ValueError("Gemini returned no usable picks, summary or outfit")
    if rejected:
        logging.warning("Gemini supplied %s missing or invalid activity picks; kept forecast defaults", rejected)
    chosen = [options[key][value] for key, value in picks.items() if value is not None]
    return {
        "picks": picks,
        "summary": summary or fallback["summary"],
        "outfit": outfit or (outfit_for(min(hour["feels"] for hour in chosen))
                            if chosen else fallback["outfit"]),
        "source": "Gemini-assisted forecast plan",
    }


def gemini_plan(key, config, options, fallback, past):
    choices = {
        activity: {slot: {field: hour[field] for field in FIELDS} for slot, hour in hours.items()}
        for activity, hours in options.items()
    }
    prompt = (
        f"Plan outdoor activities in {config['city']}. Select only an offered HH:MM key per "
        "activity, or omit the activity if it has no choices. Favor low rain and gusts, "
        "and a comfortable feels-like temperature for the activity. Write a friendly "
        "summary (max 160 characters) and practical clothing tip (max 100 characters). "
        "Do not invent conditions, mention exact times in prose, or imply conditions are guaranteed. "
        f"Hours are {'in the past' if past else 'upcoming'}. Units: °F, mph, percent rain. "
        f"Options: {json.dumps(choices)}. Response: {{\"picks\": {{\"activity\": \"HH:MM\"}}, "
        "\"summary\": \"...\", \"outfit\": \"...\"}}."
    )
    response = get_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        {"contents": [{"parts": [{"text": prompt}]}],
         "generationConfig": {"responseMimeType": "application/json",
                              "thinkingConfig": {"thinkingLevel": "minimal"}}},
        {"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        parts = response["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    except (KeyError, IndexError, TypeError):
        raise ValueError("Gemini response has no readable candidate") from None
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("Gemini candidate is not valid JSON") from None
    return validate_model(result, options, fallback, past)


def clock(value):
    return value.strftime("%I:%M %p").lstrip("0")


def day_label(day):
    return day.strftime("%A, %B %d, %Y").replace(" 0", " ")


def layout(title, city, body):
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <meta name="theme-color" content="#16483e">
  <title>{escape(title)} | Outside Today</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <a class="skip" href="#main">Skip to content</a>
  <header class="top wrap">
    <a class="brand" href="index.html"><span aria-hidden="true">◈</span> Outside Today</a>
    <a class="nav" href="archive.html">Past plans <span aria-hidden="true">↗</span></a>
  </header>
  <main id="main" class="wrap">{body}</main>
  <footer class="wrap">Made for {escape(city)} · Forecast by
    <a href="https://open-meteo.com/">Open-Meteo</a> · Forecasts can change. Check local alerts before heading out.
  </footer>
</body>
</html>
"""


def render_plan(config, day, forecast, options, plan, past):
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
            time = f"{clock(hour['start'])} – {clock(end_time(hour))}"
            note = weather_note(hour)
        cards.append(f"""<li class="activity"><span class="icon" aria-hidden="true">{icon}</span>
          <div><h3>{label}</h3><p>{escape(note)}</p></div>
          <strong class="slot">{escape(time)}</strong></li>""")
    chosen = [options[key][value] for key, value in plan["picks"].items() if value]
    rain = max((hour["rain"] for hour in chosen), default=0)
    uv = max((hour["uv"] for hour in chosen), default=0)
    bring = []
    if rain >= 20:
        bring.append("Pack an umbrella for a walk or a rain shell for moving faster.")
    if uv >= 3:
        bring.append("Use sunscreen and bring sunglasses.")
    if not chosen:
        bring.append("Check rain and UV before stepping out.")
    elif not bring:
        bring.append("Selected hours have low rain chances and UV below 3.")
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
    </section>"""
    return layout(day_label(day), config["city"], body)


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


def main():
    parser = argparse.ArgumentParser(description="Turn a local forecast into a daily outdoor brief.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    parser.add_argument("--dry-run", action="store_true", help="Print the rule-based plan; do not write files or call Gemini")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    activities = config["activities"]
    if not activities or len(set(activities)) != len(activities) or any(key not in ACTIVITIES for key in activities):
        parser.error("activities must contain distinct keys from: " + ", ".join(ACTIVITIES))
    now = datetime.now(timezone.utc).astimezone(ZoneInfo(config["timezone"])).replace(tzinfo=None)
    try:
        forecast = fetch_forecast(config, now.date())
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        logging.error("Could not load today's Open-Meteo forecast (%s); no pages written", error)
        return 1
    options, past = outdoor_options(forecast, activities, now)
    fallback = make_plan(options, past)
    plan = fallback
    if not args.dry_run:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            logging.warning("GEMINI_API_KEY is not configured; publishing the rule-based forecast plan")
        elif any(options.values()):
            try:
                plan = gemini_plan(key, config, options, fallback, past)
            except (URLError, TimeoutError) as error:
                detail = f"HTTP {error.code}" if hasattr(error, "code") else type(error).__name__
                logging.warning("Gemini request failed (%s); using the rule-based plan", detail)
            except json.JSONDecodeError:
                logging.warning("Gemini API did not return JSON; using the rule-based plan")
            except ValueError as error:
                logging.warning("%s; using the rule-based plan", error)
        else:
            logging.info("No eligible outdoor windows; no Gemini request needed")
        publish(args.output, config, now.date(), render_plan(config, now.date(), forecast, options, plan, past))
    print(f"{config['city']} · {now.date()} · {plan['source']}")
    print(plan["summary"])
    for activity, slot in plan["picks"].items():
        print(f"{ACTIVITIES[activity][0]}: {slot or 'indoors suggested'}")
    print(plan["outfit"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
