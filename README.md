# Outside Today

Open the Bellevue outdoor brief on [GitHub Pages](https://priyanka-selvam.github.io/weather-activity-planner/) or [Azure Static Web Apps](https://mango-cliff-0c87ed910.8.azurestaticapps.net/). The page suggests when to go for a walk, run, bike ride, or outdoor workout, what to wear, and whether to pack rain gear or sunscreen. **Past plans** links to the daily archive.

## How the agent works

1. **Fetch:** [Open-Meteo](https://open-meteo.com/) supplies today's hourly forecast, modeled US AQI and daylight times. No weather API key is needed.
2. **Decide:** Python filters out hours that have started, fall outside daylight, or break the weather rules. Google Gemini (`gemini-3.1-flash-lite`) picks among the remaining forecast windows; Python generates the clothing, gear and safety advice from forecast data. If Gemini isn't configured or doesn't answer, Python picks from the same forecast and labels the result **Rule-based forecast plan**. If daylight has already ended, the page labels any windows as a recap.
3. **Publish:** GitHub Actions saves a dated page to `site/`, refreshes the homepage and archive, and deploys the same files to GitHub Pages and Azure Static Web Apps. The primary run is scheduled for **6:43 a.m. Pacific**, with a backup at **8:17 a.m. Pacific**. Both are off the hour, but GitHub can still delay either run. Scheduled runs skip if today's Pacific-date plan is already live on the configured hosts. If the plan is committed but a deployment is missing, the backup reuses it without calling Gemini. If the forecast cannot be fetched, the run fails without replacing the last published plan. If `AZURE_STATIC_WEB_APPS_API_TOKEN` is not set, only the Azure deployment is skipped.

## Turn on Gemini

In this repository, go to **Settings → Secrets and variables → Actions → New repository secret**. Name it `GEMINI_API_KEY` and paste your [Gemini API key](https://aistudio.google.com/apikey). You can reuse a Gemini key from another project, but the secret has to be added to this repo separately. Never put it in `config.json` or a commit.

To force a fresh plan, even if today's plan is already live, go to **Actions → Daily outdoor plan → Run workflow**, select `main`, and start the run. In a fork, enable Actions and set **Settings → Pages → Source** to **GitHub Actions** first. If you also configure Azure in a fork, update `AZURE_URL` in the daily workflow to your own site.

## Evals & Responsible AI

Read the [Responsible AI note](RESPONSIBLE_AI.md) and see the latest eval report on [GitHub Pages](https://priyanka-selvam.github.io/weather-activity-planner/evals/) or [Azure](https://mango-cliff-0c87ed910.8.azurestaticapps.net/evals/). Nine [original synthetic forecasts](evals/snapshots-v1.json) and three [safety regressions](evals/safety-regressions-v1.json) compare guarded Gemini with a rules-only baseline. The benchmarks use deterministic checks plus a [published 1–5 judge rubric](evals/judge-v1.txt). The judge is Gemini too, so treat its scores as directional, not independent review or proof of outdoor safety.

To run it, use **Actions → Evaluate outdoor planner → Run workflow** on `main`. The default runs all 12 snapshots; a positive limit publishes a labeled partial report. Locally, with `GEMINI_API_KEY` already set and the repository's history available, run `python3 -m evals.run --limit 2` (omit the flag for all cases). The runner paces requests and backs off on transient errors. This suite is separate from the unit tests and makes real paid-or-quota-counted Gemini requests; it does not run on the daily schedule. It writes `evals/results/latest.json` and `site/evals/`; the manual workflow commits both and publishes them using the usual deployment steps.

## Customize it

Edit [`config.json`](config.json): update the city name, coordinates, and IANA timezone together. To remove or reorder activities, edit the list of `walk`, `run`, `bike`, and `workout` keys. To add a new activity, give it a label, icon, preferred feels-like temperature, and gust limit in `ACTIVITIES` in [`planner.py`](planner.py), then add its key to the list. To make the schedule follow a new city's local time, also update the two `timezone` entries and the date check's `TZ` in [the workflow](.github/workflows/daily-planner.yml).

Run locally with Python 3.9+ and IANA timezone data (included on most macOS/Linux systems, or install `tzdata` on Windows):

```sh
python3 -m unittest
python3 planner.py --dry-run
```

The dry run fetches the live forecast, prints the rule-based plan, and writes nothing. To preview the actual site, run `python3 planner.py --output /tmp/outside-today` and open `/tmp/outside-today/index.html`.

If macOS Python reports a certificate verification error, run your Python installer’s **Install Certificates.command** or use the system trust bundle with `SSL_CERT_FILE=/etc/ssl/cert.pem python3 planner.py --dry-run`.
