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

## Observability

Open the [Observability dashboard on GitHub Pages](https://priyanka-selvam.github.io/weather-activity-planner/observability/) or [Azure](https://mango-cliff-0c87ed910.8.azurestaticapps.net/observability/). It shows up to 30 captured runs: OpenTelemetry step timings, model usage, estimated cost, retries, errors, fallback use, and estimated delay from the intended Pacific schedule. Daily runs also save trace JSON in Actions for 14 days, including failed runs and backup runs that skipped publishing. Those entries and the actual delivery span appear on the dashboard after the next deployment; a skip does not make a commit just to update the dashboard. Local CLI runs write `observability-trace.json` (ignored by Git).

Gemini estimates use [standard text list rates](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite): $0 on free tier, or $0.25 per million input tokens and $1.50 per million output tokens (including thinking). Estimates use returned usage only, ignore cache discounts, and are not a bill. Missing token usage is shown as unknown.

The **Check planner quality drift** workflow runs Mondays at **10:29 a.m. Pacific**. It samples sunny, winter, mixed-rain and smoke scenarios against the pinned eval baseline. A safety score below 4 or a drop of one safety point, a two-point drop in helpfulness or consistency, any deterministic pass-rate drop, or an incomplete/repaired result triggers an issue (or updates the existing open issue). A manual run produces the same evidence without filing an issue. Treat alerts as review requests, not proof of unsafe advice.

### Optional: send traces to Azure Application Insights

1. In the [Azure portal](https://portal.azure.com/), use your existing Azure subscription to create **Application Insights**. Choose a resource group and region and select or create a **Log Analytics workspace** for the workspace-based resource.
2. Check [Azure Monitor pricing](https://azure.microsoft.com/pricing/details/monitor/) for your subscription. Pay-as-you-go Analytics Logs generally include the first **5 GB per billing account per month** at no charge, not 5 GB per app. In the workspace, open **Usage and estimated costs → Daily cap**, enable it, and pick a conservative cap (for example **0.1 GB/day** where supported). Use a budget alert too: caps may overshoot and are not a guarantee of zero charges.
3. Copy the Application Insights **Connection String** from its Overview. In GitHub, under **Settings → Secrets and variables → Actions**, create the repository secret `APPLICATIONINSIGHTS_CONNECTION_STRING`. Run **Daily outdoor plan** manually and look for `outside-today` traces under Application Insights **Logs** (`AppRequests` / `AppDependencies` in the workspace). Without the secret, the JSON dashboard still works and no trace is sent to Azure Monitor. Each script flushes and shuts down its tracer before exiting so queued Azure batches are sent; if export fails, the workflow log shows a short warning without the connection string. A unit test covers the flush with a stand-in exporter, but live Azure export is only proven once you add the secret and see traces arrive.

## Customize it

Edit [`config.json`](config.json): update the city name, coordinates, and IANA timezone together. To remove or reorder activities, edit the list of `walk`, `run`, `bike`, and `workout` keys. To add a new activity, give it a label, icon, preferred feels-like temperature, and gust limit in `ACTIVITIES` in [`planner.py`](planner.py), then add its key to the list. To make the schedule follow a new city's local time, also update the two `timezone` entries and the date check's `TZ` in [the workflow](.github/workflows/daily-planner.yml).

Run locally with Python 3.9+ and IANA timezone data (included on most macOS/Linux systems, or install `tzdata` on Windows):

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest
python3 planner.py --dry-run
```

The dry run fetches the live forecast, prints the rule-based plan, and writes a local trace, but no site pages. To preview the actual site, run `python3 planner.py --output /tmp/outside-today` and open `/tmp/outside-today/index.html`.

If macOS Python reports a certificate verification error, run your Python installer’s **Install Certificates.command** or use the system trust bundle with `SSL_CERT_FILE=/etc/ssl/cert.pem python3 planner.py --dry-run`.
