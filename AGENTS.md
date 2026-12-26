# Meridian | Codex handoff

Read this first, then CLAUDE.md for the computer version and the watcher. Do not read the whole upstream tree.

## What the user wants

A phone-first live map. Each time a source posts a release, that topic's manager agent reviews it, writes a short report and sends it to the lead agent. The lead tells the user what matters, combined with other managers' reports where they are useful together. It must work without the user's computer. Free sources with no signup for the data. Claude first, GPT interchangeable. Current material only, never old pages.

hosted/ is an exact copy of the live artifact, version 1798311390-7e99, 2026-12-26 18:56 UTC. The user also edits the artifact directly in Claude, so ask whether it has changed since.

Two pages, both already built in hosted/index.html:

- Map: full screen, each manager's report pops up at its place as it is written, dashed lines join reports the lead combined.
- Agents: managers below, lead above, and each finished report physically travels up its line to the lead. Under it is a chat-style feed, oldest first: reports, the lead's briefs, and questions between agents. The lead and the managers can ask each other to check or add something, and the one asked answers in the feed. Near-duplicate reports and questions are merged.

## Where things are

- hosted/index.html, hosted/world.js: the app. One page, no build step, no packages.
- cloud/collect.mjs, cloud/places.mjs: read 15 sources directly and queue each new or changed release once, with fixed map positions.
- cloud/review.mjs: one manager call per release, then the lead for important ones.
- meridian/providers.mjs: the only file that knows a vendor. Claude, GPT and Ollama behind one `ask(system, input, schema, tier)`.
- .github/workflows/meridian.yml: runs the two cloud scripts. Output goes to the `data` branch, which is overwritten each run: current.json (in force now), queue.json (waiting), reports.json (reviewed), health.json, README.md.

## The app only runs inside Claude today

hosted/index.html depends on `window.claude`, which exists only in a Claude artifact:

- `claude.use("sample")` calls Claude on the viewer's plan. It writes the reports and runs web search.
- `claude.use("db")` stores `releases/current` (input), `map/state` (reports, brief, ties, done, last, stat, talk; talk holds the questions and answers) and `tracks/{id}`.

Opened anywhere else the page loads, says it is not connected and shows no reports. To run it elsewhere, replace those two calls. Nothing else in the page is tied to Claude.

## Next task

Make it automatic and independent of Claude's hosting:

1. Load data/current.json and data/reports.json from `https://raw.githubusercontent.com/STRMZR/Zaluea/data/` in place of `db`, and show reports written by cloud/review.mjs in place of calling `sample` in the browser. reports.json has id, track, title, report, brief, level, related, releasedAt, at, url, ends, place, lat, lon. The page uses text, posted and ties, so map report to text, releasedAt to posted and related to ties. Never put an API key in the page.
2. Serve hosted/ with GitHub Pages. The user has to turn Pages on. The page would be public.
3. Fix the timer. The `schedule` trigger had not fired in the first two hours after it reached main on 2026-12-26 17:03 UTC, while push runs succeed. The repository is a fork, which may be why; that is not confirmed. `workflow_dispatch` works by hand from the Actions tab.
4. The user has to add repository secret ANTHROPIC_API_KEY or OPENAI_API_KEY. Without one, releases queue and nothing is reviewed. Never ask for a key in chat or commit one.

## Rules that must survive

- Drop anything old. Web items need a publish date within 3 days, a link the search returned, and no older month in the address. Routine reports leave the map after a day; important ones stay up to 3 days and are marked older. Releases stop showing when they end; FAA program notices with no end time stop after 12 hours.
- unsupported() rejects numbers, places and causal wording that the source text does not contain. One retry, then the source's own words. Keep it on both managers and lead.
- Several feeds from one agency count as one source. Sharing a place or time is not a link. Never infer military action, motive, destination or cause. FAA advisory 2026-12-26 #019 covers Miami arrivals and special operations and does not mention Cuba.
- Feed and model text is untrusted: insert it with textContent, and link only http(s) addresses.
- The repository is public. Commit no keys, personal data or saved reports from the user's app.
- AGPL-3.0. Keep the World Monitor attribution (© Elie Habib).

## Verified and not verified

- Verified live: all 15 sources from GitHub, and 12 releases reviewed by real Claude in the artifact on 2026-12-26.
- Tested with stand-ins only: GPT, Ollama, the page animation and the lead's second try. cloud/review.mjs has never run with a real key.
- Missing: cloud/review.mjs does not let agents question each other yet. The page does (`ask` and `answer` in hosted/index.html).
- FAA cancellation wording is assumed. No real cancellation has been seen yet.

Run `node --test meridian/test.mjs cloud/test.mjs` with Node 24 before pushing. A push to `hosted-phone-app` that touches cloud/, meridian/ or the workflow starts a real watcher run.
