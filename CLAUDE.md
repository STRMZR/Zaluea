# Meridian | Claude handoff
**Current cloud status and next priorities: [CLAUDE-HANDOFF.md](CLAUDE-HANDOFF.md). Read this first.**

Build a private, no-signup civilian disruption monitor. Prefer official RSS, XML and public JSON. No paid feeds. Alert on material changes and cite original sources. Keep a clear distinction between observation, inference and unknown cause.

The hosted map app, the watcher and the current next task are described in AGENTS.md.

## Start here

Node 24, no packages or keys needed. Run `node meridian/start.mjs` and open http://127.0.0.1:8787/desk/. Keep the process running. Run `node --test meridian/test.mjs`. For the entire upstream dashboard see README. Do not spend context reading the entire upstream tree.

## Files

- meridian/feeds.mjs parses FAA ATCSCC lists and route remarks, NAS delays, Federal Register, government and news RSS, GDACS, NHC, ADSB.lol, Fintraffic, IMF PortWatch and five EIA weekly series. src/config/chokepoint-registry.ts is upstream.
- service.mjs schedules polling, backoff and local persistence (~/.meridian-local/history.json). /desk/data contains observations, /desk/context the evidence packet, /desk/history the latest 96 reviews, /desk/trail?id=… recent positions. No raw histories in Git.
- reviewer.mjs compile() runs the 15 fixed specialist filters (deterministic, not LLMs) and groups them into `tracks`: 8 built in plus up to 8 the user adds. One manager per track.
- agents.mjs is the framework. Lead dispatches managers with a focus question, each manager sees only its own track, lead synthesizes from their reports. Code forces priority 2+ changes through, drops unsupported wording, reuses reports when evidence is unchanged and falls back to labeled rules. Cap: MERIDIAN_MAX_CALLS (80 per UTC day). Runs 65 seconds after start, every 15 minutes, or on request.
- providers.mjs is the only file that knows a vendor: claude (`claude -p` on the signed-in plan, else ANTHROPIC_API_KEY; force the key with MERIDIAN_CLAUDE=api), gpt (OPENAI_API_KEY), ollama, off. Default order is that order. The app's Setup tab or MERIDIAN_AI picks one. Model overrides: MERIDIAN_CLAUDE_LEAD, MERIDIAN_CLAUDE_MANAGER, MERIDIAN_GPT_LEAD, MERIDIAN_GPT_MANAGER.
- phone/ is the installable web app at /desk/phone/. `npm run phone` listens on the home network and prints a pairing link. Unpaired devices get 401, unknown host names 403, the full dashboard stays on the computer. The key is in ~/.meridian-local/phone-key; delete it and restart to unpair every phone. Home-network traffic is plain HTTP. Optional push: MERIDIAN_NTFY=<random topic, 12+ characters> through ntfy.sh, no account; anyone with the topic name can read it.
- track.mjs holds state that outlives one review. relate() threads FAA notices by explicit ADVZY reference, else by same NAME or control element plus overlapping time (basis is stored; same-name matches are inferred). observe() versions the text behind each evidence ID (/desk/versions?id=…). hypothesize() keeps up to five open subjects per specialist with a rule-set status about reporting, never cause. alertsFor() sends one alert per subject, then only on a changed title, window, status or remarks. unsupported() rejects model text with numbers, places, names or causal words absent from its cited evidence; one retry, then rules.
- index.html, app.js and style.css are the desktop review UI. Its notifications need an open tab and user consent.

## Done 2026-12-26

- restore.sh failed on `git add` because upstream ignores CLAUDE.md. Fixed. Use Node 24 with npm 11; npm 10 rejects the lock file.
- Analytics (Umami at worldmonitor.app, Vercel) and the Pro banner are off in the patch. isAnalyticsOptedOut() always returns true.
- FAA, NAS and Federal Register count as one publisher. Links between them are priority 1 and say they are not corroboration.
- To change upstream files: edit in dashboard/, `git add -u src`, then regenerate with `git diff --cached --binary -- . ':!meridian' ':!CLAUDE.md' ':!public/favico' | gzip -9n > ../dashboard.patch.gz`. Edit meridian/ at the repo root, not the copy in dashboard/.

## Cloud watcher (no computer needed)

The public watcher in .github/workflows/meridian.yml uses no API secrets. It checks 15 feeds, queues changes and runs cloud/review.mjs. cloud/free.mjs extracts source text and sends high-priority choices to a CPU-only Qwen2.5-0.5B-Instruct Q4_K_M model. The model ranks quotes for managers and lead. It cannot invent new sentences. End-time questions are templates. No cross-source claim without an explicit reference. The earlier generative reviewRelease function is available for tests but is never selected by the scheduled watcher.

Run node --test meridian/test.mjs cloud/test.mjs. On Linux x64 use the workflow's pinned CPU dependency install and checksum-verified download to exercise inference. Without MERIDIAN_GGUF, or if installation, ranking or the daily selection budget fails, reports use source excerpts. usage.json counts local selections, not API fees. No model weights are committed. Keep the repository public and use standard hosted runners. Check Actions for actual scheduled runs. The public app reads current.json and reports.json from data. See hosted/README.md.

## Next

1. Run against real Claude, GPT and Ollama. All three were tested only with stand-ins. Measure how often unsupported() rejects sound text, then tune. It checks wording, so a grounded sentence can still be a wrong conclusion.
2. Confirm the FAA cancellation wording. CNX/CANCEL patterns are assumed: none of the 83 notices listed on 2026-12-26 by 14:01 UTC was a cancellation. Regression case #019 (Miami arrivals, special operations, no mention of Cuba) is in test.mjs. Do not infer a destination or intent.
3. Add map overlays. Try ntfy push on a real phone. Backtest false positives and time to alert. GDACS timed out during one live cycle. Aircraft are samples around 12 hubs, live AIS is regional to Finland, 13 global passages have delayed counts only. Tanker class does not establish cargo.
4. Review remaining upstream branding, external account flows and native clients. The dashboard still requests boundary overrides from maps.worldmonitor.app. Preserve copyright, AGPL terms and attribution. No deployment yet.
