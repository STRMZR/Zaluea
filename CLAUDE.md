# Meridian | Claude handoff

Build a private, no-signup civilian disruption monitor. Prefer official RSS, XML and public JSON. No paid feeds. Alert on material changes and cite original sources. Keep a clear distinction between observation, inference and unknown cause.

## Start here

Node 24, no packages or keys needed. Run `node meridian/start.mjs` and open http://127.0.0.1:8787/desk/. Keep the process running. Run `node --test meridian/test.mjs`. For the entire upstream dashboard see README. Do not spend context reading the entire upstream tree.

## Files

- meridian/feeds.mjs parses FAA ATCSCC lists and route remarks, NAS delays, Federal Register, government and news RSS, GDACS, NHC, ADSB.lol, Fintraffic, IMF PortWatch and five EIA weekly series. src/config/chokepoint-registry.ts is upstream.
- service.mjs schedules polling, backoff and local persistence (~/.meridian-local/history.json). /desk/data contains observations, /desk/context the evidence packet, /desk/history the latest 96 reviews, /desk/trail?id=… recent positions. No raw histories in Git.
- reviewer.mjs runs 15 fixed specialist filters feeding Aviation, Shipping, Petroleum, Weather and Government. Each manager can call local Ollama, followed by one lead world reviewer. Set MERIDIAN_MODEL to a locally installed chat model or off. Default selects first eligible installed model. Rules fallback is labeled. Reviews after 65 seconds and every 15 minutes or on request. Specialists are deterministic, not autonomous LLMs.
- index.html, app.js and style.css are the review UI. Notifications need an open tab and user consent. No remote push yet.

## Next

1. Verify end-to-end with real Ollama, constrain unsupported claims, preserve evidence versions and maintain persistent per-specialist hypotheses across cycles. IDs alone cannot prove a conclusion.
2. Add amendment/cancellation matching and more complete ATCSCC detail retrieval. Regression case 2026-12-26 #019 specifies Miami international arrival routing and special operations. It does not identify Cuba. Multiple FAA copies count as one source. Compare contemporaneous NAS delays, weather and independent official statements. Do not infer a destination or intent.
3. Add map overlays, durable mobile push and alert deduplication across notices. Backtest false positives and time to alert. Handle unavailable or delayed sources explicitly. GDACS timed out during one live cycle. Aircraft are samples around 12 hubs, live AIS is regional to Finland, 13 global passages have delayed counts only. Tanker class does not establish cargo.
4. Review remaining upstream branding on secondary pages, external account flows and native clients. Preserve copyright, AGPL terms and attribution. No deployment yet.
