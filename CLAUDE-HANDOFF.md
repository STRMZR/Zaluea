# Meridian | Start here (2026-12-26, 19:21 UTC)

Goal: a $0 phone-first public civilian disruption monitor that keeps working with the user's computer off. Preserve the Map and Agents layout, animations, report replay, questions and source links. No paid services, credentials in the browser, or requirement for a student account.

Live: https://strmzr.github.io/Zaluea/ · main is authoritative. hosted-phone-app is old. The original AGENTS.md describes the earlier Claude artifact. Its migration checklist is superseded by this file. Keep the safety and freshness rules.

## Current implementation

- hosted/index.html + data.mjs + world.js run independently of Claude. gh-pages publishes hosted/ at branch root. Refresh that branch after UI changes. App reads data/current.json and reports.json via raw GitHub with a Contents API fallback. Track matches existing reports on-device.
- .github/workflows/meridian.yml → cloud/collect.mjs → cloud/review.mjs → data branch. No provider secrets. Free standard public Linux runner. The workflow replaces data every run. Never commit watcher output to main.
- cloud/free.mjs + cloud/cpu/model.mjs use Qwen2.5 0.5B Instruct Q4_K_M via llama.cpp to select source excerpts for priority manager and lead reports. Routine reports and model failures use source text. The current questions are end-time templates. This is not open-ended agent reasoning. Paid provider code is dormant. Keep it off.
- cloud/plain.mjs (no model, no cost) turns coded notices into plain sentences from parsed fields and unbroken source quotes, sets importance (hour-plus average delay, ground stop or priority 2+), and adds questions, answers and same-airport links that a source field supports. hosted/data.mjs lead() writes the combined brief from those reports. Two FAA lists count as one source.
- FAA details read the free text of informational notices (the live page has no MESSAGE label inside <PRE>, just the lines after EVENT TIME and CONSTRAINED FACILITIES) and the program, event or effective period. Each notice's detail page is fetched once (`read:3`); raise that number after changing the parser.
- Verified push run 51996217379 checked 15/15 feeds and published 86 reports, 9 Qwen-ranked and 77 rules. Local 84-item benchmark took 32 seconds after installation. Model-free fallback processed all 84. All 24 Node tests pass.

- cloud/read.mjs: the lead picks news headlines worth reading (interest() score 2+, last 24 hours, up to 4 per run). Its manager reads the full article, then the lead reads it and asks for the first thing the manager's line leaves out. Only sites in the feed list whose robots.txt allows it (Maritime Executive, White House, US DOT). BBC pages are not opened, only its feed summary is used, until its rules are confirmed. Article text stays in memory. Only a word count and up to two short attributed quotes are published. Failed pages get three tries.

- cloud/pins.mjs: the lead pins up to 5 key stories (news that names both a transport or energy subject and an event, plus orange or red alerts) and saves them to data/pins.json. Every run checks all current headlines against each pin. Links state exactly what is shared (place, group, topic) and never claim a connection. "Similar event elsewhere" links do not keep a pin alive. A pin ends three days after its latest related news, 14 days at most. Headlines related to a pin get priority for full reading. The app shows a map marker, a list in the lead sheet and a row on Agents that opens the story's thread. Pin coordinates are fixed country or sea points.

## Next, in priority order

1. Unattended scheduling works since 2026-12-26 21:50 UTC. GitHub's own schedule never fired (many public reports of this in December 2026), so a free cron-job.org job named Meridian watcher starts the workflow every 10 minutes through workflow_dispatch. It signs in with the owner's fine-grained GitHub token (Actions on this repo only), stored only at cron-job.org. When the token expires the runs stop: the owner makes a new one and pastes it into that job. Never ask for the token, print it or commit it. Do not build a self-restarting workflow or leave the fork network.
2. FAA wording, questions and the combined brief are done for the notice types seen on 2026-12-26 (cloud/plain.mjs). Left: a real cancellation, operations plans and hotline notices, and links across different publishers. Keep real quotes, source IDs, uncertainty and deadlines. Never infer military operations, intent, causes or destinations from coincidence. FAA #019 does not name Cuba. Reject stale, superseded, cancelled or unsupported claims. No invented coordinates. Preserve textContent, HTTP(S) only and AGPL attribution.
3. Expand free no-signup global aviation, tanker and oil coverage. Live regional samples and delayed transit counts have different meanings. Keep usage low and prove freshness.

Node 24: run node --test meridian/test.mjs cloud/test.mjs before every push. Check Actions and verify the data branch. Read only relevant files. No need to restore the upstream desktop dashboard.
