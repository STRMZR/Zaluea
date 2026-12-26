# Meridian | Start here (2026-12-26, 19:21 UTC)

Goal: a $0 phone-first public civilian disruption monitor that keeps working with the user's computer off. Preserve the Map and Agents layout, animations, report replay, questions and source links. No paid services, credentials in the browser, or requirement for a student account.

Live: https://strmzr.github.io/Zaluea/ · main is authoritative. hosted-phone-app is old. The original AGENTS.md describes the earlier Claude artifact. Its migration checklist is superseded by this file. Keep the safety and freshness rules.

## Current implementation

- hosted/index.html + data.mjs + world.js run independently of Claude. gh-pages publishes hosted/ at branch root. Refresh that branch after UI changes. App reads data/current.json and reports.json via raw GitHub with a Contents API fallback. Track matches existing reports on-device.
- .github/workflows/meridian.yml → cloud/collect.mjs → cloud/review.mjs → data branch. No provider secrets. Free standard public Linux runner. The workflow replaces data every run. Never commit watcher output to main.
- cloud/free.mjs + cloud/cpu/model.mjs use Qwen2.5 0.5B Instruct Q4_K_M via llama.cpp to select source excerpts for priority manager and lead reports. Routine reports and model failures use source text. The current questions are end-time templates. This is not open-ended agent reasoning. Paid provider code is dormant. Keep it off.
- cloud/plain.mjs (no model, no cost) turns coded notices into plain sentences from parsed fields and unbroken source quotes, sets importance (hour-plus average delay, ground stop or priority 2+), and adds questions, answers and same-airport links that a source field supports. hosted/data.mjs lead() writes the combined brief from those reports. Two FAA lists count as one source.
- FAA details read the free text of informational notices (the live page has no MESSAGE label inside <PRE>, just the lines after EVENT TIME and CONSTRAINED FACILITIES) and the program, event or effective period. Each notice's detail page is fetched once (`read:3`); raise that number after changing the parser.
- Verified push run 51996217379 checked 15/15 feeds and published 86 reports, 9 Qwen-ranked and 77 rules. Local 84-item benchmark took 32 seconds after installation. Model-free fallback processed all 84. All 21 Node tests pass.

## Next, in priority order

1. Fix unattended scheduling. Still no schedule event as of 2026-12-26 19:45 UTC. Checked: the workflow is on main, the API reports it active, Actions and push runs work, and the cron line was last changed by STRMZR, the owner, at 19:01 UTC. Remaining suspect is GitHub holding schedules on forks (the parent is catc24/Zaluea). Owner steps, in order: Actions > Meridian watcher > menu > Disable workflow, then Enable workflow; if nothing fires within an hour, Settings > leave the fork network. Do not edit the cron line without cause, since that may restart the wait. Do not build a self-restarting workflow. Confirm two scheduled runs that advance data/current.json before calling it fixed.
2. FAA wording, questions and the combined brief are done for the notice types seen on 2026-12-26 (cloud/plain.mjs). Left: a real cancellation, operations plans and hotline notices, and links across different publishers. Keep real quotes, source IDs, uncertainty and deadlines. Never infer military operations, intent, causes or destinations from coincidence. FAA #019 does not name Cuba. Reject stale, superseded, cancelled or unsupported claims. No invented coordinates. Preserve textContent, HTTP(S) only and AGPL attribution.
3. Expand free no-signup global aviation, tanker and oil coverage. Live regional samples and delayed transit counts have different meanings. Keep usage low and prove freshness.

Node 24: run node --test meridian/test.mjs cloud/test.mjs before every push. Check Actions and verify the data branch. Read only relevant files. No need to restore the upstream desktop dashboard.
