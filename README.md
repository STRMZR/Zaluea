# Meridian

Personal transport and energy review desk. Start with [CLAUDE.md](CLAUDE.md). Node.js 24 only. Run `node meridian/start.mjs` and visit http://127.0.0.1:8787/desk/. No npm install needed for the desk.

## Restore the full dashboard

Run `bash restore.sh` from this directory with Git, tar and gzip installed. This creates a new dashboard directory from the pinned upstream source, applies the browser changes, replaces icons and adds the desk. Then run `cd dashboard`, `npm ci`, and `npm run dev`. Open /desk/ on the Vite origin to switch between views. Some inherited dashboard layers require external services.

Based on [World Monitor](https://github.com/koala73/worldmonitor), copyright Elie Habib. Independent fork modified 2026-12-26. AGPL-3.0-only. The original license is included. Source providers retain their respective data terms.
