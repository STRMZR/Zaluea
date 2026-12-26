# Meridian hosted phone app

Source of the Claude artifact version. `index.html` plus `world.js` (map outlines from World Monitor, AGPL-3.0). No build step, no keys. It runs without a computer.

- Opened as a Claude artifact it needs two capabilities: `{"db": {}, "sample": {"webSearch": true}}`. Opened anywhere else the page shows, but reviews cannot run.
- Live: while the page is open and on screen, managers take turns searching the web, one track at a time. After each full round the lead writes the brief and sets the next questions. It uses the viewer's Claude plan and pauses after an hour, when hidden, or at a usage limit.
- The reading stream lists pages the search returned. Map points are placed by the model and are approximate.
- ChatGPT works by copy and paste from the section below the panels. There is no ChatGPT app.
- Facts come from web search, not the feeds in `meridian/`. Check the date on each one.
- Briefs and custom tracks are stored in the artifact's database, not in this repository.

Changing this file does not change the live artifact. Publish it again to update it.
