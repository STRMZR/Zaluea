# Meridian hosted phone app

Source of the Claude artifact version. `index.html` plus `world.js` (map outlines from World Monitor, AGPL-3.0). No build step, no keys. It runs without a computer.

- Opened as a Claude artifact it needs two capabilities: `{"db": {}, "sample": {"webSearch": true}}`. Opened anywhere else the page shows, but reviews cannot run.
- Full-screen map. Each release in `releases/current` is reviewed by its manager and the report pops up at its place as it is written. The lead then writes a brief and draws lines between reports worth reading together.
- The Agents page shows every manager, what each has collected, and each finished report moving up its line into the lead's inbox. The lead reads the inbox after every fifth report or when the queue empties.
- With no releases waiting, managers search the web by topic. Pages posted more than 3 days ago, undated pages, links the search did not return and addresses from an older month are dropped in code.
- It runs on the viewer's Claude plan while on screen, and pauses after an hour.
- The page cannot read GitHub, so `releases/current` has to be written to the artifact's database. The watcher's `current.json` on the `data` branch is the source.
- Facts come from web search, not the feeds in `meridian/`. Check the date on each one.
- Briefs and custom tracks are stored in the artifact's database, not in this repository.

Changing this file does not change the live artifact. Publish it again to update it.
