# Meridian hosted phone app

Source of the Claude artifact version. One file, no build step, no keys. It runs without a computer.

- Opened as a Claude artifact it needs two capabilities: `{"db": {}, "sample": {"webSearch": true}}`. Opened anywhere else the page shows, but reviews cannot run.
- Review now: a lead assigns one manager per tracked thing, managers search the web, then the lead writes the brief. It runs only on tap and uses the viewer's Claude plan.
- ChatGPT works by copy and paste from the Setup tab. There is no ChatGPT app.
- Facts come from web search, not the feeds in `meridian/`. Check the date on each one.
- Briefs and custom tracks are stored in the artifact's database, not in this repository.

Changing this file does not change the live artifact. Publish it again to update it.
