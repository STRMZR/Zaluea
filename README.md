# Meridian phone app

The public site needs index.html, style.css, app.mjs, data.mjs, paper.mjs, ink.mjs, chat.mjs, web.mjs, map.mjs, map-paint.mjs, land.mjs, land-fine.mjs and fonts/. Serve over HTTP with no build. GitHub Pages should publish the root of gh-pages. For a new deployment, publish the hosted directory tree to that branch after testing. The separate Claude artifact is unchanged.

The browser reads current.json and reports.json on the data branch. Refresh speed and Pause affect this browser only. Track filters matching reports locally on this device. It does not add arbitrary searches to the public watcher. Reports, questions and replies come from cloud/review.mjs. Unreviewed queued items appear as waiting. A provider key belongs only in GitHub Actions secrets.

Run node --test meridian/test.mjs cloud/test.mjs from the repository root. Map outlines based on World Monitor © Elie Habib, AGPL-3.0.
