# Meridian | Start here (2026-12-26, 19:21 UTC)

Goal: a $0 phone-first public civilian disruption monitor that keeps working with the user's computer off. Preserve the Map and Agents layout, animations, report replay, questions and source links. No paid services, credentials in the browser, or requirement for a student account.

Live: https://strmzr.github.io/Zaluea/ · main is authoritative. hosted-phone-app is old. The original AGENTS.md describes the earlier Claude artifact. Its migration checklist is superseded by this file. Keep the safety and freshness rules.

## Current implementation

- Interface (redesigned 2026-12-26): index.html is structure only, style.css holds all colors and type, app.mjs is the map, briefing and agents, paper.mjs is Trading. Four pages: Map, Briefing, Agents, Trading. Look: electronic navigation chart at night (blue-grey water, khaki land, magenta for cautions, pale yellow for the lead and pins). The map edge is a live latitude and longitude scale. Barlow is self-hosted in hosted/fonts (OFL). Color schemes (Day, Dusk, Night, Slate, Paper chart, or Match device) are the blocks at the top of style.css, picked in Settings and saved per device. Dusk is the default. Every color must be a variable there, and new schemes need 4.5:1 text contrast and a row in the schemes list in app.mjs. Avoid neon on black, card grids, all-caps labels and dot-joined text. After a UI change, raise the ?v= number in index.html, app.mjs and paper.mjs, because Pages caches files for 10 minutes.
- Causes (cloud/why.mjs, writes why.json after each review): finds patterns (delays in one region, unusual energy moves, clusters of disasters), tests them against chance with a seeded draw, and weighs causes with evidence for and against. Labels: Stated (a source says it), Likely, Possible, Unlikely, No evidence. Rules: a cause must come before its effect; one notice naming nine airports is one notice; never name a purpose for "special operations". Speculation is allowed when labeled. Findings persist, keep a history, and record whether they ended when expected. They steer which articles are read first, the briefing, map links, agent conversation and the paper account (short disruptions weigh less, conflict stories weigh more or less for oil).
- Flight paths (cloud/paths.mjs): feeds.mjs flow() reads INCLUDE TRAFFIC and DEP SCOPE from FAA notices. Lines start at named airports or the middle of a control area. Unclear lists are dropped. Trouble across a path is a short-staffed center, a hazard, or news naming a US city or state. Country-level news is never placed on a path.
- Airport weather: aviationweather.gov, one request at most every 20 minutes (5 when a new airport is delayed), no key, 100 per minute limit, custom User-Agent required, no browser access.
- Chat (hosted/chat.mjs): answers in the browser from published findings only, no model. Claude and ChatGPT links carry the chat and point to lead.md on the data branch (cloud/digest.mjs). An artifact chat was ruled out because artifact pages cannot fetch live data.
- Mean reversion (market.mjs fade()): used when strong news is already in the price. Target is half the 3-day move, 7 trading days, half risk, halved again when that market's own record argues against it. Skipped when prices predate the news or the lead sees a lasting cause. On 2026-12-26 two years of prices showed this losing in most energy markets and working for propane.
- Scope (set by the user 2026-12-26): organize all macro events. No market is ruled out. Weigh importance by macro effect, and keep it tidy.
- Macro weight (cloud/macro.mjs weigh()): 0 to 100 from severity, size of the economies involved (world.mjs), link to energy, security, money, chips, trade or food, and confirmation. Major is 68 or more, Significant 46 or more. Local flight limits, green alerts, routine sanctions papers, speeches and reactions are held down on purpose. It orders the briefing, map marks, pins, chat, patterns and what the paper account judges. Regression examples are in macro.test.mjs; add one for every ranking mistake.
- Managers (ten, one owner per story through macro.mjs owner()): Airspace, Shipping, Energy, Metals, Food, then Security, Government, Economy, Industry, Disasters. A new source must name a role that belongs to exactly one track in reviewer.mjs; a test checks this.
- Sources (cloud/sources.mjs): ECB, Bank of England, Bank of Japan, BIS speeches, WTO, US sanctions and export controls through the Federal Register, Panama Canal notices, Taiwan chip company sales, Shanghai Metals Market, ANTARA, Agencia Brasil, Astana Times, AllAfrica, BEA release dates. Each has its own filter and period. health.json lists how many items a feed held before filtering.
- Tried and left out: Emirates News Agency (no feed), USDA GAIN and the Korean Foreign Ministry (refuse automated reading), India PIB (feed is empty), Cochilco (Spanish PDFs only) and Korea Customs (Korean portal). World coverage through GDELT covers those subjects.
- Event record (cloud/events.mjs, events.json): Major kept 60 days, Significant 30, Minor 4, at most 700, repeats merged. Also holds the five-week calendar. The 2027 dates in sources.mjs were copied from each publisher on 2026-12-26 and need replacing for 2028.
- Markets: 27. ECB rates give 14 currencies (history fetched once), Bank of Canada gives weekly metals, farm and wood indexes. No free daily price for single metals or crops was found that allows automated reading without a signup, so those trade as indexes.
- Everything in hosted/ runs independently of Claude. gh-pages publishes hosted/ at branch root. Refresh that branch after UI changes. App reads data/current.json and reports.json via raw GitHub with a Contents API fallback. Track matches existing reports on-device.
- .github/workflows/meridian.yml → cloud/collect.mjs → cloud/review.mjs → data branch. No provider secrets. Free standard public Linux runner. The workflow replaces data every run. Never commit watcher output to main.
- cloud/free.mjs only cuts source text into a plain report. It uses no model.
- cloud/plain.mjs (no model, no cost) turns coded notices into plain sentences from parsed fields and unbroken source quotes, sets importance (hour-plus average delay, ground stop or priority 2+), and adds questions, answers and same-airport links that a source field supports. hosted/data.mjs lead() writes the combined brief from those reports. Two FAA lists count as one source.
- FAA details read the free text of informational notices (the live page has no MESSAGE label inside <PRE>, just the lines after EVENT TIME and CONSTRAINED FACILITIES) and the program, event or effective period. Each notice's detail page is fetched once (`read:3`); raise that number after changing the parser.
- Verified push run 51996217379 checked 15/15 feeds and published 86 reports, 9 Qwen-ranked and 77 rules. Local 84-item benchmark took 32 seconds after installation. Model-free fallback processed all 84. All 33 Node tests pass.

- cloud/read.mjs: the lead picks news headlines worth reading (interest() score 2+, last 24 hours, up to 4 per run). Its manager reads the full article, then the lead reads it and asks for the first thing the manager's line leaves out. Only sites in the feed list whose robots.txt allows it (Maritime Executive, White House, US DOT). BBC pages are not opened, only its feed summary is used, until its rules are confirmed. Article text stays in memory. Only a word count and up to two short attributed quotes are published. Failed pages get three tries.

- cloud/pins.mjs: the lead pins up to 5 key stories (news that names both a transport or energy subject and an event, plus orange or red alerts) and saves them to data/pins.json. Every run checks all current headlines against each pin. Links state exactly what is shared (place, group, topic) and never claim a connection. "Similar event elsewhere" links do not keep a pin alive. A pin ends three days after its latest related news, 14 days at most. Headlines related to a pin get priority for full reading. The app shows a map marker, a list in the lead sheet and a row on Agents that opens the story's thread. Pin coordinates are fixed country or sea points.

- Timing: cloud/collect.mjs task() asks each source no more often than our minimum, its cache time or its ttl, sends ETag and Last-Modified, and backs off on 429/503. FAA pages 3 min, BBC and Fed 9+, GDACS 10, others slower. Raise `parser` when a feed is read differently.
- cloud/gdelt.mjs reads GDELT's 15-minute GKG file once each, keeps transport and energy titles, and lists a story only when two outlets wrote their own headline. Same headline on many sites is one copy. F.fed() drops routine Fed notices.
- cloud/prices.mjs: EIA spot energy (public, daily page plus weekly history), Treasury yields, ECB rates. FRED bans automated reading and Stooq needs a key, so neither is used. No signup-free source allows automated company stock prices.
- cloud/market.mjs + metrics.mjs: paper trading only. Never connect a broker. Story -> shock() -> judge() with related markets (measured by ridge regression over 120 days), trend, supply data. simulate() replays all orders, filling at the first close dated after the decision. paper.json holds orders, market.json is what the Paper tab shows. Metrics were checked against NumPy in cloud/market.test.mjs.

## Age, early reports and lines (2026-12-27)

- A story is as old as the first report anywhere. firstReport() looks it up in the headline index. Before this, a story carried the time of the app's own first copy and could look 14 hours younger than it was.
- Big stories show at once as "Early report" (known outlet, a named official source, or two sites). Never Major, never pinned, never traded, dropped after 6 hours without confirmation.
- changed() lets a new development (more, another number, a reversal) replace an older headline. `since` keeps the first time. Before this it was hidden as already covered.
- age(), weight(): full weight for 2 hours, then 1.8 points an hour, at most 55. From 6 hours a report says its age, from 12 it says "Old news" and leaves the map tour while newer ones exist. Notices still in force are not old.
- Trading: openHours() since the first report. News counts less with each open hour and is never followed after 20.
- Page: wake() abandons requests frozen by the phone. "Watcher stopped at" shows only after a finished check returned old data. newer() reloads the page when a new version is out.
- Lines on the map can be tapped (lineAt, openLine). They show the reason on file and both reports, with the limit of what a link proves. Headlines naming different places never merge (`apart`), stored reports and pins follow the index time for coverage stories, and otherwise only move earlier. "Similar topic elsewhere" matches are not drawn as lines.

## Leaders and their posts (2026-12-27)

- cloud/voices.mjs holds the list of people (name and reach only, no job titles, because offices change). It feeds the Leaders manager. Same rules for everyone on the list.
- Leader posts, read directly: Trump from trumpstruth.org/feed (independent archive, open robots.txt, every 5 minutes), Vance from the public Bluesky API (every 15 minutes). One short quote per post, only if it is about the economy, trade, energy or war. Reposts, shared articles and personal posts are dropped.
- Leader statements, from the press: GDELT headlines where a listed person speaks, needing two outlets with their own wording. This is how X posts by Musk and others get in. X has no free reading: the API costs $0.005 a post and scraping is not allowed. Do not scrape X or Truth Social.
- weighVoice(): talk is never Major, only a step (signed, ordered, effective on a date) is.

## Trading fixes (2026-12-27, before the first trade)

- Sea mines were read as an accident or as metal mining. "Ceasefire ends" was read as easing. Peace deals and ruled-out attacks gave no signal.
- Stories were dropped after two days, before late prices could include them, so mean reversion could hardly ever fire. They are now kept in paper.watch for nine days. A story already in two or more closes is never followed, only faded.
- "The story reversed" could never fire. A trade now closes early when newer news points the other way for that market.
- Currencies share one 50% limit, since all are bets on the dollar. One open trade per event. The news check counts an event once.
- Open design questions: related markets and trend are measured on prices from before the news, so they are background, not confirmation. The past-month trend can veto a real shock. There is no expected value for scheduled data, so rate decisions and US figures are judged without knowing what was priced in. EIA spot prices are not tradable and ignore the cost of holding futures.

## The map (rebuilt 2026-12-26)

- hosted/map.mjs is the chart engine (drag, glide, pinch, wheel, double tap, flights, names, border). It knows nothing about reports. app.mjs owns markers, groups and the pop-up.
- Smoothness rule: a drag only moves finished layers with CSS transforms. hosted/map-paint.mjs paints land in a worker, one sheet at a time, larger than the screen; a low-detail world sheet sits under it. Browsers without OffscreenCanvas paint on the main thread. Never redraw land or measure layout per frame.
- Markers and names sit on one sliding SVG and are laid out again only after 5% zoom or half a screen of movement.
- Shapes: cloud/land.mjs builds hosted/land.mjs and land-fine.mjs (loaded when zoomed in) from Natural Earth 1:50m, public domain. Contested borders are dashed. The map takes no side.
- A tap on empty map, on the open marker, the X or Escape closes the pop-up, and it stays closed until a marker is tapped. The map does not move by itself for 3 minutes after a touch (IDLE).
- Reports within 20 px share a marker with a count; arrows step through them.

## Emphasis and freshness (2026-12-26)

- hosted/ink.mjs styles all text the agents write: bold for who, how much and how sure; italic for quotes and doubts; underline for dates and times. Limits per paragraph keep it useful. New agent text must go through it: `rich:` in el() or `ink(text)`. It builds text nodes, never HTML.
- weight() in hosted/data.mjs orders the lead's list and the map tour: macro score minus 0.9 an hour, at most 30. Before this the top stories sat still all day.
- Briefing shows "New in the last hour". Routine FAA notices are counted there, not listed. The map strip shows the newest report under the lead's line.

## Web search for the agents and the chat (2026-12-26)

- cloud/news.mjs keeps the app's own headline index, news/YYYY-MM-DD.json on the data branch, nine days. Built from the GDELT 15-minute files already downloaded. Rows are [title, site, link, minutes since 1970, copies]. A one-time backfill samples the past eight days, one file per three hours, four files a run. It is a sample of world news, not all of it.
- cloud/search.mjs runs before why.mjs. At most three searches a run, each subject at most hourly. It answers from the index first. The GDELT DOC API only adds to that; it often times out or returns 429, so it backs off from 30 minutes up to 6 hours. Failures never stop a run. Results are in search.json, API state in search.json `api`.
- A cause must come before its effect. A press reason for airport delays must name the same place and a delay (`fits`). Regression: a Beirut headline was once used for Florida.
- Press reasons alone never make a cause Likely. One result page may be opened if robots.txt allows; sites in `closed` are never opened.
- hosted/web.mjs does the same search for the Chat page in the browser: own index, then GDELT, plus Wikipedia. It reads headlines only.
- The workflow saves data as one parentless commit but uploads only changed files.

## Next, in priority order

1. Unattended scheduling works since 2026-12-26 21:50 UTC. GitHub's own schedule never fired (many public reports of this in December 2026), so a free cron-job.org job named Meridian watcher starts the workflow every 3 minutes through workflow_dispatch. It signs in with the owner's fine-grained GitHub token (Actions on this repo only), stored only at cron-job.org. When the token expires the runs stop: the owner makes a new one and pastes it into that job. Never ask for the token, print it or commit it. Do not build a self-restarting workflow or leave the fork network.
2. FAA wording, questions and the combined brief are done for the notice types seen on 2026-12-26 (cloud/plain.mjs). Left: a real cancellation, operations plans and hotline notices, and links across different publishers. Keep real quotes, source IDs, uncertainty and deadlines. Never infer military operations, intent, causes or destinations from coincidence. FAA #019 does not name Cuba. Reject stale, superseded, cancelled or unsupported claims. No invented coordinates. Preserve textContent, HTTP(S) only and AGPL attribution.
3. Asked for by the owner for later (2026-12-26): full live internet searching for the agents and the chat, meaning any topic, any site, answers from the pages themselves. Today's search covers only GDELT headlines on macro topics for nine days, plus Wikipedia. Must stay at zero cost, with no key in the browser and no scraping of sites that forbid it.
4. Expand free no-signup global aviation, tanker and oil coverage. Live regional samples and delayed transit counts have different meanings. Keep usage low and prove freshness.

Node 24: run node --test meridian/test.mjs cloud/test.mjs cloud/market.test.mjs before every push. Check Actions and verify the data branch. Read only relevant files. No need to restore the upstream desktop dashboard.

## Real AI agents (2026-12-27)

- Until this date no agent wrote anything: a 0.5B model picked quotes for a few reports and the rest, the chat and the lead were rules. Say so if asked.
- `.github/workflows/writer.yml` follows each watcher run. `cloud/write.mjs` has Qwen3.5 9B (Apache 2.0, pinned hash, CPU, about 30 seconds a release) write one review per release as that manager, biggest first, then the lead's briefing. Output is `notes.json` on the `notes` branch, so it never delays the news.
- Input is the headline, source wording, up to 10 other outlets' headlines on the same event, and the full article where robots.txt allows it (memory only). `checked()` checks each sentence and drops any with names, numbers, causes or judgements that are not in the input. If too little is left it retries, then drops the review.
- The app labels every text: "AI review" or "not reviewed yet". Rules, not AI: importance scores, the first test for coincidence, pins, links, the fixed-rule paper account and the Chat page's quick lookup. Chat's real AI is the Ask Claude button.
- To change model or prompts, change the version word in `stamp()` so old reviews are redone.

## Discussions and the AI trader (2026-12-27)

- `.github/workflows/thinker.yml` follows the watcher and works only when `due()` says so: new evidence after 25 minutes, otherwise every 2 hours; trading on new prices, a new conclusion after 90 minutes, or every 6 hours. One session takes about 20 minutes. Output is `thoughts.json` on the `thoughts` branch.
- Model: Qwen3.6 35B A3B, UD-Q2_K_XL (Apache 2.0, pinned hash, 12.3 GB, downloaded per session because it is over the cache limit). It beat Qwen3.5 9B and the IQ2_XXS file on the same live material: soundest on dates, and fastest. Qwen4 35B needs about 27 GB and does not fit the 16 GB runner.
- `cloud/think.mjs` `discuss()`: one shared conversation. The lead picks a question and tasks, each manager searches the news index and answers, a skeptic objects, the challenged manager replies, the lead concludes with a status. It is one model speaking in turn for each role, not separate models. `keep()` drops sentences with names or numbers that are not on the table. An inference is never labeled established.
- `tradeDesk()`: analyst proposes 0 to 2 ideas, risk manager sees measured checks from `study()` and can halve or reject, then the same limits, costs and fills as the fixed-rule account. Own $10,000 pretend account. Every idea is scored after 1, 5 and 20 days, taken or not, and the score is shown to the analyst. No broker, ever.
- The writer's lead briefing reads the latest conclusions. Compare the AI account with the rules account only after 30 finished trades each.
