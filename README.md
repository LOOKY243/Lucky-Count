# Lucky Count

Watches a blackjack table — a live-dealer stream on your screen, or real cards
through a webcam — recognises every card dealt, and keeps a running and true
count. Comes with a bet recommendation, a basic-strategy advisor and count-based
index plays.

**It counts out of the box, offline and free.** Recognition is local: it finds
the cards, then reads the rank inside each one. Nothing to train, no API key.

## Using it

### 1. Install and run

Python 3.11 or newer.

```
pip install -r requirements.txt
python main.py
```

Nothing else to set up. On the first run it generates its own card templates
from your system fonts, so it counts from the first hand.

### 2. Point it at a table

Open the **Setup** tab and set three things:

| Setting | What to choose |
| --- | --- |
| **Source** | *This screen* for an online table, *Camera* for real cards in front of you |
| **Table** | *Live dealer* for a filmed table, *Electronic / RNG* for drawn card art |
| **Region** | Press *Select region…* and drag a box around the table |

The **Table** setting matters more than it looks. Live-dealer tables deal from a
real shoe, so counting works. Electronic blackjack reshuffles every hand — the
count can never go anywhere, and picking that option says so rather than
quietly advising a bet spread that cannot win.

Selecting a region is worth the ten seconds. It keeps chat, bet history and the
rest of the page out of the picture, which makes the reading both faster and
harder to fool.

### 3. Set the game up

Still in **Setup**: how many **decks** are in the shoe, whether the dealer hits
soft 17, and whether doubling after a split and surrender are allowed. Then your
**unit size** and how far you are willing to spread. The advice is only as good
as these, so it is worth a moment.

### 4. Watch

Press **Watch** in the toolbar. The **Count** tab shows the running count, the
true count, decks remaining, your edge, and what to bet. **Best move** shows
what to do with the hand on the table right now, with the reason underneath when
the count overrides basic strategy.

Tick **Overlay** for a small always-on-top HUD, so you can keep the app itself
off screen.

### 5. If a card is missed

Use the **add a card by hand** buttons on the Count tab, and **Undo** for one
counted in error. The count is yours to correct.

If it is missing cards regularly, press **Why isn't it counting?** in the
toolbar. It reports what it saw and where it gave up, and saves the frame to
`data/diagnostics/` so the problem can be looked at properly.

### Keeping a key out of the repo

Local recognition needs no key. If you switch *Setup → Screen reading → Mode* to
`gemini`, copy `.env.example` to `.env` and put your key there. `.env` is
gitignored and must never be committed.

---

Optionally, Gemini can read the table instead — see *Screen reading* below.

## How it reads the table

**White faces, red or black print.** That one rule does most of the work: a
card is a white surface — white *and unsaturated*, which pale coloured buttons
are not — carrying red or black printing, which blank white panels do not.
Everything else on a casino table fails one half or the other.

1. **Card surfaces** — white regions, filled from their outlines so the print
   does not punch holes in them, kept only if they carry red or black print.
   Filling from contours rather than a morphological close matters: a close big
   enough to swallow a rank also welds neighbouring cards together. Growing the
   region matters too — dilating it drags surrounding dark pixels inside, and
   light-on-dark interface text starts reading as "black print on white".
2. **Same-height filter** — every card in a hand shares one height, even where
   all that shows of it is a sliver behind the card in front. Interface panels
   do not match it.
3. **Rank indices** — red or black ink *enclosed by* those surfaces. This works
   off the index rather than the card outline, which is what lets it read a
   fanned hand: a covered card shows far too little to recognise as a
   rectangle, but its index is always left visible — that is the entire point
   of fanning them that way.
4. **Reject the pips** — glyphs are classified first, *then* filtered to the
   dominant index size. Sizing first goes wrong on corner-index designs, where
   the big centre pip outweighs the little index and votes the real ranks out.
   Anything sitting directly beneath a same-sized glyph is a suit, on every
   card design ever printed.
5. **Hands** — indices cluster into rows; a row splits into hands where the
   spacing jumps to several times its usual value. Derived from the row itself,
   so it handles a tight fan and a wide spread equally. The top row is the
   dealer.
6. **Counting** — hands feed the state-diff bookkeeping: new cards are the
   multiset difference against what is already counted this round, so a card
   cannot be counted twice, a misread corrects itself, and splits do not invent
   cards.

Reading a rank *inside a known card* is far easier than finding glyphs on an
open screen — the only possible error is the wrong rank, never an invented card
— so it runs a lower match threshold (0.60 against 0.80). That matters: a real
Queen scored 0.750 and was being silently dropped.

### Gemini (alternative)

Setup → *Screen reading* can switch to asking Gemini for the table state
instead. Equally accurate in testing, but it costs money, needs a network and
takes ~1.4s a read against ~20ms locally. Kept for tables the local detector
cannot handle.

## Live-dealer tables

Card counting only pays where a real shoe is dealt down, which online means the
**live-dealer** tables — a real table, real cards, filmed and streamed. It does
not mean electronic blackjack: that reshuffles a fresh deck every hand, so the
count can never go anywhere. Set *Setup → Table* accordingly; picking
*Electronic / RNG* says so plainly rather than quietly advising a spread that
cannot win.

Casinos mostly do not build these tables. They embed a handful of studios, so
covering the studios covers the casinos — Evolution (and Ezugi, which it owns)
run the tables behind most of the top ten, alongside Pragmatic Play Live,
Playtech Live and Authentic Gaming. What differs between them is camera angle,
how large a card lands in frame, how much interface sits over the felt and how
hard the stream is compressed. None of that needs per-site configuration,
because each is measured from the table itself:

- **The frame is enlarged to suit the cards on it.** A live table shows a card
  a tenth of the frame high, putting its rank index on 11–16 pixels — small
  enough that compression eats the strokes. The enlargement is derived from the
  cards actually on the table, so it follows the studio and the window size.
- **Blurred frames are skipped.** The dealer's hands are always moving, and a
  half-read table looks exactly like a table that lost cards, which is the
  signal a round ended. One such frame could bank the round early and free
  every card on it to be counted again.
- **A rank must have its suit pip beneath it.** This is what keeps the
  interface out of the count. Seat plates, side-bet badges, dealer names and
  bet amounts are pale panels with dark text — indistinguishable from a card to
  everything else — but text runs across while a card's index runs down. On an
  empty table, where there are no real cards to outvote the furniture, this
  took 20 phantom cards to none.
- **A round only accumulates.** A card hidden behind the dealer's arm has not
  been removed, so nothing is ever revised away mid-round; the round ends when
  the table is seen swept. Cards are counted once each, corroborated across the
  round rather than by consecutive frames, and capped by the most cards the
  table was ever shown to hold.

### If a live table reads badly

Play a hand on it and press **Why isn't it counting?** in the toolbar. That
writes the frame it was looking at, plus what it made of it, into
`data/diagnostics/`. Those captures are the only way to tune against a real
stream rather than a reconstruction of one, so keep them.

## Table profiles — why there is usually nothing to set up

A **profile** is everything needed to read one table's cards: the rank
templates, the reject templates, the detection settings tuned for it, and one
or more fingerprints that identify it on screen.

On start (and whenever you change the capture region) the app blends a few
frames into a fingerprint of the table and resolves it in three tiers:

1. a profile bundled with the app,
2. a profile you already have locally,
3. a profile pulled from the configured registry.

A hit is applied automatically — templates, thresholds and glyph size window all
at once — and the toolbar shows which table was recognised. Only a table nobody
has ever covered needs the training pass below, and once you save that profile
it is recognised from then on.

Profiles are **resolution independent**: every size-dependent setting is stored
as a fraction of the frame, so the same profile works whether the game is
full-screen or in a small window. The app warns you if your window is small
enough that the rank indices drop below ~12px, where recognition gets shaky.

Measured on synthetic providers: the same table across different deals scores a
fingerprint distance of 0.055–0.115, a different provider 0.318, and the match
threshold is 0.22 — so tables separate cleanly and an unknown table is reported
as unknown rather than misassigned. The same table at 2× scale scores 0.004.

Setup → *Table profile* lets you override the choice, re-identify, and
export/import profiles as `.zip` bundles.

## Covering a table nobody has profiled yet (about two minutes, once)

1. **Point it at the game.** *Setup → Select region…*, then drag a box around the
   card area. Keep chip stacks, bet boxes and balance readouts outside the box
   where you can — anything bright with text on it is a potential phantom card.
2. **Collect a few shots.** No single frame of a blackjack table shows all
   thirteen ranks, so training is a multi-frame job and the window holds a whole
   set at once. Either play a few hands pressing *Grab frame* as you go, or
   screenshot a handful of rounds and use *Open screenshots…* to load them all
   together. Six well-chosen rounds is usually enough to cover every rank —
   check the progress strip under the picture, which marks each rank ✓ as you go.

3. **Label the glyphs.** Every blob of ink across every shot is outlined in
   yellow and **clustered by appearance**, so all the eights in all your shots
   are one cluster. Click any box and press its key — `A`, `2`–`9`, `0` or `T`
   for ten, `J`, `Q`, `K` — and the whole cluster is labelled at once, banking
   several real samples from different frames for free. `←` `→` step between
   shots. In testing this turned 94 candidates into 28 clicks.

   Then **press `S` on a suit symbol** for each of the four suits. This matters:
   a club or diamond correlates about 0.82 with a `4`, and because the suit sits
   *on the card* no capture region or size filter can exclude it. Teaching it
   what is *not* a rank is what stops phantom cards. Press `X` on anything else
   you want ignored.

4. **Lock the glyph size.** Back in *Setup*, press **Match my templates**. Only
   text the same height as a real rank index will be considered from then on,
   which is what keeps chip values and bet amounts out of the count.
5. **Press *Save as table profile*.** This bundles the templates, the tuned
   settings and a fingerprint of the table. From now on the table is recognised
   and the profile applied automatically — including on any other machine you
   import the exported `.zip` to.
6. **Pick your deck count** in the toolbar. This is what the true count divides by.

A note on tens: a `10` arrives as three blobs — the `1`, the `0`, and the merged
`10`. Only the merged one is offered for labelling. That is deliberate: a lone
`0` clusters with `Q` in most fonts, so labelling one would quietly poison two
ranks at once. The detector still scores every reading and lets non-max
suppression decide.

Then leave it running. The HUD overlay floats above the game with the true
count, running count and bet size.

## What each number means

| | |
|---|---|
| **Running count** | Raw sum of the tags for every card seen. |
| **True count** | Running count ÷ decks remaining. This is the number that matters. |
| **Decks left** | Estimated from cards seen, never below 0.25 so the true count cannot blow up. |
| **Bet** | From your ramp in *Setup → Bankroll & bet ramp*. Shows `SIT OUT` if you set a wong-out threshold. |
| **Your edge** | Rough estimate: base house edge + 0.5% per point of true count. Configurable. |

## Counting — Hi-Lo

One system, deliberately:

| Cards | Tag |
|---|---|
| 2 3 4 5 6 | **+1** |
| 7 8 9 | **0** |
| 10 J Q K A | **−1** |

True count is the running count divided by the decks still behind the cut, and
that is the number the bet ramp and every index play read from.

Hi-Lo is the only system carried. Alternatives each drag in their own
true-count rules, ace side counts and unbalanced pivots, none of which the
product uses, and all of which are extra surface to get wrong.

## Best move

The Count tab shows what to do with the hand on the table right now, and the
HUD overlay repeats it in one word so it is readable without alt-tabbing.

It reads the situation from the detected layout: the dealer showing exactly one
card means the decision is yours, and the advice appears. Once the dealer starts
drawing, the display goes quiet rather than advising on a hand that is over.
With split hands it advises on the one still holding two cards.

The move is multi-deck basic strategy adjusted for your table rules (H17/S17,
DAS, late surrender), with the **Illustrious 18** and **Fab 4** index plays
applied at the live true count. When an index play overrides basic strategy it
says so, and what basic strategy would have done.

## Strategy tab

Enter a hand by hand for the same advice, plus the list of index plays live at
the current count.

## How the recognition works

Cards in a blackjack hand overlap, so the only part of a card reliably visible
is the rank index in its top-left corner. That is what gets matched, and nothing
else:

1. **Ink mask** — adaptive threshold picks out dark pixels; they are kept only
   where they sit on a light region big and tall enough to be a card.
2. **Candidates** — connected components in glyph size range, plus
   horizontally-adjacent pairs merged so the `1` and `0` of a ten become one
   candidate.
3. **Classification** — each candidate is compared against your templates by
   normalised correlation on a shared canvas. An aspect-ratio gate rejects
   obvious mismatches early, and the best score across all ranks wins. Reject
   classes (suit pips, clutter) get the final say: if a candidate looks more
   like a suit than like any rank, it is thrown away. Then non-max suppression.

   Both images carry a one-pixel border before they are compared. That sounds
   like a detail and is not: templates are stored padded, so an unpadded
   candidate sits at a different offset once both are stretched onto the shared
   canvas. At 30px glyphs the error is invisible; at 15px it dropped the score
   for a correct match from 0.89 to 0.35 and broke recognition entirely.
4. **Tracking** — a card must hold still for a few frames before it counts and
   its rank is decided by majority vote over those frames.

   Counting each card once, and no more, is where the accuracy actually lives.
   Three rules do it:

   * A position whose card has already been counted may only be re-matched by
     that **same rank**. A different rank in that seat is the next round's card
     and starts its own track. Without this a fast-dealing table silently stops
     counting after the first round — measured at 3 of 9 cards.
   * **A hand only grows.** Cards are added, never removed, so a fall in the
     number on the table means the round ended, even if the table was never seen
     empty. This is what handles a game that re-deals immediately.
   * A reset **retires** positions rather than forgetting them, so cards that
     were only briefly lost come back, recognise their old seat and are not
     counted twice. A sustained empty table then clears that memory so the next
     deal counts even if it repeats a rank in the same seat.

Since candidates are matched at their own size, recognition is scale-invariant
out of the box — until you press *Match my templates*, which trades that away
for immunity to UI text.

There is a second `sweep` method in *Setup → Recognition* that slides templates
over the whole frame instead. It is roughly 4× slower but copes better with
glyphs that break into pieces or touch the card border.

### Measured accuracy

Two very different table designs, one pipeline, no per-table configuration:

| Layout | Frames | Result |
|---|---|---|
| **Rainbet** — real captures, isolated cards, centred ranks | 6 | **6/6 exact, 27/27 cards** |
| **Playtech** — fanned overlapping cards, corner indices | 2 | **2/2 exact** |

Ground truth for the Rainbet frames was read off the images by eye. The correct
rank was top-1 on every card, mean margin 0.29 over the runner-up, with correct
scores bottoming out at 0.750 — which is why the threshold sits at 0.60.

Speed: 34–74 ms a frame at 1920×1080, comfortably inside a 6fps budget.

Replayed through the engine as a live table: 6 rounds detected, 27 cards
counted, running count +10 — matching a hand tally of every card.

### Measured accuracy — Gemini reading

**Against the live API, on real screen captures of a Rainbet table** (full
1920×1080 desktop, no region selected, no training):

| Frame | Gemini reported | Actually on screen |
|---|---|---|
| Real capture 1 | `dealer: J ?  player-1: 7 A` | correct |
| Real capture 2 | `dealer: 8 ?  player-1: 5 6` | correct |

It ignored the hand-total badges, every chip denomination, the balance, both
payout banners and the whole browser sidebar — the things that were being
miscounted before. Face-down cards come back as `?` and are counted when they
turn over.

**Live end-to-end through the engine**, three rounds dealt and cleared:

| | |
|---|---|
| Cards counted | 12 / 12 |
| Running count | −2, matching the reference exactly |
| Rounds detected | 3 / 3 |
| API calls | 6 for 72 frames |
| Cost | $0.0014 |
| Latency | ~1.4 s average (first call ~3.7 s cold) |

Six synthetic tables read live scored **25/25 with no extras**, including a
split hand read as three separate hands.

**Counting logic** driven against ground truth over 200 simulated rounds
(~1700 cards), reading progressively as cards arrive:

| Scenario | Cards counted | Running count |
|---|---|---|
| Table clears between rounds | 1714 / 1714 | **exact** |
| Clears only 70% of rounds | 1714 / 1714 | **exact** |
| **Never clears at all** | 1714 / 1714 | **exact** |
| 2% of readings wrong | 1665 / 1665 | 0.37 drift per 6-deck shoe |

No card is ever lost or invented, whatever the reader does. The "never clears"
row is the case that broke the tracking pipeline.

### Rate limits

Free API tiers allow only a few requests a minute, and a dealing table can
exceed that — six rapid reads was enough to hit `429` during testing. The
reader detects this, backs off exponentially (4s, 8s, 16s, capped at a minute)
and holds the pending change rather than hammering the endpoint, so the count
resumes rather than breaking. Enabling billing on the key raises the limit
sharply; at roughly **$0.25 per 1000 reads** a long session costs pennies.

### Measured accuracy — local templates

**Zero setup.** Fresh install, generic templates, no training, on Rainbet-style
art (dark felt, white cards, centred rank over suit):

| | |
|---|---|
| Cards read | 28/28 (100%) |
| Phantom cards | 0 |
| Detection | 61 ms/frame — 37% of the budget at 6 fps |

The generic profile runs a looser match threshold (0.74) than a trained one
(0.80), because approximate templates score lower. 0.74 was the point where
three unrelated card styles all read at 100% with no phantoms; 0.78 starts
dropping cards and 0.70 starts inventing them.

**Trained**, on synthetic tables with heavy card overlap (93 cards):

| Templates | Correct | False positives |
|---|---|---|
| Labelled from the table itself | 93/93 (100%) | 0 |
| Same, table rendered at 75% size | 100% | 0 |
| Generic set, unfamiliar sans-serif | 100% | 0 |
| Generic set, unfamiliar **serif** | 94% | 0 |
| One labelled sample per rank of that serif | 100% | 0 |

**Glyph size** is the variable that matters most, since a windowed browser table
renders a much smaller rank index than a full-screen one:

| Rank index height | Correct |
|---|---|
| 30px | 100% |
| 22px | 100% |
| 18px | 100% |
| 15px (typical browser table) | 100% |
| 12px | 100% |
| 10px | 96% |

**Counting each card once**, driven directly against ground truth over 80 rounds
(251 cards) at every gap between rounds from zero frames to eight, with and
without simulated mid-round dropouts:

| | |
|---|---|
| Missed | 0–2 of 251 |
| Double-counted | **0 in every scenario** |
| **Running count error** | **0 in every scenario** |

The one residual loss is a card of the same rank landing in the same seat in
consecutive rounds with literally no gap between them — genuinely ambiguous from
the pixels, and it needs a table that re-deals within a single frame.

Full-loop test through the engine (6 rounds, 57 cards): every card counted
exactly once, final running count identical to the reference.

With bright UI text deliberately placed in frame (chip buttons reading `10`,
`25`, `100`, a balance panel), phantom cards leak through until **Match my
templates** is pressed — after which it is 46/46 correct with zero phantoms.
Suit pips are handled separately by the reject class: at 18px they caused 19
phantom cards over five frames, and training the four suits took that to zero.

## When the count does not move

Press **“Why isn’t it counting?”** on the Count tab. It grabs a frame, walks the
whole pipeline, and names the first stage that breaks along with the fix:

```
[✓] Capture: 1154×606 region at (0, 0)
[✓] Frame content: looks like real content (std 71)
[✗] Templates: no rank templates (profile: none)
      -> Open Train templates…, load a few screenshots, label the ranks and
         suits, then Save as table profile. Nothing is counted until
         templates exist.
[✓] Card surfaces: 15.1% of the frame is card-like (105,340px)
[✓] Ink: 11,463 ink pixels (1.64%)
[✓] Glyph candidates: 22 inside the 6–70px window (heights 7–28px, median 24px)
[·] Recognition: skipped — no templates to match against
[✓] Counting cadence: 3 frames at 6.0 fps = 0.5s before a card counts
```

It also writes the frame, the ink mask, the card mask and an annotated copy to
`data/diagnostics/`, and *Copy report* puts the whole thing on the clipboard.

The checks that matter most:

- **Glyph candidates** catches the classic frozen count — blobs exist, but none
  fall inside the configured glyph-height window, so nothing is ever classified.
  It tells you how tall your glyphs actually are.
- **Recognition** shows the best near-miss scores against the threshold, which
  separates "templates are nearly right, lower the threshold" from "these
  templates are for a different table".
- **Rank vs suit balance** catches *partial* loss. Every card carries a rank and
  a suit, so more suits than ranks means cards on screen are not being counted —
  the dangerous case, because the count keeps moving while being quietly wrong.

The Count tab also carries a live one-line summary, so a stalled pipeline is
visible without opening anything.

## Fixing bad recognition

Turn on *Setup → Show what the detector sees* to watch it work in real time.

| Symptom | Fix |
|---|---|
| Nothing detected | Check the region. Then in the trainer, tick *Show ink mask* and adjust **Ink bias** until the glyphs are solid white on black. |
| Cards missed intermittently | Lower **Match threshold** toward 0.60, or label a second sample for the ranks that are being missed. |
| Phantom cards, often all the same rank | Almost always suit pips. In the trainer, press `S` on each of the four suit glyphs. |
| Random cards appear from nowhere | Press **Match my templates**. Then shrink the capture region. Then raise **Match threshold**. |
| Cards only recognised when the game is full-screen | Expected if you pressed **Match my templates** — the height window is tied to the size you trained at. Retrain or widen it. |
| Same card counted twice | Raise **Confirm frames** or **Match radius**. |
| Cards missed when a round is dealt fast | Raise **Frames / second**, or lower **Confirm frames** to 2. |
| High CPU | Lower **Frames / second** (6 is plenty — cards sit on screen for seconds), or raise **Downscale**. |

Manual buttons on the Count tab add or undo a card if it ever slips. `Ctrl+Z`
undo, `Ctrl+R` new shoe, `Ctrl+N` clear round, `Ctrl+P` pause.

## Layout

```
main.py                  entry point and dependency check
counter/
  config.py              settings dataclasses, JSON persistence
  llm_reader.py          Gemini client + the change gate that limits calls
  table_state.py         table state and the round diff that derives the count
  counting.py            counting systems, shoe state, bet ramp
  capture.py             mss screen capture
  templates.py           template store, rejects, synthetic generation
  detection.py           ink mask -> candidates -> rank classification
  tracker.py             per-frame detections -> count-once card events
  strategy.py            basic strategy, Illustrious 18, Fab 4
  fingerprint.py         identify which table is on screen
  profiles.py            per-table bundles, local store, remote registry
  engine.py              worker thread wiring it all together
ui/
  main_window.py         tabs: Count, Setup, Strategy, Log
  overlay.py             always-on-top HUD
  region_selector.py     drag-to-select screen region
  trainer.py             template training and profile authoring
profiles/                profiles shipped with the app
data/
  settings.json
  profiles/<id>/         profile.json + templates/<rank>/*.png
  registry_cache/        downloaded index and bundles
```

## Hosting a profile registry

Point Setup → *Registry* at a base URL and unknown tables are looked up
remotely before the app gives up. The contract is deliberately tiny:

```
GET {base}/index.json
{"profiles": [
  {"id": "playtech-premium", "name": "Premium Blackjack",
   "provider": "Playtech", "version": 3,
   "url": "profiles/playtech-premium.zip",
   "fingerprints": [ ... same shape as in profile.json ... ]}
]}

GET {base}/profiles/playtech-premium.zip     # the exported bundle
```

The client caches the index for an hour, falls back to a stale cache when
offline, and degrades to local-only if the registry is unset or unreachable.
Bundles are validated on import and archives containing absolute or `..` paths
are refused.

## Notes and limits

- Settings and profiles live in `data/`. Delete `data/settings.json` to reset.
- Templates from before the profile system are migrated automatically into a
  profile named `legacy-…` the first time the app starts.
- The region picker converts Qt's logical pixels to physical pixels using the
  device pixel ratio of the screen you started the drag on. On a mixed-DPI
  multi-monitor setup, check the preview and edit `capture.region` in
  `settings.json` directly if it lands wrong.
- Results for live-dealer layouts are measured against reconstructions of each
  studio's *conditions* — camera angle, card size in frame, lighting, interface
  density, stream compression — not against captures of the real streams. The
  physics is right; the branding is not. Real captures are still wanted, and
  the numbers should be treated as provisional until then.
- Card counting is legal, but casinos are private businesses and will bar you
  for it. Online casinos prohibit external assistance in their terms of service,
  and continuous-shuffle tables make counting pointless by design.
