# kinship (working name)

Type a thought. See who was there before you.

The thesis comes from James Baldwin: people read and find out that their suffering is not theirs alone. This widens it to everything you think, feel or make.

**"We are building a divergent search engine."** (Tenzing, 2026-12-23)

**A Pinterest for your brain.** Bring a thought. Meet someone who shares it, someone who'd fight it, and someone who takes it somewhere new. Keep what changes you, and say why. (Tenzing's idea, 2026-12-24)

**Write back.** Answer a quote with a line or a letter, signed or unsigned, and keep it private or send it out for others to read under that quote. Part of Kinship, not a separate product. (Tenzing's idea, 2026-12-25)

**Learn from it, not only the other way round.** "Pinterest is always learning from you but you never learn from Pinterest." Pinterest finds an audience for pins; Kinship does that for thoughts and knowledge. What it learns about you shows up as better recommendations, not as a report on your habits. Fit to the person beats popularity, specific beats broad, and people coming back to learn, read and write comes first. (Tenzing's idea, 2026-12-25)

A result has to do two things:
1. **Resonate:** the quote says what you are thinking or feeling.
2. **Help:** if you went on to read what it comes from, it would improve your outcome. That can be a book, article, newspaper piece, essay or anything else of literary substance and good quality.

Open question: how to measure quality. A cited source is a first idea, but it shows where a quote came from, not that the writing is good.

## Three modes
1. **Not alone**: who thought or felt this before, with the exact words and the source.
2. **Divergent**: how close the nearest people get, and where you split from them.
3. **Arsenal**: who backs your point, who argues best against it, what to read next.

Longer term: a personal inspiration library built on Tenzing's own picks, and a model that learns taste from them.

## Milestone 1 (passed 2026-12-24): does "not alone" work?
A command-line search over quotes and book summaries. Nothing else: no UI, no accounts, no modes 2 or 3.

- Input: a thought in plain words. Output: the top 10 matches with text, person or work, and link.
- Test set: 20 real thoughts written by Tenzing, in `eval/thoughts.txt`. Not generated ones.
- Compare embedding search with plain keyword search (BM25) on the same 20.
- **Pass:** Tenzing marks at least one of the top 5 as "yes, that's it" for 12 of 20 (a starting bar, his to change).
- **Fail:** look at why (bad quotes, bad matching, missing sources) before adding data or features.
- **Result (2026-12-24): provisional pass for embeddings, 15 of 20** (14 without one "kinda"). Not a blind result: Claude graded all 187 quotes, then Tenzing said yes or no to 18 picks (19 quotes). BM25: 5 confirmed, and at most 10 even by Claude's grades.
- **Blind check on 10 new thoughts (2026-12-24): 7 of 10 in the top 5, 8 of 10 in the top 10**, embeddings only. Tenzing judged every quote without knowing which version found it. Supports the pass, but 10 is a small sample and the yeses were generous.
- **Second model tried and dropped (2026-12-24):** mixing in `bge-small-en-v1.5` tied 8 to 8 in the top 10; the rule, set beforehand, needed 2 more. It found slightly more liked quotes (35 to 30). See `compare.py`.
- **Main weakness:** it matches the topic and loses the qualifier. "Easter in norway" found Easter and Norway but never both; "how to listen patiently" lost "patiently".

## Milestone 2 (passed 2026-12-24): does re-sorting keep the whole thought?
Take the 100 closest quotes, have a small local model read each one next to the thought, and re-sort them. Still a command line, still only "not alone".

- Past thoughts are for building only; they are too well studied to be a fair test.
- **Test:** 10 new thoughts. For each, Tenzing sees the top 5 before and after re-sorting, unlabelled, and picks the better five or "same".
- **Pass (set 2026-12-24, before any result):** re-sorting wins on at least 4 more thoughts than it loses, and a search still takes under 10 seconds.
- **Fail:** keep the plain search.
- Limit: it can only move up quotes already in the 100.
- **Result (2026-12-24): passed.** Blind, on 10 new thoughts: re-sorting won 5, lost 0, tied 5. Two of the ties were "neither list is good" (Norwegian goats, manners are dying). `search.py` now stays open: about 7 seconds to start, then 1 to 2 seconds a thought (slowest 3.5 of 20). It uses about 1.4 GB of memory while open.
- `search.py` shows 3 quotes (Tenzing, 2026-12-24): ten padded the good ones with weak ones. `-k 10` still works with `--method`.

## Milestone 3 (retest under way): three quotes, three jobs
For each thought, show one quote **with you** (thought the same), one **against you** (would disagree) and one **somewhere else** (starts from your thought and goes in a direction you had not considered). Still a command line.

- Build in that order: "with you" is today's top result, "against you" needs a model that judges agreement, "somewhere else" comes last because it is a matter of taste.
- Past thoughts are for building only.
- **Test:** 10 new thoughts. Tenzing says yes or no to each quote doing its job.
- **Pass (set 2026-12-24, before any result):** "against you" works on at least 6 of 10 and "somewhere else" on at least 5 of 10, without "with you" falling below 6 of 10.
- If nothing in the library disagrees, say so. Never pass off a weak match as a disagreement.
- **"Against you", first version (2026-12-24):** of the 300 quotes closest to the claim, `DeBERTa-v3-base-mnli-fever-anli` (369 MB, MIT) keeps those that clash with it, then the re-sorter picks one. Claude's own reading on 12 past thoughts: 6 real disagreements, 6 not. Not good enough yet, and it almost never says "nothing disagrees" when it should.
- **Small language model as the judge (2026-12-24): dropped.** Qwen3-1.7B (4-bit) chose from the top 10 clashing quotes on the same 12. It scored 8, and 7 with the list reversed, against 6 now. But always picking number 2 also scores 8, it kept the same quote in only 3 of 12 when the order flipped, and it never said "none". It also wrote bad claims ("Why should I learn to paint" became "Learning to paint is a waste of time").
- The candidates are fine and the picking is not: by Claude's reading, 11 of the 12 top-10 lists contain a real disagreement.
- **Claude picks instead (Tenzing, 2026-12-24).** `claude-opus-5-6` words the thought as a claim, then picks from the 10 quotes or says none fit. This sends the thought and those quotes to Anthropic; everything else stays local, and BookSum text is never sent. On the same 12 lists: 10 right, 10 with the lists reversed, and the same quote both ways in all 12 (always picking number 2 gets 8). The key was Claude's own reading, so only Tenzing's blind test counts. Known miss: on "I always take on too much" it picked a quote instead of saying none fit. Costs about 1 cent and takes 7 to 13 seconds a thought.
- **"Somewhere else" (2026-12-24):** Claude names 4 directions the thought could lead, the local search finds 3 quotes for each, and Claude picks the best leap or none. The directions must be literal: poetic ones made the search match the image ("a hammer has a purpose" found "everything looks like a nail"). With all three quotes: about 2 cents and 10 to 14 seconds a thought. It gave a quote on all 17 past thoughts tried, so "found nowhere" is unproven.
- **First test on 10 new thoughts (2026-12-24): not passed.** Graded by Claude at Tenzing's word, so not blind; Tenzing can overrule any grade. "With you" 5 of 10 (needs 6), "against you" 5 (needs 6; it showed no quote on 3), "somewhere else" 10 (needs 5). "With you" is the only one still picked by the local re-sorter. These 10 are now used up: a retest needs 10 new ones.
- **Fix (2026-12-24):** Claude now picks "with you" too, from the 10 closest, or says nothing fits. On 20 used thoughts it changed 13 picks, kept 5 and dropped 2. Book summaries are left out because BookSum text can't be sent; none were among the 10 nearest quotes for those 20 thoughts.
- Questions and wishes have nothing to disagree with: 138 of 200 quotes "clashed" with "Why should I learn to paint". It needs a plain claim ("Learning to paint is worthwhile").

## Milestone 4 (current): use it for a week
A local app, asked for by Tenzing on 2026-12-24, ahead of the milestone 3 retest: type a thought, get the three quotes, save one to a board. Double-click `Kinship.command`.

- Saving a quote needs a line in your own words. That line is the point, not the quote.
- Everything typed is saved in `notebook.db` on this Mac: thoughts, quotes, yes/no answers, lines, boards, when each board was opened, and (since 2026-12-25) every quote Claude chose from. It is not in git and has no other copy.
- **The milestone 3 retest happens here:** the first 10 thoughts typed in the app that weren't used before, judged with "Did its job?". Same pass rule. No quote shown counts as a miss, as in the first test.
- **Two quotes in one spot (added 2026-12-25, before any were judged):** one spot per thought shows Claude's pick and the best other match from its list, unlabelled, in random order. "Which one hits?" replaces "Did its job?" there. For the retest only choosing Claude's pick counts as a hit; the other quote or "neither" is a miss. That is stricter than yes/no, so report how many misses came from it.
- **Pass (set 2026-12-24, before any use):** within 7 days of the first thought, Tenzing goes back to a board on a later day than they last added to it, without being reminded.
- Not in it: art, music, accounts, sharing, or boards that change what the search finds.
- Fixed on the way: the same quote could be both "with you" and "somewhere else".

## Direction: feed, then letters, then kin (agreed 2026-12-25, feed built 2026-12-26)
Tenzing chose the direction and wants a social network in it. The details are Claude's proposal. It was meant to wait for the milestone 4 week to end (2027-01-01); Tenzing asked for the feed on 2026-12-26.

1. **Feed (built in the several-people version):** Kinship opens with three quotes drawn from past thoughts and saves, before anything is typed: new company for an old thought, the best challenge to a belief you keep returning to, and a direction you haven't touched. It fills in what your pattern is missing, not only more of the same. It ends at three.
   - **Pass (proposed):** in 7 days, Tenzing opens it on at least 4 without a reminder, and saves or writes something on at least 2.
2. **Letters:** a line goes to the few people whose thoughts it fits or challenges, and they can write back. Test it without code first: step 2 of the next section.
3. **Kin:** two people who keep meeting across different thoughts become kin. It is earned by matches and replies; nobody clicks "follow". Kin count a little more in the feed but never fill it. Build it only if people keep replying, and start with one dense group (about 30 people who write), not scattered strangers.

How to rank, once there is something to rank:
- Taste can choose which opponent you meet, never whether you meet one.
- Being shown a lot is not a point in a quote's favor. After fit to the person, use saves divided by times shown, starting every quote at 1 save in 20 so one lucky save doesn't win.
- Some quotes sit close to almost every thought ("hubness"). Subtracting a quote's average similarity to many thoughts should sink the generic ones. Untested; try it after the feed.

Open question: wallpost is also a social app. Does this become part of it, replace it, or stay separate?

## Next: a version other people can use (proposed 2026-12-25, step 1 built)
Tenzing wants people to experiment with it, and it should improve from their choices. The details below are Claude's proposal. Nothing here goes online before the milestone 4 week ends (2027-01-01).

1. **On this Mac first (built 2026-12-25):** save every list Claude picks from, not only the winner; show one of the three spots as two unlabelled quotes and ask which one hits, or neither; rename "Keep" to "Save to board".
2. **Several people, with letters (built 2026-12-25, this Mac only):** `people.py`, see below. Tenzing chose to build letters before testing them by hand. If fewer than 5 of about 10 people write one, or nobody wants to read the others, take them out. Still to test without code, the matching: each person writes a thought and gets two unlabelled letters, one matched to it and one random, and says which they would answer. **Pass:** at least 8 of 10 choose the matched one (guessing does that about 5% of the time).
3. **Online, by invite:** put `people.py` on a server. Check the rights to the quotes first. BookSum text is already never shown, but take it out of the copy that goes online.
4. **Learning:** first a person's own taste, then a re-sorter trained on choices from people who agreed. A new model goes live only if it beats the old one on choices it has never seen.

- **Pass:** at least 4 of 10 invited people come back in their second week without a reminder.
- Letters start with one featured quote a week, so they aren't scattered over 610,000 quotes. Each is read before it goes public, and can be reported and taken down. No likes, comments or follower counts. Letters are not used for training unless the writer separately agrees.
- "Unsigned" hides the name from readers, not from whoever runs the site. Say so.
- Don't train on Claude's picks without written permission from Anthropic. Ask about human choices between quotes Claude helped select, too.

### The several-people version
`people.py` and `people.html`, on port 4320 with their own `people.db`. The milestone 4 app and its `notebook.db` are untouched.

- Everyone gets a private link that works as their key. Whoever has the link is that person, so it must not be shared.
- **Today's three** (the feed, on the first page): one a day, from the person's own past thoughts only. Nobody's writing appears in anyone else's.
  - *New company:* a thought they saved something for, else their oldest, searched again without anything they have been shown.
  - *Against you:* the belief closest in meaning to their other beliefs (its embedding against each of theirs), so the one they keep coming back to.
  - *Somewhere you haven't been:* Claude reads their last 20 thoughts and names 4 directions none of them touch; the search looks there.
  - Every thought gets a turn before any gets a second. If nothing new fits one, it tries up to two more. A thought counts once it is 6 hours old.
  - Made in the morning (from 4 in New York) if they saw the last one, so someone who stops coming costs nothing more. Roughly 2 to 4 cents each (estimated).
  - First try, on 5 made-up thoughts over 2 days: 4 of the 6 quotes were good, in Claude’s judgment. The weak spot is New company, because the best match was usually shown the first time.
- **What the library couldn't answer** (under You, owner only): thoughts where a search found nothing or the quote was marked "Not for me". Other people's thoughts can be read there only if they said Kinship may learn from them, and never with a name. The rest are only counted. It is the shopping list for new sources.
- A letter answers one quote, signed or unsigned, private or sent. Nothing is public until the owner approves it. A report hides a letter until the owner looks.
- The owner's review page doesn't say who wrote a letter unless asked, for when someone may be in danger. The letter form and the joining page say the owner can look things up.
- **Not yet as the direction above says:** published letters go to everyone on the Letters page. Sending a line to the few people whose thoughts it fits is not built, and neither is kin.
- Two separate yes/no answers for training: thoughts and choices, and letters. Both start as no, and are asked on the You page, not when joining. Nothing trains on either yet.
- Leaving deletes everything a person wrote, public letters too.
- Made simpler on 2026-12-25: each quote has Save, Write back and Not for me. "Did its job? Yes / No" is gone here, so a yes is now a save, a letter or a pick between two. Something saved without naming a board goes to "Loose ends".
- Boards hold quotes and letters. Pictures are next to test: do descriptions of a picture's mood match thoughts better than what is in it? Start with the 236 CC0 images in `../design-library`.
- **Getting it to people (Tenzing asked for this on 2026-12-25):**
  - *Online since 2026-12-25, on AWS (Oregon):* one `m7i-flex.large` server (2 processors, 8 GB), reached only through a CloudFront https link. No login port is open; commands go through AWS Systems Manager. The owner's key, the Claude key and the address are in Parameter Store under `/kinship/`. `server/setup.sh` installs everything on a new server.
  - The models run at full size, on purpose: Tenzing doesn't want to trade quality for cost. The server's processor rounds inside the big multiplications (`has_amx` in `search.py`). On 14 made-up thoughts every list held the same quotes as on the Mac. The search takes 25 to 30 seconds a thought, plus Claude, one thought at a time (63 to 83 without that).
  - About $75 a month from $100 of AWS credits, so about 6 weeks.
  - Backed up every day, kept 7 days, so deleted writing is gone from backups within 8 days. The page says so.
  - Limits: 30 thoughts a day each and 100 for everyone together, about $2 a day.
  - Quotes link to their Wikiquote page and the You page names the licence (CC BY-SA 4.0). That covers Wikiquote's work, not every quote: recent authors may still hold rights. BookSum text is not in the server's copy.

## Experiment: can the re-sorter teach the fast model? (2026-12-25, not passed)
`distill.py`: the re-sorter scored about 67,000 pairs built from 2,000 short library quotes, and MiniLM's thought side was trained to rank them the same way. No Claude picks and no real thoughts were used for training. The pass rule was set before any result and is in the file.

- On the 50 real thoughts, its 100 closest held 44.0% of the re-sorter's 10 favourites, up from 39.6%. The gain of 4.4 points (95%: -0.2 to +9.2) misses the 5-point rule and could be luck. Better on 24 thoughts, worse on 12.
- **The free alternative won:** no training, but re-sorting 300 quotes instead of 100, held 64.2% (+24.6 points), and was never worse. A longer list can only gain on this measure, so it shows the 100 cut-off loses quotes the re-sorter likes, not that people would prefer them. That needs a blind test.
- Held-out loss was still falling after 6 rounds, so more practice pairs might help. The 50 thoughts have now been used for this once: tuning against them again would make them useless as a test.

## Data
Read-only from `../design-library/index/library.parquet` (columns are in that folder's README). Never copy it into git.

- `wikiquote`: 825,394 extracted lines. Noisy: includes film and TV dialogue, some non-English text, and `creator` is the page title, which can be a work or a topic instead of a person.
- `booksum`: 12,515 section summaries, mostly of classic literature. Good for "not alone", weak for "arsenal". The text belongs to the study-guide sites: personal use only, never publish it.

The real test thoughts are private. Where a result here names one, the wording has been swapped for a similar made-up example.

## Limits
- Similarity is not agreement. Embeddings put "I love solitude" near "I hate solitude", so modes 2 and 3 need a separate step that judges the relationship.
- "Divergent" can only mean "nothing in this library is close". It never proves originality.
- The machine is an M2 with 8 GB of memory and about 6 GB of free disk (2026-12-22). Use a small local embedding model, work in batches, and start with a filtered subset. Ask before any download over 1 GB.

## Run
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scan_pages.py       # once: page categories and source lines from the raw dump
.venv/bin/python filter.py           # writes data/rows.parquet and data/dropped.parquet
.venv/bin/python sample.py 20        # read random kept rows; add "dropped" for the rejects
.venv/bin/python index.py            # both search indexes, about 10-15 min; add 50000 for a quick subset
.venv/bin/python test_search.py      # check both searches against slow, obvious versions
ant auth login                       # once, for "against you"; or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
.venv/bin/python app.py               # the app, at http://localhost:4310 (or double-click Kinship.command)
.venv/bin/python people.py            # the several-people version, at http://localhost:4320
.venv/bin/python test_people.py       # can people see or change each other's things?
.venv/bin/python search.py            # type thoughts one after another, q to stop
.venv/bin/python search.py "your thought" --claim "what you believe about it"
.venv/bin/python score.py            # judge each method's top 5, blind; q stops, run again to continue
```
