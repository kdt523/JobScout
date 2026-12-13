# Talent Market Scout: design write-up

## Architecture

A LangGraph `StateGraph` over one typed state (`ScoutState`). Nine nodes, four decisions, one parallel fan-out:

`assess_request` → **clear?** → (`clarify` → back to assess) or `plan_search` → **covered country?** →
`review_plan` → **approved?** (or back to `plan_search` with the changes) → `fetch_postings` → **enough postings?** → (`broaden` → fetch again, at most twice) or one `Send` per 200 postings to parallel `extract_skills` batches → `analyse_market` (the join) → `write_brief`.

The core design choice is **who produces what**. The model does what needs language judgement: reading an
ambiguous request, choosing title variants and search calls, reading skills off each posting, and writing the
summary and outlook. Python does everything numeric: posting counts, employers, recency, the pay median and middle
50%, disclosure share, and skill counts (each skill once per posting, spelling variants merged by key and alias).
Insights are sentences filled by code, so their numbers are exact and every one traces back to `postings.json`.
The model's text passes a **number guard**: a figure that is not in the evidence sheet gets replaced. Confidence is
a fixed rule on the posting count behind each finding, not the model's opinion.

All model output is a Pydantic model via structured output, and the search is a `@tool` bound to the model, so the
model's choices arrive as validated data. The code then enforces the budget: no repeated searches, at most 2 calls
a round, stop once the plan's target (20-50, clamped) is met, and a title-relevance filter so broadening can't drift into
adjacent jobs.

## Human in the loop

`clarify` calls `interrupt()` with 1-3 questions; the run resumes with `Command(resume=answers)`. The
`InMemorySaver` checkpointer keeps the paused state by `thread_id`. The node has no side effects before
`interrupt()`, because LangGraph re-runs it on resume. Answers go back through `assess_request` rather than
straight on, so a vague answer can trigger one more, sharper question. After 2 rounds the agent proceeds on its
best reading and records each guess under assumptions in the brief. It only asks about what blocks a search (which
occupation, which place, or a country with no data); seniority, work mode and currency are never asked.

A second pause, `review_plan`, shows the search plan (titles, place, date range, target count) before any API call
is spent. Enter approves it; anything else is treated as a change request and sent back to `plan_search`, which
revises the plan and shows it again. After 2 changes the revised plan is used and the run notes say so.

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| Ambiguous role or place | Questions, at most 2 rounds, then stated assumptions |
| Location outside Adzuna's 19 countries | Asks whether a covered market helps; if not, skips the search and says why, instead of searching the wrong country |
| Too few postings | Broaden twice (older ads unless the user set the date range, other titles, wider area), then continue and say so; the notes name the titles that were left out |
| Jobs API error | Transient errors retried once; 4xx not retried; the failure is logged in the run notes and the run continues |
| Model rate limit or daily quota | Back off on per-minute limits; fall back to the next model on a daily quota or bad output |
| Model invents a number | The number guard replaces that sentence with code-written text and logs it |
| Model fails on the brief or skills | Code-written brief text, or skills from the remaining batches; noted |
| Thin evidence | Low confidence tags; no salary band below 5 employer-stated salaries |
| Adzuna salary estimates | Excluded from pay; counted and reported separately |

A rare-role test ("Marine Biologist, Perth") returned no matching ads in 6 searches. The brief said so plainly
instead of filling the gap with marine consultants and zoologists, and that test led to listing every search and
the near-miss titles in the run notes.

## What's next

1. **Better skill coverage.** Snippets are about 500 characters, so skills are undercounted. Fetching the full ad
   text, or adding a second source, would let skill findings reach High confidence.
2. **Currency conversion.** Saved and requested currencies are only noted today; converting pay with a dated
   exchange rate would make cross-market comparisons possible.
3. **A persistent checkpointer** (SQLite or Postgres) so a paused run survives a restart, and parallel searches
   within a round using the same Send pattern as the skill batches.
4. **Supply-side signal.** The outlook is inferred from demand only; candidate supply data would make it measured.
5. **Evaluation set.** A fixed list of requests with expected questions and plans, run on each prompt change, to
   catch regressions in clarification and planning quality.
