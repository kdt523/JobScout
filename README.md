# Talent Market Scout

A LangGraph agent that turns a hiring request such as *"Data Analyst, Bangalore"* into a talent market brief:
how many employers are hiring, what they pay, which skills they ask for, and how hard the role will be to fill.
Every number in the brief is computed in Python from real job postings ([Adzuna](https://www.adzuna.co.uk)).
The model clarifies the request, plans the search, reads skills off postings and writes the judgement parts.

**Live demo:** https://jobscout-hvqkarruw489zk7fydncuc.streamlit.app/ (runs on free-tier quotas, so it may be slow or briefly rate-limited)

```
$ python main.py "Engineer, Texas"
  done: assess_request

A few questions before I search:
  Which kind of engineer: software, civil, mechanical, or electrical?
  > Software engineer
  Texas is a large state. Could you specify a city like Austin, Dallas, or Houston, or do you want to search all of Texas?
  > Austin
  done: clarify
  done: assess_request
  done: plan_search

Search plan: Software Engineer / Software Developer in Austin, Texas (us), last 30 days, aiming for 30 relevant postings.
  Press Enter to approve, or say what to change
  >
  done: review_plan
  done: fetch_postings
  done: extract_skills
  done: analyse_market
  done: write_brief

# Talent market brief: Software Engineer, Austin, Texas
...
| Pay | Employer-stated pay has a median of USD 169,000 a year, with the middle 50% between USD 138,800 and USD 197,000 (from 6 postings). | Low | 6 |
```

Sample outputs: [`samples/`](samples/) holds one clear request and one ambiguous one.

## How it works

```mermaid
graph TD
    START([start]) --> assess[assess_request<br/><i>LLM: spec + is it clear?</i>]
    assess -. unclear .-> clarify[clarify<br/><i>interrupt: ask 1-3 questions</i>]
    clarify -- "Command(resume=answers)" --> assess
    assess -. clear .-> plan[plan_search<br/><i>LLM: titles, place, country,<br/>date range, target count</i>]
    plan -. covered country .-> review[review_plan<br/><i>interrupt: approve or change the plan</i>]
    review -- "changes: re-plan" --> plan
    review -. approved .-> fetch[fetch_postings<br/><i>LLM picks search_jobs calls</i>]
    plan -. no Adzuna data there .-> analyse
    fetch -. "below the target,<br/>at most 2 times" .-> broaden[broaden<br/><i>older ads, wider titles/area</i>]
    broaden --> fetch
    fetch == "enough, or 3 rounds done:<br/>one Send per 200 postings" ==> skills[extract_skills x N<br/><i>LLM: skills per posting,<br/>batches in parallel</i>]
    fetch -. no postings .-> analyse
    skills --> analyse[analyse_market<br/><i>join: Python computes<br/>demand, pay, skill counts</i>]
    analyse --> brief[write_brief<br/><i>code: insights + numbers<br/>LLM: summary, outlook</i>]
    brief --> END([end])
```

| Requirement | Where |
|---|---|
| StateGraph with typed state | `scout/state.py` (`ScoutState` TypedDict, append-only lists via reducers), `scout/graph.py` |
| Pause and resume | `clarify` calls `interrupt()`; `main.py` resumes with `Command(resume=answers)` |
| Second pause: approve or edit the plan | `review_plan` shows the plan before any API call; changes go back to `plan_search` (at most 2) |
| Checkpointer | `InMemorySaver`, one `thread_id` per run |
| Conditional edges | `route_after_assess` (clear?), `route_after_plan` (covered country? reviewed?), `route_after_review` (approved?), `route_after_fetch` (enough postings?) |
| Tool bound to the model | `search_jobs` (`@tool`, `scout/tools.py`) via `bind_tools` in `fetch_postings` |
| Structured output | Pydantic models in `scout/schemas.py`, filled with `with_structured_output` |
| Batching over 200 postings, in parallel (Send API) | `route_after_fetch` returns one `Send("extract_skills", batch)` per 200 postings; the batches run in parallel, their results merge through a reducer, and `analyse_market` joins them (Python does all the counting) |
| Long-term memory (Store) | `scout/memory.py`: a `SqliteStore` keeps each user's stated currency and work mode across runs; a later request that leaves them out uses the saved values, listed in the brief's assumptions |
| Web UI handling the pauses | `streamlit_app.py`: the same graph; questions and plan approval become forms, steps show live, the brief renders with downloads. Deployed on [Streamlit Community Cloud](https://jobscout-hvqkarruw489zk7fydncuc.streamlit.app/) |
| Retry and fallback model | `scout/llm.py`: retry on per-minute rate limits, then fall back along `LLM_FALLBACK_MODELS` |

### The state, field by field

`ScoutState` (`scout/state.py`) is the one record every node reads and writes. List fields marked *append* use a
reducer, so each node adds to them instead of overwriting.

| Field | Written by | Meaning |
|---|---|---|
| `request` | start | The hiring request as typed |
| `spec` | assess_request | Normalised role, location and optional seniority, work mode, currency (`RoleSpec`) |
| `is_clear` | assess_request | Whether the spec is specific enough to search; drives decision 1 |
| `questions` | assess_request, clarify | Questions waiting for the user; cleared once answered |
| `clarifications` *append* | clarify | Every question and answer so far; shown in the brief's run notes |
| `clarify_rounds` | clarify | Pauses so far; capped at 2, then the agent proceeds on stated assumptions |
| `assumptions` | assess_request | Guesses made to fill gaps; shown in the brief |
| `plan` | plan_search, broaden | Title variants, location, country (null if not covered), date range, target count (`SearchPlan`) |
| `review_plan` | start | Whether to pause for plan approval (on in the CLI, `--no-review` turns it off) |
| `plan_feedback` *append* | review_plan | Changes the user asked for; sent to the planner, at most 2 |
| `plan_approved` | review_plan | The user approved the plan; drives the review decision |
| `postings` *append* | fetch_postings | Relevant, de-duplicated postings: the evidence behind every number |
| `searches` *append* | fetch_postings | Every search call: arguments, returned, kept, titles left out, errors |
| `fetch_rounds` | fetch_postings | Search rounds so far; with the posting count, drives decision 3 |
| `notes` *append* | several | Broadenings, API errors, shortfalls, caveats; shown in the brief |
| `skill_batches` *append* | extract_skills | Skills per posting from each parallel batch, re-ordered and merged by analyse_market |
| `analysis` | analyse_market | Demand, pay and skill statistics, computed in Python |
| `brief` | write_brief | The final `MarketBrief` |

### Confidence thresholds

Each insight's confidence is a rule on how many postings stand behind it (`scout/config.py`):

| Finding | High | Medium | Low | Why |
|---|---|---|---|---|
| Demand (counts, recency, employers) | 50+ | 20-49 | under 20 | A market-wide share needs a broad sample; under 20, one employer's batch of ads can swing it |
| Pay (median, middle 50%) | 30+ | 10-29 | under 10 | A median settles from about 30 values; under 10 a single outlier moves it. No band at all under 5 |
| Skills | 15+ | 5-14 | under 5 | A skill named in 15+ postings is a clear pattern; in under 5 it is anecdote |

**Who does what.** The model never produces a number. Python computes counts, the median and middle 50% of pay,
the share of postings that disclose pay, and skill counts (each skill once per posting, spelling variants merged).
The model writes the summary, job title and outlook from an evidence sheet, and a number guard replaces any text
that cites a figure not in that sheet. Confidence tags come from fixed thresholds on the posting count behind each
finding (`scout/config.py`).

## Setup

Python 3.12.

```bash
git clone https://github.com/kdt523/JobScout && cd JobScout
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then fill it in
```

`.env` needs:
- `LLM_MODEL` as `provider:model`. Gemini's free tier works, for example `google_genai:gemini-3.5-flash` with a
  key from [Google AI Studio](https://aistudio.google.com) in `GOOGLE_API_KEY`. Claude works too:
  `anthropic:claude-opus-5-5` with `ANTHROPIC_API_KEY`.
- Optional `LLM_FALLBACK_MODELS`: comma-separated models tried when the main one fails or its daily quota is used up.
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`, free from [developer.adzuna.com](https://developer.adzuna.com).

## Run

```bash
python main.py "Data Analyst, Bangalore"
python main.py "Engineer, Texas" --out samples/engineer-texas
```

If the request is ambiguous the agent asks up to 3 questions. Before searching it shows the plan: press Enter to
approve, or type a change such as "also search BI Analyst, last 60 days" (`--no-review` skips this).
A date range you set is kept: broadening then widens only titles and area.
A currency or work mode you state is remembered for next time (`--user NAME` keeps separate preferences per client;
they are stored in `.cache/preferences.db`). Each run writes three files to
`runs/<request>/` (or `--out`):

| File | Contents |
|---|---|
| `brief.json` | The `MarketBrief` model: summary, insights (each with confidence and posting count), recommendations (title, salary band, top skills), outlook (Favourable / Competitive / Hard to fill + reason), run notes (questions asked, searches made, assumptions, notes) |
| `brief.md` | The same brief as a readable report |
| `postings.json` | Every posting the brief was built from, with links, so any figure can be traced back |

### Web UI

```bash
streamlit run streamlit_app.py
```

Or use the deployed copy: https://jobscout-hvqkarruw489zk7fydncuc.streamlit.app/

Type a request (or pick an example). The agent's steps appear as it works; its questions and the search plan
appear as forms; the brief renders on the page with buttons to download `brief.json`, `brief.md` and
`postings.json`. The sidebar sets the client name (whose preferences to use) and whether to review the plan.

Tests run offline with a fake model and a fake jobs API, including the web UI through Streamlit's `AppTest`:
`python -m pytest`.

## Limitations

- **One data source.** Adzuna covers 19 countries. Elsewhere (for example Japan) the agent says so and offers a
  covered market; it never searches the wrong one.
- **Snippets, not full ads.** Adzuna returns about 500 characters of each description, so skill counts understate
  demand and are usually tagged Low confidence.
- **Pay disclosure is low.** Adzuna's own salary estimates are excluded from pay figures, which leaves only
  employer-stated pay (6 postings in each sample, about 12%). Below 5 stated salaries no band is recommended.
- **No supply data.** Postings show demand only, so the outlook is inferred from demand, posting pace and employer
  spread.
- **No currency conversion.** Pay is reported in the postings' currency; a request for another currency is noted.
- **Work mode is not filterable.** Adzuna cannot filter remote vs onsite, so a remote request gets all postings,
  with a note.
- **Free-tier speed.** On Gemini's free tier (5 requests a minute), a run can pause for up to a minute between
  steps while the client waits out the rate limit.
- **Relevance is by title.** A posting counts only if its title contains every word of one planned title variant.
  This keeps out adjacent jobs, but can miss unusual titles for the same role; the run notes list the most common
  titles that were left out.

## Layout

```
main.py             CLI: run, answer questions, save outputs
streamlit_app.py    web UI over the same graph
scout/graph.py      nodes and edges, all routing decisions
scout/nodes.py      one function per node
scout/state.py      the typed graph state
scout/schemas.py    Pydantic models for model output and the brief
scout/prompts.py    every prompt
scout/llm.py        model setup, retry and fallback
scout/tools.py      the search_jobs tool (Adzuna, cached on disk)
scout/analysis.py   demand, pay and skill statistics (pure Python)
scout/brief.py      insights, confidence, number guard, brief assembly
scout/memory.py     saved preferences (LangGraph Store)
scout/render.py     Markdown and file output
```

Job data: [The Adzuna API](https://www.adzuna.co.uk).
