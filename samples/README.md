# Sample runs

| Folder | Request | Questions the agent asked → answers given |
|---|---|---|
| [`data-analyst-bangalore/`](data-analyst-bangalore/) | "Data Analyst, Bangalore" (clear) | none: the request was clear, so the agent went straight to the search |
| [`engineer-texas/`](engineer-texas/) | "Engineer, Texas" (ambiguous) | "Which kind of engineer: software, civil, mechanical, or electrical?" → *Software engineer*<br>"Texas is a large state. Could you specify a city like Austin, Dallas, or Houston, or do you want to search all of Texas?" → *Austin* |

Each folder holds:
- `brief.md`: the brief as a readable report
- `brief.json`: the same brief as structured data (the `MarketBrief` Pydantic model); the questions and answers are under `run_notes.questions`
- `postings.json`: every posting the brief was built from, with links to the original ads

Generated on 2026-12-12 with Gemini Flash on the free tier. Job data: [The Adzuna API](https://www.adzuna.co.uk).
