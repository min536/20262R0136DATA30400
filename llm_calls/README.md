# External LLM API record

All external LLM API calls of this project: 274 calls to `gpt-4o-mini-2024-07-18` (limit 1,000), made on 2026-12-06 and 2026-12-07 (UTC).

| File | Content |
|---|---|
| `calls.jsonl` | The ledger. Two lines per call: `reserved` (the full request body, written before sending) and `completed` (HTTP status and the raw response text). 548 lines = 274 × 2 |
| `openai_usage_dashboard_20261219.png` | Usage page of the API account for 2026-11-01 to 2026-12-19: 274 requests |

| Stage | Calls | System prompt |
|---|---:|---|
| `pilot` | 12 | first prompt (564 characters) |
| `pilot_v2` | 12 | second prompt (2,549 characters) |
| `products` | 241 | second prompt |
| `recovery` | 9 | second prompt |

Each request has one system message (the prompt) and one user message with a numbered list of catalog lines (title, brand, features). The requests are built from `catalog.json` only by `operations/api_enrichment.py`. Both prompts are printed in the appendix of the report (`report/latex/prompt_v1.txt`, `prompt_v2.txt`). The API output is not used in the submitted prediction path; see `docs/plan/06_llm_api.md`.
