# KGM Encounter Pipeline

End-to-end pipeline:
**TSV → AllegroGraph triples → Encounter composites → subgraph → normalized event JSON → deterministic narrative → LLM narrative (OpenAI).**

## Files
- `kg_pipeline.py` — main pipeline script (combined-output mode)
- `requirements.txt` — Python dependencies
- `.env.example` — template env; copy to `.env` and fill secrets
- `.gitignore` — keep secrets/outputs out of git
- `sample_data/rawevents.sample.tsv` — tiny sample TSV (schema reference)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env         # fill in OPENAI_API_KEY etc.
```

Make sure AllegroGraph is running and reachable at AG_HOST:AG_PORT.

## Run
```bash
python kg_pipeline.py
```

## Outputs (combined artifacts only)
- `encounters_all.json` — NDJSON (one JSON object per line)
- `encounters_all_array.json` — array of all event objects
- `subgraphs_all.json` — dict mapping encounterId → subgraph
- `verification_all.csv` — aggregated verification checks
- `narratives_deterministic_all.md` — combined deterministic narratives
- `narratives_llm_all.md` — combined LLM narratives

> To keep per-encounter files too, set `WRITE_PER_ENCOUNTER=True` inside `kg_pipeline.py`.
