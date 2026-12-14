# CourseGuard RAG

Grounded question-answering and abstention system for Columbia University COMS E6998-007 (Fall 2026) course policies and syllabus rules. Built to run out of the box with built-in policy passages (no PDF upload required) and optional PDF ingestion when course PDFs are placed in `data/`.

## Project Structure

```text
courseguard-rag/
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── policy_kb.py
│   └── rag_engine.py
├── demo/
│   ├── app.py
│   └── sample_inputs.json
├── experiments/
│   ├── evaluate.py
│   └── config.yaml
├── results/
│   └── README.md
├── tests/
│   └── test_smoke.py
└── data/
    └── README.md
```

## Setup

1. Install Python 3.10+ dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure environment variables (never commit real secrets):
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env` (free key available from Google AI Studio). If `GEMINI_API_KEY` is unset or offline, the system supports `--offline` / fallback extractive mode for smoke testing and reproducible local verification.

## Launch Demo

Run the interactive Streamlit comparison app (`no_rag`, `dense_rag`, and `hybrid_rerank`):

```bash
streamlit run demo/app.py
```

Or run a quick CLI check without Streamlit:

```bash
python -m src.rag_engine --query "How many late days are allowed for homework?" --mode hybrid_rerank --offline
```

## Run Evaluation & Smoke Tests

Run unit and smoke tests:

```bash
pytest -q
```

Run the 12-question benchmark comparing `no_rag`, `dense_rag`, and `hybrid_rerank` (saves `results/eval_results.csv` and `results/evaluation_chart.png`):

```bash
python experiments/evaluate.py --offline
```

Remove `--offline` when `GEMINI_API_KEY` is configured to evaluate live `gemini-2.5-flash` responses.

## Cost, Limitations, and Troubleshooting

- **API cost:** Uses Gemini API free tier (`gemini-2.5-flash`) for generation and lightweight local CPU models (`all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`) when installed, falling back to lexical TF/BM25 scoring if model downloads are unavailable.
- **Limitations:** Default evaluation set has 12 questions (10 in-scope policy items and 2 out-of-scope abstention probes). Built-in passages cover core grading, deadline, team-size, and syllabus items; place full PDFs in `data/` if querying additional pages.
- **Rate limits / network issues:** Increase `sleep_seconds` in `experiments/config.yaml` if hitting free-tier API rate limits, or pass `--offline` to verify retrieval and abstention locally.
