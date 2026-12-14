# Tool-Augmented RAG Engine

A Python implementation of document retrieval and structured tool execution. The goal is to make the path from a question to its supporting text, geographic data and numerical estimates inspectable, rather than asking a language model to guess.

This is a standalone, newly written extension of my Spring 2026 graduate coursework on grounded generation at Stony Brook University. The original course notebook and instructor-provided materials are not included. The example corpus, plans and coordinate fixtures are synthetic and intended for reproducible tests.

## What it does

- Splits UTF-8 documents into overlapping chunks with stable source IDs.
- Supports a dependency-free lexical baseline and optional SentenceTransformer embeddings with FAISS exact cosine similarity search.
- Accepts bounded JSON tool plans; executes retrieval, geocoding and numerical operations through an explicit dispatcher.
- Uses references to actual earlier tool results rather than model-invented coordinates. The calculator accepts typed numeric arguments, not executable expressions.
- Generates a JSON execution trace including retrieved evidence and calculation assumptions.
- Supports optional Gemini-generated plans and grounded answer synthesis, plus live Photon/OpenStreetMap geocoding.
- Evaluates retrieval using Precision@K, Recall@K and reciprocal rank over labeled chunk IDs.

## Architecture

```mermaid
flowchart TD
    Q[User question] --> P[JSON plan: fixture or Gemini]
    P --> V[Validate plan and dependencies]
    V --> D[Dispatcher]
    D --> R[Retrieve evidence]
    D --> G[Geocode locations]
    G --> C[Typed calculator]
    R --> T[Results and execution trace]
    C --> T
    G --> T
    T --> S[Optional Gemini synthesis]
```

The live planner produces a single ordered plan before execution. It does not yet iteratively replan based on retrieval results. Geocoding returns point matches, not routes. Distances are great-circle estimates, and travel times are conditional on assumed speeds.

## Quick start (offline)

Python 3.10 or newer. Run from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
rag-engine demo
rag-engine search "historic ceramics" --k 1
rag-engine evaluate --k 1
```

The demo requires no credentials, model downloads or network connections. It executes a fixed five-step plan using three fictional text documents and two synthetic coordinate fixtures. Output is JSON with individual results and tool trace. The fixture distance is approximately 1.112 km and the estimated travel time at an assumed 5 km/h is 13.34 minutes. These are synthetic test values, not real-world routing data.

## Semantic retrieval (optional)

```bash
python -m pip install -e '.[semantic,dev]'
rag-engine --backend semantic --device cpu search "botanical tours" --k 1
rag-engine --backend semantic evaluate --k 1
```

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`. First use downloads model weights. Use `--device cuda` if your PyTorch/CUDA installation supports your GPU. The default chunk size is 180 words with a 30-word overlap; the encoder has a finite token limit, so long chunks may be truncated. The index is built in memory on each invocation, not persisted. The small demo is not a meaningful evaluation of semantic search quality.

## Live agent (optional)

```bash
python -m pip install -e '.[semantic,live,dev]'
```

Set `GEMINI_API_KEY` in your shell (PowerShell: `$env:GEMINI_API_KEY = 'your-key'`; bash: `export GEMINI_API_KEY='your-key'`). Set `GEMINI_MODEL` to a model available to your account if the default alias is unavailable. Do not commit keys. `.env.example` is a reference template, not automatically loaded.

Place your own shareable UTF-8 `.txt` documents in a directory and run:

```bash
rag-engine --documents path/to/documents --backend semantic ask "Estimate the straight-line travel time between London and Oxford at 80 km/h."
```

The live mode sends questions and retrieved context to the configured model provider and sends location queries to Photon. Do not supply confidential documents or private queries. Live requests may incur charges, fail due to quotas, or return ambiguous matches. Photon is queried only in live mode, with an in-process cache and a request timeout; use a suitable hosted or self-hosted endpoint for sustained workloads. Geographic data attribution: [OpenStreetMap contributors](https://www.openstreetmap.org/copyright); [Photon](https://github.com/komoot/photon). Gemini integration uses the [Google Gen AI SDK](https://googleapis.github.io/python-genai/).

## Verification and limitations

Local verification (December 2026): **30 tests passed, 1 skipped**. The five-step offline demo completed. The lexical baseline retrieved the labeled passage first for all three synthetic queries. This tiny hand-built fixture is a smoke test only, not evidence of generalization or live LLM accuracy. See `examples/verification.json` for the observed results.

The optional FAISS test is skipped when FAISS is absent. Real MiniLM inference, live Gemini calls, real Photon requests and GitHub Actions have not been exercised locally. The CI configuration runs offline tests on Python 3.10 and 3.12 and includes a separate FAISS test using a stub encoder. Dependencies are version-ranged, not lockfile-pinned. The model's answer is not automatically fact-checked; source IDs and traces support inspection but do not guarantee groundedness or eliminate prompt injection. The code is a prototype, not a production service.

## Project layout

```text
src/rag_engine/
  retrieval.py    # chunking, lexical and FAISS retrieval
  geocoding.py    # synthetic fixtures and optional Photon adapter
  calculator.py   # Haversine distance and bounded numeric operations
  dispatcher.py   # plan validation, references, execution traces
  llm.py          # optional Gemini planning and answer synthesis
  evaluation.py   # labeled retrieval metrics
  cli.py          # command-line interface
examples/         # original synthetic data and example plans
tests/           # unit tests and offline integration checks
.github/workflows/ci.yml
```

Next: larger labeled evaluation corpus, token-aware chunking, cached/persistent indexes, iterative evidence-driven planning and a small API interface. These are planned extensions, not completed features.
