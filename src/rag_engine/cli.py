"""Run retrieval, an offline example plan, or opt-in live Gemini orchestration."""
import argparse
import json
from pathlib import Path
from .retrieval import load_documents, LexicalIndex, SemanticIndex
from .dispatcher import Dispatcher
from .geocoding import FixtureGeocoder, PhotonGeocoder
from .evaluation import evaluate


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=Path("examples/documents"))
    parser.add_argument("--backend", choices=["lexical", "semantic"], default="lexical")
    parser.add_argument("--device", default=None, help="Semantic encoder device, e.g. cpu or cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("search")
    p.add_argument("query"); p.add_argument("--k", type=int, default=3)
    p = commands.add_parser("demo")
    p.add_argument("--plan", default="examples/plan.json")
    p.add_argument("--places", default="examples/places.json")
    p = commands.add_parser("evaluate")
    p.add_argument("--judgments", default="examples/judgments.json"); p.add_argument("--k", type=int, default=3)
    p = commands.add_parser("ask")
    p.add_argument("question"); p.add_argument("--model", default=None)
    args = parser.parse_args(argv)
    chunks = load_documents(args.documents)
    index = SemanticIndex(chunks, device=args.device) if args.backend == "semantic" else LexicalIndex(chunks)
    if args.command == "search":
        result = index.search(args.query, args.k)
    elif args.command == "evaluate":
        result = evaluate(index, read_json(args.judgments), args.k)
    elif args.command == "demo":
        result = Dispatcher(index, FixtureGeocoder(read_json(args.places))).execute(read_json(args.plan))
    else:
        from .llm import GeminiBackend
        backend = GeminiBackend(args.model)
        plan = backend.plan(args.question)
        result = Dispatcher(index, PhotonGeocoder()).execute(plan)
        result["answer"] = backend.synthesize(args.question, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if isinstance(result, dict) and result.get("status") == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
