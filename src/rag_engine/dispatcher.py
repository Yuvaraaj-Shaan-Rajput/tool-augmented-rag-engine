"""Bounded, validated JSON plans with explicit dependencies and execution traces."""
import json
import re
from .calculator import calculate
from .retrieval import _validate_search

MAX_STEPS = 12
TOOLS = {"retrieve", "geocode", "calculate"}


def parse_plan(raw):
    if isinstance(raw, str):
        if len(raw) > 20000:
            raise ValueError("Plan exceeds size limit")
        raw = json.loads(raw)
    if not isinstance(raw, dict) or set(raw) != {"steps"}:
        raise ValueError("Plan must contain only steps")
    steps = raw["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"Plan must contain 1–{MAX_STEPS} steps")
    seen = set()
    previous = {}
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"id", "tool", "args"}:
            raise ValueError("Step requires id, tool and args")
        sid, tool, args = step["id"], step["tool"], step["args"]
        if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,39}", sid) or sid in seen:
            raise ValueError("Invalid or duplicate step id")
        if not isinstance(tool, str) or tool not in TOOLS or not isinstance(args, dict):
            raise ValueError("Unknown tool or invalid args")
        _validate_refs(args, seen)
        if tool == "retrieve" and (not {"query"} <= args.keys() or not args.keys() <= {"query", "k"}):
            raise ValueError("retrieve requires query and optional k")
        if tool == "geocode" and set(args) != {"query"}:
            raise ValueError("geocode requires query")
        if tool == "calculate":
            op = args.get("operation")
            if op == "distance_km":
                if set(args) != {"operation", "start", "end"} or not all(isinstance(args[k], dict) and set(args[k]) == {"$ref"} for k in ("start", "end")):
                    raise ValueError("Distance requires references to earlier coordinate results")
            elif op == "travel_minutes":
                if set(args) != {"operation", "distance_km", "speed_kmh"} or not isinstance(args["distance_km"], dict) or set(args["distance_km"]) != {"$ref"}:
                    raise ValueError("Travel time requires a reference to the distance result")
            else:
                raise ValueError("Unknown calculator operation")
        if tool == "calculate" and op == "distance_km":
            for key in ("start", "end"):
                if previous.get(args[key]["$ref"]) != ("geocode", None):
                    raise ValueError("Coordinates must come from earlier geocoding steps")
        if tool == "calculate" and op == "travel_minutes":
            parts = args["distance_km"]["$ref"].split(".")
            if len(parts) != 2 or parts[1] != "value" or previous.get(parts[0]) != ("calculate", "distance_km"):
                raise ValueError("Travel time must consume an earlier distance value")
        previous[sid] = (tool, args.get("operation"))
        seen.add(sid)
    return steps


def _validate_refs(value, seen):
    if isinstance(value, dict):
        if "$ref" in value:
            ref = value["$ref"]
            if set(value) != {"$ref"} or not isinstance(ref, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,39}(?:\.[a-zA-Z][a-zA-Z0-9_]*)*", ref) or ref.split(".")[0] not in seen:
                raise ValueError("Reference must point to an earlier step")
        else:
            for item in value.values():
                _validate_refs(item, seen)
    elif isinstance(value, list):
        for item in value:
            _validate_refs(item, seen)


def resolve(value, results):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            current = results
            for part in value["$ref"].split("."):
                if not isinstance(current, dict) or part not in current:
                    raise ValueError(f"Unavailable reference: {value['$ref']}")
                current = current[part]
            return current
        return {key: resolve(item, results) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, results) for item in value]
    return value


class Dispatcher:
    def __init__(self, index, geocoder):
        self.index = index
        self.geocoder = geocoder

    def execute(self, plan):
        steps = parse_plan(plan)
        results, trace = {}, []
        for step in steps:
            sid, tool = step["id"], step["tool"]
            try:
                args = resolve(step["args"], results)
                if tool == "retrieve":
                    output = self.index.search(**args)
                elif tool == "geocode":
                    _validate_search(args["query"], 1)
                    output = self.geocoder.lookup(**args)
                else:
                    output = calculate(**args)
            except Exception as exc:
                # Do not leak provider response bodies or credentials into saved traces.
                trace.append({"id": sid, "tool": tool, "status": "error", "error_type": type(exc).__name__})
                return {"status": "error", "results": results, "trace": trace}
            results[sid] = output
            trace.append({"id": sid, "tool": tool, "status": "ok", "args": args, "output": output})
        return {"status": "ok", "results": results, "trace": trace}
