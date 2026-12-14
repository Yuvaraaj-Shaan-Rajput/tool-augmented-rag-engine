"""Explicit numeric operations. No evaluation of model-generated Python."""
import math


def number(value):
    if type(value) not in (int, float):
        raise ValueError("Expected a finite numeric value")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite numeric value") from exc
    if not math.isfinite(result):
        raise ValueError("Expected a finite numeric value")
    return result


def coordinates(value):
    if not isinstance(value, dict) or not {"lat", "lon"} <= value.keys():
        raise ValueError("Coordinates require lat and lon")
    lat, lon = number(value["lat"]), number(value["lon"])
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Coordinates out of range")
    return lat, lon


def haversine(start, end):
    lat1, lon1 = coordinates(start)
    lat2, lon2 = coordinates(end)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(lon2-lon1)/2)**2
    a = min(1.0, max(0.0, a))
    return 2 * 6371000 * math.atan2(math.sqrt(a), math.sqrt(1-a))


def calculate(operation, **args):
    if operation == "distance_km" and set(args) == {"start", "end"}:
        return {"value": haversine(args["start"], args["end"])/1000, "unit": "km", "method": "great-circle distance"}
    if operation == "travel_minutes" and set(args) == {"distance_km", "speed_kmh"}:
        d, s = number(args["distance_km"]), number(args["speed_kmh"])
        if d < 0 or s <= 0:
            raise ValueError("Distance must be nonnegative and speed positive")
        return {"value": number(d/s*60), "unit": "minutes", "method": "constant-speed straight-line estimate", "assumed_speed_kmh": s}
    raise ValueError("Unsupported operation or unexpected arguments")
