"""Geocoder interface with reproducible fixtures and opt-in live Photon requests."""
import json
import os
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from .calculator import coordinates


class FixtureGeocoder:
    def __init__(self, places):
        self.places = {k.casefold(): v for k, v in places.items()}

    def lookup(self, query):
        if query.casefold() not in self.places:
            raise ValueError(f"No fixture for {query}")
        point = self.places[query.casefold()]
        lat, lon = coordinates(point)
        return {"name": query, "lat": lat, "lon": lon, "source": "synthetic offline fixture"}


class PhotonGeocoder:
    """One request per uncached lookup; failures are surfaced, not fabricated."""
    def __init__(self, endpoint=None, timeout=10):
        self.endpoint = endpoint or os.getenv("PHOTON_ENDPOINT", "https://photon.komoot.io/api/")
        if urlparse(self.endpoint).scheme != "https":
            raise ValueError("Photon endpoint must use HTTPS")
        self.timeout = timeout
        self.cache = {}

    def lookup(self, query):
        key = query.strip().casefold()
        if key in self.cache:
            return dict(self.cache[key])
        req = Request(self.endpoint + "?" + urlencode({"q": query, "limit": 1}),
                      headers={"User-Agent": "ToolAugmentedRAG/0.1", "Accept": "application/json"})
        with urlopen(req, timeout=self.timeout) as response:
            data = json.load(response)
        features = data.get("features", [])
        if not features:
            raise ValueError(f"No geocoding match for {query}")
        feature = features[0]
        lon, lat = feature["geometry"]["coordinates"][:2]
        lat, lon = coordinates({"lat": lat, "lon": lon})
        properties = feature.get("properties", {})
        result = {"name": properties.get("name", query), "query": query, "lat": lat, "lon": lon,
                  "source": "Photon / OpenStreetMap", "match": properties}
        self.cache[key] = result
        return dict(result)
