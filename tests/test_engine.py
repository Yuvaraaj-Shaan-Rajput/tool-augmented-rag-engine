import json
import math
from pathlib import Path
import pytest
from rag_engine.retrieval import chunk_text, load_documents, LexicalIndex, SemanticIndex, Chunk
from rag_engine.calculator import calculate, haversine
from rag_engine.dispatcher import Dispatcher, parse_plan
from rag_engine.geocoding import FixtureGeocoder, PhotonGeocoder
from rag_engine.evaluation import metrics_at_k, evaluate

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def fixture(name):
    return json.loads((EX / name).read_text())


@pytest.fixture
def index():
    return LexicalIndex(load_documents(EX / "documents"))


@pytest.fixture
def engine(index):
    return Dispatcher(index, FixtureGeocoder(fixture("places.json")))


def test_overlap():
    assert chunk_text("a b c d e f", 4, 2) == ["a b c d", "c d e f"]


@pytest.mark.parametrize("size,overlap", [(0,0),(4,4),(4,-1)])
def test_bad_chunk_config(size, overlap):
    with pytest.raises(ValueError): chunk_text("test", size, overlap)


def test_empty_document_directory(tmp_path):
    with pytest.raises(ValueError): load_documents(tmp_path)


def test_retrieval(index):
    assert index.search("historic ceramics", 20)[0]["id"] == "museum.txt#0"
    assert index.search("zzzz") == []


@pytest.mark.parametrize("k", [0,21,True,1.5])
def test_invalid_k(index, k):
    with pytest.raises(ValueError): index.search("query", k)


def test_distance_and_time():
    start, end = {"lat":0,"lon":0}, {"lat":0,"lon":1}
    assert haversine(start, start) == 0
    assert haversine(start,end) == pytest.approx(111194.9, rel=1e-5)
    assert haversine(start,{"lat":0,"lon":180}) == pytest.approx(math.pi*6371000)
    assert calculate("travel_minutes", distance_km=5, speed_kmh=5)["value"] == 60


@pytest.mark.parametrize("speed", [0,-1,float("inf"),True,"5"])
def test_invalid_speed(speed):
    with pytest.raises(ValueError): calculate("travel_minutes", distance_km=1, speed_kmh=speed)


def test_bad_coordinates():
    with pytest.raises(ValueError): haversine({"lat":91,"lon":0},{"lat":0,"lon":0})


def test_demo(engine):
    result = engine.execute(fixture("plan.json"))
    assert result["status"] == "ok"
    assert len(result["trace"]) == 5
    assert result["results"]["time"]["value"] == pytest.approx(13.34339,rel=1e-5)
    assert result["results"]["evidence"][0]["id"] == "harbor.txt#0"
    assert result["results"]["start"]["source"] == "synthetic offline fixture"


@pytest.mark.parametrize("plan", [
    {"steps":[]},
    {"steps":[{"id":"a","tool":"shell","args":{}}]},
    {"steps":[{"id":"a","tool":"calculate","args":{"operation":"eval","expression":"1+1"}}]},
    {"steps":[{"id":"a","tool":"geocode","args":{"query":{"$ref":"future"}}}]},
    {"steps":[{"id":"a","tool":"calculate","args":{"operation":"distance_km","start":{"lat":0,"lon":0},"end":{"lat":1,"lon":1}}}]},
    {"steps":[{"id":"a","tool":"geocode","args":{"query":"x"}}]*2},
    {"steps":[{"id":f"a{i}","tool":"geocode","args":{"query":"x"}} for i in range(13)]}
])
def test_reject_invalid_plan(plan):
    with pytest.raises(ValueError): parse_plan(plan)


def test_failed_lookup_stops_execution(engine):
    plan = fixture("plan.json")
    plan["steps"][1]["args"]["query"] = "Missing place"
    result = engine.execute(plan)
    assert result["status"] == "error"
    assert len(result["trace"]) == 2
    assert "distance" not in result["results"]


def test_bad_reference_stops_execution(engine):
    plan = fixture("plan.json")
    plan["steps"][-1]["args"]["distance_km"] = {"$ref":"distance.nonexistent"}
    with pytest.raises(ValueError): engine.execute(plan)


def test_evaluation(index):
    result = evaluate(index, fixture("judgments.json"), 1)
    assert result["queries"] == 3
    assert result["mean_precision"] == result["mean_recall"] == result["mrr"] == 1
    assert metrics_at_k([{"id":"x"}], {"x"}, 3)["precision"] == pytest.approx(1/3)


def test_photon_mock(monkeypatch):
    import io
    data = {"features":[{"geometry":{"coordinates":[20,10]},"properties":{"name":"Example"}}]}
    calls=[]
    def fake(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(json.dumps(data).encode())
    monkeypatch.setattr("rag_engine.geocoding.urlopen", fake)
    geo=PhotonGeocoder(endpoint="https://example.test/api/")
    assert geo.lookup("Example")["lat"] == 10
    assert geo.lookup("example")["lon"] == 20
    assert len(calls) == 1


def test_semantic_index_with_stub_encoder():
    pytest.importorskip("faiss")
    import numpy as np
    class Encoder:
        def encode(self, texts, **kwargs):
            return np.array([[1,0] if "alpha" in text else [0,1] for text in texts],dtype="float32")
    idx = SemanticIndex([Chunk("a","a","alpha"),Chunk("b","b","beta")],encoder=Encoder())
    assert idx.search("alpha",20)[0]["id"] == "a"
    assert len(idx.search("alpha",20)) == 2


def test_distance_rejects_non_geocoder_reference():
    plan = fixture("plan.json")
    plan["steps"][3]["args"]["start"] = {"$ref": "evidence"}
    with pytest.raises(ValueError): parse_plan(plan)
