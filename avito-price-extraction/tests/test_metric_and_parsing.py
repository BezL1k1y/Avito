import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avito_price_pipeline_semantic import exact_metric, parse_payload


def test_metric_matches_task_definition():
    m = exact_metric(["500", "NONE", "160к"], ["500", "NONE", "150к"])
    assert m["C"] == 1
    assert m["P"] == 2
    assert m["T"] == 2
    assert m["f1"] == 0.5


def test_payload_side_semantics():
    data = '[{"text":"предложу 5000","side":false},{"text":"цена 6000","side":true}]'
    msgs = parse_payload(data, "x")
    assert msgs[0]["side"] is False
    assert msgs[1]["side"] is True
