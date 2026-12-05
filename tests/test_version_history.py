import json

import plot_version_history as history
import pytest


def photo_study(tmp_path, monkeypatch, filename):
    results = tmp_path / "docs/results"
    results.mkdir(parents=True)
    summary = {
        "models": [{"label": "V104", "sha256": "a" * 64, "step": 20000}],
        "overall": [
            {"model": "V104", "kind": "photo", "metrics": {"srgb_psnr": {"mean": 36.8}}},
            {"model": "V104", "kind": "synthetic", "metrics": {"srgb_psnr": {"mean": 50.0}}},
        ],
        "sources": 443,
        "precision": "float32",
    }
    (results / filename).write_text(json.dumps({"runs": {"full427": summary}}))
    monkeypatch.setattr(history, "REPO", tmp_path)
    monkeypatch.setattr(history, "STUDIES", [(filename, [104], "review.md")])


def test_declared_photo_panel_does_not_fabricate_camera_scores(tmp_path, monkeypatch):
    photo_study(tmp_path, monkeypatch, "v104-reviewed-corpus-photo-statistics-v1.json")
    points, evidence = history.collect()
    assert len(evidence) == len(points) == 1
    assert history.metric_points(points, "photo_srgb_PSNR") == ([104], [36.8])
    assert history.metric_points(points, "known_CFA_PSNR") == ([], [])
    assert history.metric_points(points, "unseen_CFA_PSNR") == ([], [])
    assert history.metric_text(points[0], "known_CFA_PSNR") == "pending"


def test_undeclared_missing_camera_panels_still_fail(tmp_path, monkeypatch):
    photo_study(tmp_path, monkeypatch, "complete-study.json")
    with pytest.raises(AssertionError):
        history.collect()


def test_declared_camera_panels_do_not_fabricate_a_full_photo_score(tmp_path, monkeypatch):
    results = tmp_path / "docs/results"
    results.mkdir(parents=True)
    filename = "v111-camera-complete-v1.json"
    comparisons = [
        {
            "panel": panel,
            "kind": "real",
            "metric": "sensor_psnr",
            "sources": count,
            "first": "V111-final20000",
            "second": "V104-final20000",
            "first_checkpoint_sha256": "a" * 64,
            "second_checkpoint_sha256": "b" * 64,
            "first_source_balanced_mean": value,
            "second_source_balanced_mean": 54.0,
        }
        for panel, count, value in [("known", 4, 54.25), ("unseen", 5, 53.94)]
    ]
    (results / filename).write_text(json.dumps({"comparisons": comparisons}))
    monkeypatch.setattr(history, "REPO", tmp_path)
    monkeypatch.setattr(history, "STUDIES", [(filename, [111], "review.md")])
    points, _ = history.collect()
    assert history.metric_points(points, "known_CFA_PSNR") == ([111], [54.25])
    assert history.metric_points(points, "unseen_CFA_PSNR") == ([111], [53.94])
    assert history.metric_points(points, "photo_srgb_PSNR") == ([], [])
    assert history.metric_text(points[0], "photo_srgb_PSNR") == "pending"


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), True])
def test_unfinished_or_invalid_values_cannot_be_plotted_as_measurements(invalid):
    with pytest.raises(ValueError, match="must be finite"):
        history.metric_points([{"version": 104, "photo_srgb_PSNR": invalid}], "photo_srgb_PSNR")


def test_each_camera_series_uses_only_its_own_completed_endpoints():
    points = [
        {"version": 102, "known_CFA_PSNR": 54.2, "unseen_CFA_PSNR": 53.9},
        {"version": 104, "known_CFA_PSNR": 54.3},
    ]
    assert history.metric_points(points, "known_CFA_PSNR") == ([102, 104], [54.2, 54.3])
    assert history.metric_points(points, "unseen_CFA_PSNR") == ([102], [53.9])


def test_named_camera_endpoint_uses_plot_position_without_a_version_or_photo_score():
    point = {"version": None, "label": "Corpus 100k", "plot_position": 143, "known_CFA_PSNR": 54.3}
    assert history.endpoint_label(point) == "Corpus 100k"
    assert history.metric_points([point], "known_CFA_PSNR") == ([143], [54.3])
    assert history.metric_points([point], "photo_srgb_PSNR") == ([], [])


def test_named_reference_binds_the_evaluated_checkpoint():
    point = {"version": None, "endpoint": "scale-long100k", "checkpoint_sha256": "a" * 64}
    points = [dict(point, endpoint="control"), point]
    selection = {"preferred_endpoint": "scale-long100k", "checkpoint": {"sha256": "a" * 64}}
    assert history.working_reference(points, selection) is point
    selection["checkpoint"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="differs"):
        history.working_reference(points, selection)


def test_historical_registry_uses_its_recorded_numbered_reference():
    points = [{"version": 104}, {"version": 120}]
    selected = {"preferred_version": 104, "explicit_recommendation_override": 120}
    assert history.working_reference(points, selected) is points[1]
    assert history.working_reference(points, selected, 104) is points[0]


def test_packed_history_binds_all_four_comparable_endpoints_and_composed_flow():
    points, evidence = history.collect_packed_research()
    registry = json.loads(
        (history.REPO / "docs/results/version-PSNR-history-corpus-v17.json").read_text()
    )
    assert all(point in registry["points"] for point in points)
    assert all(item in registry["sources"] for item in evidence)
    assert len(points) == 4
    by_name = {p["endpoint"]: p for p in points}
    flow = by_name["packed-unfolded-flow"]
    assert (
        flow["evaluation_metadata"]["parent_sha256"]
        == by_name["packed-unfolded-qat"]["checkpoint_sha256"]
    )
    assert all(all(p[k] is not None for k in history.METRICS.values()) for p in points)


def test_native_corpus_history_reproduces_the_source_bound_registry():
    points, evidence = history.collect_native_corpus()
    assert [point["step"] for point in points] == [1000, 5000, 18_000, 50_000, 100_000]
    path = (
        history.REPO
        / f"docs/results/version-PSNR-history-corpus-v{history.CORPUS_REGISTRY_VERSION}.json"
    )
    registry = json.loads(path.read_text())
    assert points and all(point in registry["points"] for point in points)
    assert all(item in registry["sources"] for item in evidence)
    assert all(point["inference_policy"].startswith("EMA, CUDA IEEE FP32") for point in points)


def test_direct_ca_history_binds_canonical_rows_and_the_distributed_model():
    points, sources = history.collect_direct_ca()
    path = (
        history.REPO
        / f"docs/results/version-PSNR-history-corpus-v{history.CORPUS_REGISTRY_VERSION}.json"
    )
    registry = json.loads(path.read_text())
    assert len(points) == 1 and points[0] in registry["points"]
    assert all(source in registry["sources"] for source in sources)


@pytest.mark.parametrize(
    "endpoint", [key for key in history.CA_ENDPOINTS if key != "direct-ca-v1"]
)
def test_spectral_endpoint_binds_parent_and_all_standard_panels(endpoint):
    points, sources = history.collect_direct_ca(endpoint)
    directory = history.REPO / "docs/results"
    registry = json.loads(
        (
            directory / f"version-PSNR-history-corpus-v{history.CORPUS_REGISTRY_VERSION}.json"
        ).read_text()
    )
    assert len(points) == 1 and points[0] in registry["points"]
    assert all(source in registry["sources"] for source in sources)


@pytest.mark.parametrize("endpoint", list(history.NATIVE_SENSOR_ENDPOINTS))
def test_native_sensor_endpoint_binds_measured_panels_and_training_sources(endpoint):
    points, sources = history.collect_native_sensor(endpoint)
    registry = json.loads((history.REPO / "docs/results" / f"version-PSNR-history-corpus-v{history.CORPUS_REGISTRY_VERSION}.json").read_text())
    assert points[0] in registry["points"]
    assert all(entry in registry["sources"] for entry in sources)
