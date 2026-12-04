import gzip
import json

import evaluate_packed_research as evaluation
import pytest


def test_partial_primary_evaluation_resumes_without_publishing_incomplete_rows(
    tmp_path, monkeypatch
):
    records = []
    for stage in ("photo", "known", "unseen"):
        source = tmp_path / stage
        source.write_text(stage)
        records.append(
            {"stage": stage, "arrays": {"path": str(source), "sha256": evaluation.sha(source)}}
        )
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"records": records}))
    monkeypatch.setattr(evaluation, "CANONICAL", index)
    monkeypatch.setattr(evaluation, "INDEX_SHA", evaluation.sha(index))
    output, cache = tmp_path / "output", tmp_path / "cache"
    output.mkdir()
    published = output / "primary-rows.jsonl.gz"
    published.write_bytes(b"previous complete evaluation")
    calls = []

    def score(_model, record):
        stage = record["stage"]
        calls.append(stage)
        if stage == "photo":
            return [
                {"stage": stage, "id": i, "metrics": {"srgb_psnr": 37.0}}
                for i in range(427)
                for _ in range(28)
            ]
        if calls == ["photo", "known"]:
            raise RuntimeError("interrupted")
        return [
            {"stage": stage, "scene": i, "pair": 1, "metrics": {"sensor_psnr": 54.0}}
            for i in range(8 if stage == "known" else 10)
            for _ in range(9)
        ]

    monkeypatch.setattr(evaluation, "_primary_batch", score)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluation.primary(None, output, cache=cache)
    assert published.read_bytes() == b"previous complete evaluation"
    stats = evaluation.primary(None, output, cache=cache)
    assert calls == ["photo", "known", "known", "unseen"]
    assert stats["means"] == {"photo": 37.0, "known": 54.0, "unseen": 54.0}
    assert stats["counts"] == {"photo": 11956, "known": 72, "unseen": 90}
    with gzip.open(published, "rt") as handle:
        assert sum(1 for _ in handle) == sum(stats["counts"].values())
    clean_digest = evaluation.sha(published)
    (tmp_path / "known").write_text("changed input")
    with pytest.raises(ValueError, match="Observation hash mismatch"):
        evaluation.primary(None, output, cache=cache)
    assert evaluation.sha(published) == clean_digest
