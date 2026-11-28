"""Smoke test: ``benchmarks/ood_scorecard.py`` runs end to end and writes valid output."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _no_constants(name: str) -> Any:
    raise ValueError(f"non-strict JSON constant {name}")


def test_pool_1_scorecard_writes_markdown_and_strict_json(tmp_path: Path) -> None:
    md, js = tmp_path / "scorecard.md", tmp_path / "scorecard.json"
    args = ["--pool", "1", "--repeats", "2", "--warmup", "1", "--output", str(md)]
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "ood_scorecard.py"), *args, "--json", str(js)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    payload = json.loads(js.read_text(), parse_constant=_no_constants)
    rows = payload["pipelines"]
    assert [r["pipeline"] for r in rows] == ["titanic", "bike_sharing", "california_housing"]
    assert payload["environment"]["timing"] == {"repeats": 2, "warmup": 1, "batch": 256}
    for r in rows:
        assert r["status"] == "pass" and r["target"] == "onnx-strict"
        assert r["adversarial"]["passed"] and r["adversarial"]["fuzz_rows_checked"] > 0
        assert r["prediction"]["predict"]["max_abs_err"] <= 1e-5
        assert r["prep"]["cols"] > 0
        assert 0 < r["model_onnx_bytes"] < r["bundle_bytes"] and r["onnx_nodes"] > 0
        for n in ("n1", "n256"):
            timing = r["latency"][n]
            assert timing["source_ms"] > 0 and timing["ort_ms"] > 0 and timing["speedup"] > 0
        assert r["isolation"] == "0 forbidden imports"

    text = md.read_text()
    for heading in ("# skiln OOD scorecard", "## Environment", "## Parity", "## Artifacts"):
        assert heading in text
    assert "**3/3** pipelines pass" in text
    table = [line for line in text.splitlines() if line.startswith("| 1 | `titanic`")]
    assert len(table) == 2  # one row in the parity table, one in the latency table
