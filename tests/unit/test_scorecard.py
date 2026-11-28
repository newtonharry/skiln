"""``benchmarks/ood_scorecard.py`` runs end to end and writes valid, shareable output."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "ood_scorecard.py"


def _no_constants(name: str) -> Any:
    raise ValueError(f"non-strict JSON constant {name}")


def test_pool_1_scorecard_writes_markdown_and_strict_json(tmp_path: Path) -> None:
    md, js = tmp_path / "scorecard.md", tmp_path / "nested" / "dir" / "scorecard.json"
    args = ["--pool", "1", "--repeats", "2", "--warmup", "1", "--output", str(md)]
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--json", str(js)],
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

    # the committed Markdown names neither the JSON side output nor any host path
    assert "--json" not in text and str(tmp_path) not in text
    assert "uv run python benchmarks/ood_scorecard.py --pool 1 --repeats 2 --warmup 1\n" in text

    # the worst error covers classifier probabilities, not only labels
    worst = max(
        r["prediction"][k]["max_abs_err"]
        for r in rows
        for k in ("predict", "predict_proba")
        if k in r["prediction"]
    )
    assert any("predict_proba" in r["prediction"] for r in rows)
    assert re.search(r"error across all pipelines: max abs (\S+)\.\n", text)[1] == f"{worst:.1e}"


def _scorecard_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("ood_scorecard", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "ood_scorecard", module)  # dataclasses look it up
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("argv", "shown"),
    [
        ([], ""),
        (["--output", "docs/scorecard.md"], " --output docs/scorecard.md"),
        (["--output", str(ROOT / "docs" / "scorecard.md")], " --output docs/scorecard.md"),
        (["--pool", "3", "--batch", "64", "--json", "{tmp}/out.json"], " --pool 3 --batch 64"),
        (["--output", "{tmp}/card.md", "--json", "{tmp}/out.json"], ""),
    ],
)
def test_regeneration_command_shows_benchmark_options_only(
    argv: list[str], shown: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    scorecard = _scorecard_module(monkeypatch)
    args = scorecard._parser().parse_args([a.format(tmp=tmp_path) for a in argv])
    assert scorecard.command(args) == "uv run python benchmarks/ood_scorecard.py" + shown
