"""The ``skiln`` CLI: ``check``, ``export``, ``verify`` (incl. ``--runner``), ``inspect``."""

from __future__ import annotations

import json
import pickle
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR

import skiln
from skiln.cli import main

RNG = np.random.default_rng(5)
N = 80
PDF = pd.DataFrame({"a": RNG.normal(size=N), "b": RNG.normal(size=N)})
Y = PDF["a"] - 2 * PDF["b"]
FORBIDDEN = {
    "sklearn", "polars", "pandas", "pyarrow", "onnx", "spox", "xgboost", "lightgbm", "skrub",
    "scipy", "treelite",
}  # fmt: skip


class Doubler(BaseEstimator, TransformerMixin):
    """Raw pandas code: split-auto keeps it in Python."""

    def fit(self, X: Any, y: Any = None) -> Doubler:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: Any) -> Any:
        return X * 2.0


def city_features(d: Any) -> Any:
    return d.select(
        code=pl.col("city").str.strip_chars().str.slice(0, 3),
        n=pl.col("city").str.len_chars().fill_null(-1),
    )


def _write(tmp: Path, name: str, obj: Any) -> Path:
    path = tmp / name
    if name.endswith(".joblib"):
        joblib.dump(obj, path)
    else:
        path.write_bytes(pickle.dumps(obj))
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("cli")
    ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge())]).fit(PDF, Y)
    split = Pipeline([("d", Doubler()), ("sc", StandardScaler()), ("m", Ridge())]).fit(PDF, Y)
    cities = pl.DataFrame({"city": RNG.choice(["  syd ", "melb", None, "", "per th"], N)})
    boundary = Pipeline(
        [
            ("f", FunctionTransformer(city_features)),
            ("ct", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), ["code"])],
                                     remainder="passthrough")),
            ("m", HistGradientBoostingClassifier(max_iter=5)),
        ]
    ).fit(cities, RNG.integers(0, 2, N))  # fmt: skip
    PDF.to_parquet(tmp / "sample.parquet")
    PDF.to_csv(tmp / "sample.csv", index=False)
    cities.write_parquet(tmp / "cities.parquet")
    np.save(tmp / "sample.npy", PDF.to_numpy())
    np.savez(tmp / "sample.npz", X=PDF.to_numpy())
    (tmp / "sample.txt").write_text("nope")
    out = {
        "ridge": _write(tmp, "ridge.pkl", ridge),
        "ridge_joblib": _write(tmp, "ridge.joblib", ridge),
        "ridge_np": _write(tmp, "ridge_np.pkl", Ridge().fit(PDF.to_numpy(), Y)),
        "svr": _write(tmp, "svr.pkl", SVR().fit(PDF, Y)),
        "split": _write(tmp, "split.pkl", split),
        "boundary": _write(tmp, "boundary.pkl", boundary),
        "sample_pkl": _write(tmp, "sample.pkl", PDF),
    }
    out |= {p.stem + p.suffix.replace(".", "_"): p for p in tmp.glob("sample.*")}
    out["cities"] = tmp / "cities.parquet"
    out["tmp"] = tmp
    for name, model, sample, extra in [
        ("strict_bundle", "ridge", "sample_parquet", []),
        ("split_bundle", "split", "sample_parquet", ["--target", "split-auto"]),
        ("boundary_bundle", "boundary", "cities",
         ["--target", "onnx-boundary", "--frame", "polars"]),
    ]:  # fmt: skip
        bundle = tmp / name
        assert main(["export", str(out[model]), "--sample", str(out[sample]), "-o", str(bundle), *extra]) == 0  # fmt: skip  # noqa: E501
        out[name] = bundle
    return out


def _json(capsys: pytest.CaptureFixture[str]) -> Any:
    return json.loads(capsys.readouterr().out)


# ============================================================================ check / export


@pytest.mark.parametrize(
    ("model", "sample"),
    [
        ("ridge", "sample_parquet"),
        ("ridge_joblib", "sample_csv"),
        ("ridge", "sample_pkl"),
        ("ridge_np", "sample_npy"),
        ("ridge_np", "sample_npz"),
    ],
)
def test_check_reads_every_model_and_sample_format(
    files: dict[str, Path], model: str, sample: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", str(files[model]), "--sample", str(files[sample]), "--json"]) == 0
    report = _json(capsys)
    assert report["ok"] and report["target"] == "onnx-strict" and report["errors"] == 0


def test_check_exit_codes_and_text(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", str(files["ridge"]), "--sample", str(files["sample_parquet"])]) == 0
    assert "OK (0 errors" in capsys.readouterr().out
    assert main(["check", str(files["svr"]), "--sample", str(files["sample_parquet"])]) == 1
    assert "SKL001" in capsys.readouterr().out
    rc = main(["check", str(files["split"]), "--sample", str(files["sample_parquet"]),
               "--target", "split-auto", "--json"])  # fmt: skip
    report = _json(capsys)
    assert rc == 0 and report["details"]["split"]["cut"] == 1
    assert main(["check", "missing.pkl", "--sample", str(files["sample_parquet"])]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert main(["check", str(files["ridge"]), "--sample", str(files["sample_txt"])]) == 2
    assert "unsupported sample format '.txt'" in capsys.readouterr().err
    assert main(["check", str(files["sample_txt"]), "--sample", str(files["sample_csv"])]) == 2
    assert "unsupported model format" in capsys.readouterr().err


def test_export_writes_a_bundle_or_reports_why_not(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = files["tmp"] / "exported"
    rc = main(["export", str(files["ridge"]), "--sample", str(files["sample_parquet"]),
               "-o", str(out), "--verify", "sample", "--json"])  # fmt: skip
    payload = _json(capsys)
    assert rc == 0 and payload["ok"] and payload["parity"]["mode"] == "sample"
    assert sorted(p.name for p in out.iterdir()) == [
        "manifest.json", "model.onnx", "parity_report.json",
    ]  # fmt: skip
    rc = main(["export", str(files["svr"]), "--sample", str(files["sample_parquet"]),
               "-o", str(files["tmp"] / "nope")])  # fmt: skip
    assert rc == 1 and "SKL001" in capsys.readouterr().err
    assert not (files["tmp"] / "nope").exists()


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def test_json_output_is_strict_with_non_finite_numbers(capsys: pytest.CaptureFixture[str]) -> None:
    import argparse

    from skiln.cli import _emit
    from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, PortabilityReport, Severity

    diag = Diagnostic(
        DiagnosticCode.PARITY_FAILURE,
        Severity.ERROR,
        "outputs differ",
        counterexample={"row": {"x": float("nan"), "y": np.float64("-inf")}, "err": np.inf},
    )
    report = PortabilityReport("onnx-strict", (diag,), details={"scores": [1.5, float("inf")]})
    data = report.to_dict()
    json.dumps(data, allow_nan=False)  # already strict JSON data
    assert data["diagnostics"][0]["counterexample"] == {
        "row": {"x": "nan", "y": "-inf"}, "err": "inf",
    }  # fmt: skip
    assert data["details"] == {"scores": [1.5, "inf"]}
    _emit(argparse.Namespace(json=True), {"report": data, "raw": float("nan")}, "")
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert payload["raw"] == "nan" and payload["report"]["details"]["scores"][1] == "inf"


def _garbage(tmp: Path, name: str) -> Path:
    path = tmp / name
    path.write_bytes(b"\x80\x04not a real file\x00\xff" * 3)
    return path


@pytest.mark.parametrize("name", ["bad.pkl", "bad.joblib"])
def test_corrupt_model_files_are_bad_input_not_tracebacks(
    files: dict[str, Path], tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _garbage(tmp_path, name)
    assert main(["check", str(model), "--sample", str(files["sample_parquet"])]) == 2
    assert "cannot read model file" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["bad.parquet", "bad.npy", "bad.npz", "bad.pkl"])
def test_corrupt_sample_files_are_bad_input_not_tracebacks(
    files: dict[str, Path], tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _garbage(tmp_path, name)
    assert main(["check", str(files["ridge"]), "--sample", str(sample)]) == 2
    assert "cannot read sample file" in capsys.readouterr().err
    two = tmp_path / "two.npz"
    np.savez(two, a=np.zeros(2), b=np.ones(2))
    assert main(["check", str(files["ridge"]), "--sample", str(two)]) == 2
    assert "exactly one array, found ['a', 'b']" in capsys.readouterr().err


# ============================================================================ inspect


def test_inspect_summarises_boundary_and_split_bundles(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["inspect", str(files["boundary_bundle"])]) == 0
    text = capsys.readouterr().out
    assert "target:     onnx-boundary" in text and "boundary:   2 step(s)" in text
    assert "city -> strip_chars -> slice" in text and "parity:     passed" in text
    assert main(["inspect", str(files["split_bundle"])]) == 0
    text = capsys.readouterr().out
    assert "split:      cut 1: 1 Python step(s)" in text and "python: d (Doubler)" in text
    assert main(["inspect", str(files["split_bundle"]), "--json"]) == 0
    summary = _json(capsys)
    assert summary["split"]["scorecard"]["steps_onnx"] == 2
    assert summary["onnx"]["nodes"] == summary["manifest"]["metadata"]["onnx_nodes"]
    assert summary["parity"]["passed"] and summary["integrity"]["ok"]


def test_inspect_json_reports_a_corrupt_bundle_as_json(
    files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = tmp_path / "t"
    bundle.mkdir()
    for f in files["strict_bundle"].iterdir():
        (bundle / f.name).write_bytes(f.read_bytes())
    (bundle / "model.onnx").write_bytes(b"tampered")
    assert main(["inspect", str(bundle), "--json"]) == 1
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert payload["ok"] is False and "does not match manifest" in payload["error"]
    assert out.err == ""
    assert main(["inspect", str(bundle)]) == 1
    assert "does not match manifest" in capsys.readouterr().err


# ============================================================================ verify

RUNNER = '''#!{python}
"""A minimal external runner: onnxruntime + the boundary spec, no skiln model code."""
import argparse, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from skiln.runtime.boundary import Boundary

p = argparse.ArgumentParser()
for a in ("--bundle", "--input", "--output"):
    p.add_argument(a, required=True)
args = p.parse_args()
bundle = Path(args.bundle)
manifest = json.loads((bundle / "manifest.json").read_text())
data = np.load(args.input)
feeds = {{}}
for i, col in enumerate(manifest["input_schema"]["columns"]):
    arr = data[f"c{{i}}"]
    feeds[col["name"]] = arr.astype(object) if col["dtype"] == "string" else arr
if (bundle / "boundary.json").exists():
    feeds |= Boundary.from_json((bundle / "boundary.json").read_text()).run(feeds)
session = ort.InferenceSession(str(bundle / "model.onnx"), providers=["CPUExecutionProvider"])
if manifest["input_schema"]["kind"] == "ndarray":
    feeds = {{session.get_inputs()[0].name: np.stack(list(feeds.values()), axis=1)}}
names = [o.name for o in session.get_outputs()]
outputs = dict(zip(names, session.run(names, feeds)))
outputs = {{k: (v.astype(str) if v.dtype == object else v + {offset}) for k, v in outputs.items()}}
np.savez(args.output, **outputs)
'''


def _runner(tmp: Path, name: str, offset: float = 0.0) -> Path:
    path = tmp / name
    path.write_text(RUNNER.format(python=sys.executable, offset=offset))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_verify_bundle_integrity_onnx_and_session(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["verify", str(files["strict_bundle"]), "--json"]) == 0
    payload = _json(capsys)
    assert [c["name"] for c in payload["checks"]] == ["integrity", "onnx_checker", "onnxruntime"]
    assert payload["ok"]


def test_verify_detects_tampering(files: dict[str, Path], tmp_path: Path) -> None:
    bundle = tmp_path / "t"
    bundle.mkdir()
    for f in files["strict_bundle"].iterdir():
        (bundle / f.name).write_bytes(f.read_bytes())
    (bundle / "model.onnx").write_bytes(b"tampered")
    assert main(["verify", str(bundle)]) == 1


@pytest.mark.parametrize(
    ("bundle", "model", "sample", "extra"),
    [
        ("strict_bundle", "ridge", "sample_parquet", []),
        ("split_bundle", "split", "sample_parquet", []),
        ("boundary_bundle", "boundary", "cities", ["--frame", "polars"]),
    ],
)
def test_verify_live_parity_and_external_runner(
    files: dict[str, Path],
    bundle: str,
    model: str,
    sample: str,
    extra: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _runner(files["tmp"], f"runner_{bundle}")
    args = ["verify", str(files[bundle]), "--model", str(files[model]),
            "--sample", str(files[sample]), "--runner", str(runner), "--json", *extra]  # fmt: skip
    rc = main(args)
    payload = _json(capsys)
    assert rc == 0, payload
    checks = {c["name"]: c for c in payload["checks"]}
    assert checks["live_parity"]["ok"] and checks["runner_parity"]["ok"]
    assert "match skiln.load" in checks["runner_parity"]["detail"]


def test_verify_fails_when_the_runner_disagrees_or_crashes(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    bad = _runner(files["tmp"], "runner_bad", offset=0.5)
    args = ["verify", str(files["strict_bundle"]), "--sample", str(files["sample_parquet"]),
            "--runner", str(bad)]  # fmt: skip
    assert main(args) == 1
    assert "FAIL runner_parity: prediction" in capsys.readouterr().out
    crash = files["tmp"] / "runner_crash"
    crash.write_text(f"#!{sys.executable}\nimport sys\nsys.exit('runner exploded')\n")
    crash.chmod(crash.stat().st_mode | stat.S_IXUSR)
    args[-1] = str(crash)
    assert main(args) == 1
    assert "runner exited 1: runner exploded" in capsys.readouterr().out
    assert main(["verify", str(files["strict_bundle"]), "--runner", str(bad)]) == 2


@pytest.mark.parametrize(
    "body",
    [
        "Path(args.output).write_bytes(b'not an npz')",
        "np.savez(args.output, prediction=np.array([{'a': 1}] * 3, dtype=object))",
    ],
)
def test_verify_fails_cleanly_on_an_unreadable_runner_output(
    files: dict[str, Path], tmp_path: Path, body: str, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = tmp_path / "runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import argparse\nfrom pathlib import Path\nimport numpy as np\n"
        "p = argparse.ArgumentParser()\n"
        "for a in ('--bundle', '--input', '--output'):\n    p.add_argument(a)\n"
        f"args = p.parse_args()\n{body}\n"
    )
    runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
    args = ["verify", str(files["strict_bundle"]), "--sample", str(files["sample_parquet"]),
            "--runner", str(runner), "--json"]  # fmt: skip
    assert main(args) == 1
    checks = {c["name"]: c for c in _json(capsys)["checks"]}
    assert not checks["runner_parity"]["ok"]
    assert "cannot read the runner's output.npz" in checks["runner_parity"]["detail"]


# ============================================================================ isolation


def _imports_after(argv: list[str]) -> tuple[int, list[str]]:
    code = textwrap.dedent(
        f"""
        import contextlib, io, sys
        from skiln.cli import main
        with contextlib.redirect_stdout(io.StringIO()):
            rc = main({argv!r})
        banned = {FORBIDDEN!r}
        print(rc, sorted({{m.split(".")[0] for m in sys.modules}} & banned))
        """
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    ).stdout.split(maxsplit=1)
    return int(out[0]), eval(out[1])


def test_inspect_and_verify_do_not_import_the_compiler_stack(files: dict[str, Path]) -> None:
    for bundle in ("strict_bundle", "boundary_bundle"):
        assert _imports_after(["inspect", str(files[bundle])]) == (0, [])
        rc, imported = _imports_after(["verify", str(files[bundle])])
        assert rc == 0 and imported == ["onnx"]  # only the ONNX checker


def test_console_script_entry_point() -> None:
    exe = Path(sys.executable).parent / "skiln"
    result = subprocess.run([str(exe), "--help"], capture_output=True, text=True, check=True)
    for command in ("check", "export", "verify", "inspect"):
        assert command in result.stdout
    version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=True)
    assert version.stdout.strip() == f"skiln {skiln.__version__}"
