"""Cross-check exported raw scores and both directions of .px exchange."""

import json
import os
from pathlib import Path
import subprocess

import pytest

import pixie


@pytest.mark.skipif(not hasattr(pixie, "DecisionForest"), reason="core pin predates DecisionForest")
def test_exported_forests(tmp_path):
    np = pytest.importorskip("numpy")
    root = Path(__file__).parent / "forest_fixtures"
    manifest = json.loads((root / "manifest.json").read_text())
    cli = os.environ.get("PIXIE_CLI")
    for case in manifest["cases"]:
        source = case["framework"]
        path = root / case["model"]
        x = np.asarray(case["rows"], dtype=np.float64)
        raw = np.asarray(case["raw"])
        original = pixie.DecisionForest.load(path, source=source, fuse_weights=False)
        scores = original.predict(x)
        np.testing.assert_allclose(scores.reshape(raw.shape), raw,
                                   atol=case["atol"], rtol=0, err_msg=str(path))
        parts = original.predict_per_tree(x)
        # Exercise direct batch reads in the model's precision, including a
        # one-row tail. The float64 path above also checks input conversion.
        np.save(tmp_path / "x.npy", x.astype(original.precision, copy=False))
        for layout in ("logical", "throughput", "balanced"):
            archive = tmp_path / "model.px"
            original.save(archive, format=layout)
            reloaded = pixie.DecisionForest.load(archive, optimization="throughput")
            np.testing.assert_array_equal(reloaded.predict(x), scores)
            np.testing.assert_array_equal(reloaded.predict_per_tree(x), parts)
            if not cli:
                continue
            for opts, expected in (([], scores.reshape(raw.shape)),
                                   (["--per-tree"], parts)):
                subprocess.run([
                    cli, "decision-forest", "predict", "--model", archive,
                    "--input-format", "npy", "--input", tmp_path / "x.npy",
                    "--output-format", "npy", "--output", tmp_path / "y.npy",
                    "--batch-size", "4", *opts,
                ], check=True)
                np.testing.assert_array_equal(np.load(tmp_path / "y.npy"), expected)
            subprocess.run([
                cli, "decision-forest", "convert", "--model", path, "--source", source,
                "--output", tmp_path / "cli.px", "--archive", layout,
                "--no-fuse-weights",
            ], check=True)
            other = pixie.DecisionForest.load(tmp_path / "cli.px")
            np.testing.assert_array_equal(other.predict_per_tree(x), parts)
            np.testing.assert_array_equal(other.predict(x), scores)
        if cli and original.precision == "float32":
            matrix = tmp_path / "x.npy"
            matrix.write_bytes(matrix.read_bytes()[:-1])
            result = subprocess.run([
                cli, "decision-forest", "predict", "--model", archive,
                "--input-format", "npy", "--input", matrix, "--batch-size", "4",
            ], capture_output=True, text=True)
            assert result.returncode == 3
            assert f"row {len(x)}: truncated npy data" in result.stderr
