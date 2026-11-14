import importlib

import pandas as pd

ing = importlib.import_module("flows.00_ingestion")


def test_quality_report_counts_nulls():
    df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
    rep = ing.quality_report(df)
    assert rep["n_rows"] == 3 and rep["n_cols"] == 2
    assert rep["nulls"] == {"a": 1, "b": 1}
    assert round(rep["null_pct"]["a"], 1) == 33.3


def test_run_writes_bronze_and_metadata(tmp_path):
    out = tmp_path / "bronze"
    meta = ing.run(source=None, out_dir=out)
    assert (out / "fusionsolar_inverters.csv").exists()
    assert (out / "_ingestion_metadata.json").exists()
    assert (out / "_quality_report.json").exists()
    assert meta["rows"] > 0
    assert len(meta["sha256_bronze"]) == 64
