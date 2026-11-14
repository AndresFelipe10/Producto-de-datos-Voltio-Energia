import importlib

import pandas as pd

de = importlib.import_module("flows.01_data_engineering")
agg = importlib.import_module("flows.03_aggregation")
ing = importlib.import_module("flows.00_ingestion")


def test_outlier_mask_iqr():
    mask = agg.outlier_mask_iqr(pd.Series([10.0, 11.0, 12.0, 10.5, 11.5, 250.0]))
    assert mask.tolist() == [False, False, False, False, False, True]


def test_run_writes_gold_tables(tmp_path):
    raw = ing.read_source(None)
    silver = de.build_silver(raw)
    silver_dir = tmp_path / "silver"
    silver_dir.mkdir()
    silver.to_parquet(silver_dir / "voltio_silver.parquet", index=False)

    gold_dir = agg.run(in_dir=silver_dir, out_dir=tmp_path / "gold")
    assert (gold_dir / "performance_by_plant.parquet").exists()
    assert (gold_dir / "anomaly_by_alarm_severity.parquet").exists()
    assert (gold_dir / "chi2_alarm_anomaly.json").exists()
