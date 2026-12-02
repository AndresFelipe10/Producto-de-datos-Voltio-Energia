import importlib
import json

import pandas as pd

from flows.common.paths import (
    BRONZE_METADATA_NAME,
    BRONZE_QUALITY_NAME,
    RAW,
    RAW_INFORME_PLANTAS_MENSUAL,
)

ing = importlib.import_module("flows.00_ingestion")


def test_quality_report_counts_nulls():
    df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
    rep = ing.quality_report(df)
    assert rep["n_rows"] == 3 and rep["n_cols"] == 2
    assert rep["nulls"] == {"a": 1, "b": 1}
    assert round(rep["null_pct"]["a"], 1) == 33.3


def test_read_excel_source_strips_headers_and_discards_empty_sheets():
    df, discarded = ing.read_excel_source(
        RAW_INFORME_PLANTAS_MENSUAL, sheet_name="Sheet1", header_row=1
    )
    assert len(df) == 11
    assert all(col == col.strip() for col in df.columns)
    assert set(discarded) == {"Sheet2", "Sheet3"}


def test_run_ingests_all_7_sources_with_sha256(tmp_path):
    out = tmp_path / "bronze"
    meta = ing.run(raw_dir=RAW, out_dir=out)

    assert meta["n_sources"] == 7
    assert (out / BRONZE_METADATA_NAME).exists()
    assert (out / BRONZE_QUALITY_NAME).exists()

    expected_rows = {
        "informe_inversores": 86,
        "inventario_inversores": 141,
        "informe_plantas_mensual": 11,
        "alarmas_fallas": 5,
        "hotel_villa_del_mar": 31,
        "cr_siena_p1": 30,
        "cr_siena_p2": 31,
    }
    for key, n_rows in expected_rows.items():
        info = meta["tables"][key]
        assert info["rows"] == n_rows
        assert (out / info["bronze_file"]).exists()
        assert len(info["sha256_raw"]) == 64
        assert len(info["sha256_bronze"]) == 64

    qual = json.loads((out / BRONZE_QUALITY_NAME).read_text(encoding="utf-8"))
    assert qual["n_tables"] == 7
