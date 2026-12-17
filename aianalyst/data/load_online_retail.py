"""Load UCI Online Retail II into DuckDB, unchanged.

Source: Chen, D. (2019) Online Retail II. UCI Machine Learning Repository. CC BY 4.0.
https://archive.ics.uci.edu/dataset/502/online+retail+ii

The data is loaded AS IS: cancellations, negative quantities, missing customer IDs,
non-product stock codes and duplicate lines are all kept. Handling them is part of
what the systems under test must get right; business rules live in the semantic layer.

One exception: the two Excel sheets overlap on 1-9 December 2010 with identical rows.
That is a packaging artefact of the download, not business data, so the second sheet's
copy is removed after checking the rows really are identical.

    python -m aianalyst.data.load_online_retail
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "online_retail_ii"
XLSX = RAW_DIR / "online_retail_II.xlsx"
ZIP = RAW_DIR / "online_retail_ii.zip"
OUT_DIR = ROOT / "data" / "online_retail"
DB = OUT_DIR / "retail.duckdb"
SOURCE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

COLUMNS = {
    "Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
    "Customer ID": "customer_id", "Country": "country",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _drop_sheet_overlap(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows of `second` that duplicate the period already covered by `first`."""
    cut_start, cut_end = second["invoice_date"].min(), first["invoice_date"].max()
    if cut_start > cut_end:
        return second, 0
    a = first[first["invoice_date"] >= cut_start]
    b = second[second["invoice_date"] <= cut_end]
    cols = list(COLUMNS.values())
    key = lambda d: d[cols].astype(str).sort_values(cols).reset_index(drop=True)  # noqa: E731
    if len(a) != len(b) or not key(a).equals(key(b)):
        raise ValueError("sheets overlap but the overlapping rows differ; refusing to drop them")
    return second[second["invoice_date"] > cut_end], len(b)


def load() -> tuple[pd.DataFrame, int]:
    sheets = pd.read_excel(XLSX, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    parts = []
    for name, df in sheets.items():
        if set(df.columns) != set(COLUMNS):
            raise ValueError(f"sheet {name!r} has unexpected columns {list(df.columns)}")
        parts.append(df.rename(columns=COLUMNS).assign(source_sheet=name))
    parts.sort(key=lambda d: d["invoice_date"].min())
    parts[1], n_overlap = _drop_sheet_overlap(parts[0], parts[1])
    df = pd.concat(parts, ignore_index=True)
    # Customer IDs are read as floats (13085.0) because of blanks; store as text, NULL when missing.
    df["customer_id"] = df["customer_id"].map(lambda v: None if pd.isna(v) else str(int(v)))
    df["description"] = df["description"].astype("string")
    return df[list(COLUMNS.values()) + ["source_sheet"]], n_overlap


def main() -> None:
    df, n_overlap = load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DB.unlink(missing_ok=True)
    con = duckdb.connect(str(DB))
    con.register("tmp_df", df)
    con.execute("CREATE TABLE transactions AS SELECT * FROM tmp_df")
    con.unregister("tmp_df")
    stats = con.execute("""
        SELECT count(*) AS rows, min(invoice_date) AS first_ts, max(invoice_date) AS last_ts
        FROM transactions""").df().iloc[0]
    con.close()

    manifest = {
        "source": "UCI Machine Learning Repository, dataset 502 (Online Retail II)",
        "citation": "Chen, D. (2019) Online Retail II [Dataset]. UCI Machine Learning Repository.",
        "licence": "CC BY 4.0",
        "url": SOURCE_URL,
        "zip_sha256": _sha256(ZIP),
        "xlsx_sha256": _sha256(XLSX),
        "rows": int(stats["rows"]),
        "rows_per_sheet": df["source_sheet"].value_counts().to_dict(),
        "first_timestamp": str(stats["first_ts"]),
        "last_timestamp": str(stats["last_ts"]),
        "loaded_as_is": True,
        "sheet_overlap_rows_removed": n_overlap,
        "sheet_overlap_note": "Both sheets contain 1-9 Dec 2010; identical rows from the second sheet removed.",
        "known_issues_kept": [
            "cancellation invoices (prefix C) with negative quantities",
            "missing customer_id on about 23% of rows",
            "non-product stock codes (POST, DOT, M, D, BANK CHARGES, AMAZONFEE, ...)",
            "bad-debt adjustment invoices (prefix A)",
            "zero or negative prices",
            "exact duplicate lines within a sheet",
            "December 2011 ends on the 9th (partial month)",
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
