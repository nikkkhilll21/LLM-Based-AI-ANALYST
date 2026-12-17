"""The Online Retail II load must match the published dataset minus the sheet overlap."""
import json

import duckdb
import pytest

from aianalyst.data import load_online_retail as lor


@pytest.fixture(scope="module")
def con():
    if not lor.DB.exists():
        pytest.skip("retail DB missing: run `python -m aianalyst.data.load_online_retail` first")
    c = duckdb.connect(str(lor.DB), read_only=True)
    yield c
    c.close()


def test_manifest_matches_source():
    m = json.loads((lor.OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert m["zip_sha256"] == "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
    assert m["sheet_overlap_rows_removed"] == 22523
    assert m["rows"] == 1067371 - 22523


def test_no_invoice_in_both_sheets(con):
    n = con.execute("""SELECT count(*) FROM (SELECT invoice FROM transactions
                       GROUP BY 1 HAVING count(DISTINCT source_sheet) > 1)""").fetchone()[0]
    assert n == 0


def test_messy_data_kept(con):
    """Real-world issues stay in: they are what the systems must handle."""
    r = con.execute("""SELECT sum((invoice LIKE 'C%')::INT), sum((customer_id IS NULL)::INT),
                              sum((stock_code = 'POST')::INT), max(invoice_date)
                       FROM transactions""").fetchone()
    assert r[0] > 15000 and r[1] > 200000 and r[2] > 1000
    assert str(r[3]).startswith("2011-12-09")
