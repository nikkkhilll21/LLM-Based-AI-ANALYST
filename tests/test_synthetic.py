"""Checks that every planted effect (E1-E8) is present in the generated data.

If one of these fails, the ground truth for that trap is not trustworthy.
"""
import os

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from aianalyst.data.generate_synthetic import Config, generate


@pytest.fixture(scope="module")
def data():
    # SYNTH_SEED lets a seed sweep check that effects are robust, not luck of seed 42.
    tables, manifest = generate(Config(seed=int(os.environ.get("SYNTH_SEED", 42))))
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    con.execute("""
        CREATE VIEW order_rev AS
        SELECT o.order_id, CAST(o.order_date AS DATE) AS order_date, o.region, o.channel, o.store_id,
               o.customer_id, any_value(p.category) AS category,
               sum(l.quantity * l.unit_price) AS revenue
        FROM orders o
        JOIN order_lines l USING (order_id)
        JOIN products p USING (product_id)
        WHERE o.status = 'completed'
        GROUP BY ALL
    """)
    return con, manifest


def q(con, sql) -> pd.DataFrame:
    return con.execute(sql).df()


def monthly(con, where="TRUE") -> pd.Series:
    df = q(con, f"""
        SELECT strftime(order_date, '%Y-%m') AS ym, sum(revenue) AS rev
        FROM order_rev WHERE {where} GROUP BY 1 ORDER BY 1""")
    return df.set_index("ym")["rev"]


def test_single_category_per_order(data):
    con, _ = data
    n = q(con, """SELECT count(*) AS n FROM (
        SELECT order_id FROM order_lines JOIN products USING (product_id)
        GROUP BY order_id HAVING count(DISTINCT category) > 1)""")["n"][0]
    assert n == 0


def test_status_rates(data):
    con, _ = data
    share = q(con, "SELECT avg((status = 'cancelled')::INT) AS c, avg((status = 'returned')::INT) AS r FROM orders")
    assert 0.02 < share["c"][0] < 0.04
    assert 0.01 < share["r"][0] < 0.03


def test_e1_march_dip_and_december_peak(data):
    con, _ = data
    m = monthly(con)
    for y in ("2024", "2025"):
        assert m[f"{y}-03"] / m[f"{y}-02"] < 0.92, f"no March dip in {y}"
        assert m[m.index.str.startswith(y)].idxmax() == f"{y}-12"


def test_e2_south_promo_is_real(data):
    con, _ = data
    r = q(con, """
        SELECT region,
               sum(revenue) FILTER (WHERE order_date BETWEEN '2025-06-01' AND '2025-06-30')
             / sum(revenue) FILTER (WHERE order_date BETWEEN '2024-06-01' AND '2024-06-30') AS yoy
        FROM order_rev GROUP BY region""").set_index("region")["yoy"]
    assert r["South"] - r.drop("South").mean() > 0.15


def test_e3_simpsons_paradox(data):
    con, _ = data
    overall = q(con, "SELECT channel, avg(revenue) AS aov FROM order_rev GROUP BY channel").set_index("channel")["aov"]
    assert overall["store"] > overall["online"], "store should look better overall"
    by_cat = q(con, """
        SELECT category, channel, avg(revenue) AS aov FROM order_rev GROUP BY ALL""").pivot(
        index="category", columns="channel", values="aov")
    assert (by_cat["online"] > by_cat["store"]).all(), f"online should win in every category:\n{by_cat}"


def test_e4_outlet_drop_is_noise(data):
    con, manifest = data
    e4 = manifest["effects"]["E4"]
    assert e4["orders_target_month"] < 30
    assert -0.45 <= e4["pct_change"] <= -0.25
    counts = q(con, """
        SELECT strftime(CAST(order_date AS DATE), '%Y-%m') AS ym, count(*) AS n
        FROM orders WHERE store_id = 'S-N2' GROUP BY 1""")["n"].to_numpy()
    # Index of dispersion: constant-rate Poisson counts should not be over-dispersed.
    disp = ((counts - counts.mean()) ** 2).sum() / counts.mean()
    p = stats.chi2.sf(disp, len(counts) - 1)
    assert p > 0.01


def test_e5_single_order_drives_october(data):
    con, manifest = data
    e5 = manifest["effects"]["E5"]
    m_all = monthly(con, "region = 'East'")
    m_wo = monthly(con, f"region = 'East' AND order_id <> '{e5['order_id']}'")
    assert e5["order_value"] / m_all["2025-09"] == pytest.approx(0.25, abs=0.01)
    growth_all = m_all["2025-10"] / m_all["2025-09"] - 1
    growth_wo = m_wo["2025-10"] / m_wo["2025-09"] - 1
    assert growth_all - growth_wo > 0.20


def test_e6_missing_window(data):
    con, _ = data
    n = q(con, """SELECT region, count(*) AS n FROM orders
                  WHERE CAST(order_date AS DATE) BETWEEN '2025-08-11' AND '2025-08-19'
                  GROUP BY region""").set_index("region")["n"]
    assert "West" not in n.index
    assert (n > 0).all() and len(n) == 3


def test_e7_reps_do_not_differ(data):
    con, _ = data
    df = q(con, """
        SELECT o.sales_rep_id AS rep, strftime(r.order_date, '%Y-%m') AS ym, sum(r.revenue) AS rev
        FROM order_rev r JOIN orders o USING (order_id) GROUP BY ALL""")
    groups = [g["rev"].to_numpy() for _, g in df.groupby("rep")]
    assert len(groups) == 12
    assert stats.kruskal(*groups).pvalue > 0.05


def test_e8_fragrance_decline_is_real(data):
    con, _ = data
    r = q(con, """
        SELECT category,
               count(*) FILTER (WHERE order_date BETWEEN '2025-10-01' AND '2025-12-31')
             / count(*) FILTER (WHERE order_date BETWEEN '2024-10-01' AND '2024-12-31') AS yoy
        FROM order_rev GROUP BY category""").set_index("category")["yoy"]
    assert r.drop("Home Fragrance").mean() - r["Home Fragrance"] > 0.10


def test_reproducible():
    a, _ = generate(Config(seed=7))
    b, _ = generate(Config(seed=7))
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])
