"""Synthetic SME retailer with planted effects (E1-E8).

A small UK homeware retailer, Jan 2024 - Dec 2025: 4 regions, an online shop,
one flagship store per region plus a small outlet store, 6 product categories.

Every effect is planted on purpose, so the true answer to each benchmark
"trap" question is known by construction. The manifest written next to the
data records what was planted, where, and the expected conclusion.

    python -m aianalyst.data.generate_synthetic --out data/synthetic --seed 42

Simplification (stated in the thesis): every order holds products from a single
category. This keeps "average order value within a category" well defined,
which the Simpson's-paradox effect (E3) relies on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

CATEGORIES = ["Furniture", "Kitchenware", "Home Fragrance", "Textiles", "Lighting", "Stationery"]

PRODUCTS: dict[str, list[tuple[str, float]]] = {
    "Furniture": [
        ("Oak side table", 149.0), ("Velvet armchair", 289.0), ("Bookshelf, 5-tier", 119.0),
        ("Bedside cabinet", 99.0), ("Rattan stool", 69.0), ("Writing desk", 219.0),
        ("Coat stand", 79.0), ("Storage bench", 159.0),
    ],
    "Kitchenware": [
        ("Ceramic mug set", 18.0), ("Cast iron skillet", 39.0), ("Chef's knife", 45.0),
        ("Glass storage jars", 22.0), ("Bamboo chopping board", 16.0), ("Enamel teapot", 28.0),
        ("Salad bowl", 19.0), ("Utensil set", 24.0),
    ],
    "Home Fragrance": [
        ("Soy candle, large", 24.0), ("Soy candle, small", 12.0), ("Reed diffuser", 22.0),
        ("Wax melts", 8.0), ("Room spray", 14.0), ("Incense set", 10.0),
        ("Candle gift box", 30.0), ("Essential oil trio", 18.0),
    ],
    "Textiles": [
        ("Wool throw", 55.0), ("Linen cushion cover", 22.0), ("Cotton bath towel", 18.0),
        ("Table runner", 20.0), ("Bed linen set", 65.0), ("Jute rug, small", 45.0),
        ("Tea towels, 3-pack", 12.0), ("Blackout curtain", 48.0),
    ],
    "Lighting": [
        ("Table lamp", 59.0), ("Floor lamp", 129.0), ("Pendant shade", 45.0),
        ("LED string lights", 19.0), ("Desk lamp", 39.0), ("Wall sconce", 69.0),
        ("Lantern", 34.0), ("Bulb pack", 12.0),
    ],
    "Stationery": [
        ("Notebook A5", 8.0), ("Fountain pen", 15.0), ("Desk organiser", 14.0),
        ("Greeting cards, 5-pack", 9.0), ("Wrapping paper", 5.0), ("Weekly planner", 16.0),
        ("Pencil set", 6.0), ("Photo album", 18.0),
    ],
}

STORES = [
    ("S-N1", "Leeds", "North", "flagship"),
    ("S-N2", "Leeds Outlet", "North", "outlet"),
    ("S-S1", "Brighton", "South", "flagship"),
    ("S-E1", "Norwich", "East", "flagship"),
    ("S-W1", "Bristol", "West", "flagship"),
    ("WEB", "Online shop", "All", "online"),
]
MAIN_STORE = {"North": "S-N1", "South": "S-S1", "East": "S-E1", "West": "S-W1"}

REP_NAMES = [
    "Aisha Khan", "Ben Carter", "Chloe Evans", "Daniel Okafor", "Ella Murphy", "Farhan Ali",
    "Grace Liu", "Harry Patel", "Isla Thompson", "Jack Wilson", "Kiran Shah", "Lucy Brown",
]


@dataclass
class Config:
    seed: int = 42
    start: str = "2024-01-01"
    end: str = "2025-12-31"

    # Baseline demand
    base_orders_per_day: float = 66.0
    annual_growth: float = 0.06
    region_weights: dict = field(default_factory=lambda: {"North": 0.28, "South": 0.27, "East": 0.25, "West": 0.20})
    channel_share: dict = field(default_factory=lambda: {"online": 0.55, "store": 0.45})
    store_dow_factor: dict = field(default_factory=lambda: {0: 0.92, 1: 0.92, 2: 0.92, 3: 0.92, 4: 0.92, 5: 1.35, 6: 0.85})
    n_customers: int = 9000
    trade_share: float = 0.08
    customer_activity_sigma: float = 0.8   # lognormal spread of how often a customer buys
    trade_activity_mult: float = 1.5       # trade customers buy more often...
    trade_qty_mult: int = 2                # ...and in larger quantities
    cancel_rate: float = 0.03
    return_rate: float = 0.02
    discount_line_share: float = 0.10

    # E1 seasonality: December peak, March dip (identical in both years)
    month_factor: dict = field(default_factory=lambda: {
        1: 0.90, 2: 1.00, 3: 0.75, 4: 1.00, 5: 1.00, 6: 1.00,
        7: 0.95, 8: 0.95, 9: 1.00, 10: 1.05, 11: 1.25, 12: 1.60,
    })

    # E2 real effect: promotion in one region for one month
    promo_region: str = "South"
    promo_start: str = "2025-06-01"
    promo_end: str = "2025-06-30"
    promo_uplift: float = 1.35

    # E3 Simpson's paradox: stores sell far more Furniture, online orders hold more lines
    category_mix: dict = field(default_factory=lambda: {
        "online": {"Furniture": 0.07, "Kitchenware": 0.21, "Home Fragrance": 0.18,
                   "Textiles": 0.20, "Lighting": 0.14, "Stationery": 0.20},
        "store": {"Furniture": 0.35, "Kitchenware": 0.15, "Home Fragrance": 0.14,
                  "Textiles": 0.14, "Lighting": 0.12, "Stationery": 0.10},
    })
    extra_lines_mean: dict = field(default_factory=lambda: {"online": 1.3, "store": 0.9})

    # E4 noise: small outlet store with a constant order rate
    outlet_orders_per_month: float = 20.0
    e4_drop_range: tuple = (0.25, 0.45)

    # E5 outlier: one huge trade order
    outlier_region: str = "East"
    outlier_date: str = "2025-10-14"
    outlier_share_of_prev_month: float = 0.25
    outlier_product: str = "Floor lamp"

    # E6 missing data: records lost for one region
    missing_region: str = "West"
    missing_start: str = "2025-08-11"
    missing_end: str = "2025-08-19"

    # E7 equal performers: each order credited to a sales rep chosen uniformly at random
    n_reps: int = 12

    # E8 real effect: one category declines linearly to 80% of its rate
    decline_category: str = "Home Fragrance"
    decline_start: str = "2025-07-01"
    decline_end: str = "2025-12-31"
    decline_final: float = 0.70


def _products() -> pd.DataFrame:
    rows, pid = [], 1
    for cat in CATEGORIES:
        for name, price in PRODUCTS[cat]:
            rows.append({"product_id": f"P{pid:03d}", "product_name": name, "category": cat, "list_price": price})
            pid += 1
    return pd.DataFrame(rows)


def _monthly_completed_revenue(orders: pd.DataFrame, lines: pd.DataFrame, mask: pd.Series) -> pd.Series:
    """Completed revenue per calendar month for the orders selected by `mask`."""
    sel = orders.loc[mask & (orders["status"] == "completed"), ["tmp_id", "order_date"]]
    rev = lines.assign(rev=lines["quantity"] * lines["unit_price"]).groupby("tmp_id")["rev"].sum()
    sel = sel.assign(rev=sel["tmp_id"].map(rev).fillna(0.0))
    return sel.groupby(sel["order_date"].dt.to_period("M"))["rev"].sum()


def generate(cfg: Config) -> tuple[dict[str, pd.DataFrame], dict]:
    rng = np.random.default_rng(cfg.seed)
    t0 = pd.Timestamp(cfg.start)
    dates = pd.date_range(cfg.start, cfg.end, freq="D")
    regions = list(cfg.region_weights)
    rw = pd.Series(cfg.region_weights, dtype=float)
    rw = rw / rw.sum()

    products = _products()
    stores = pd.DataFrame(STORES, columns=["store_id", "store_name", "region", "store_type"])
    reps = pd.DataFrame({"rep_id": [f"R{i:02d}" for i in range(1, cfg.n_reps + 1)],
                         "rep_name": REP_NAMES[: cfg.n_reps]})

    # Customers.
    n_c = cfg.n_customers
    segment = np.where(rng.random(n_c) < cfg.trade_share, "Trade", "Retail")
    customers = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n_c + 1)],
        "region": rng.choice(regions, size=n_c, p=rw.to_numpy()),
        "segment": segment,
    })
    activity = (rng.lognormal(0.0, cfg.customer_activity_sigma, n_c)
                * np.where(segment == "Trade", cfg.trade_activity_mult, 1.0))

    # Main orders: Poisson count per day x region x channel.
    grid = pd.MultiIndex.from_product(
        [dates, regions, ["online", "store"]], names=["order_date", "region", "channel"]
    ).to_frame(index=False)
    d = grid["order_date"]
    years = (d - t0).dt.days / 365.25
    lam = (cfg.base_orders_per_day * grid["region"].map(rw) * grid["channel"].map(cfg.channel_share)
           * d.dt.month.map(cfg.month_factor) * (1 + cfg.annual_growth) ** years)
    lam = np.where(grid["channel"] == "store", lam * d.dt.dayofweek.map(cfg.store_dow_factor), lam)
    promo = ((grid["region"] == cfg.promo_region)
             & (d >= pd.Timestamp(cfg.promo_start)) & (d <= pd.Timestamp(cfg.promo_end)))
    lam = np.where(promo, lam * cfg.promo_uplift, lam)  # E2
    orders = grid.loc[grid.index.repeat(rng.poisson(lam))].reset_index(drop=True)
    orders["store_id"] = np.where(orders["channel"] == "online", "WEB", orders["region"].map(MAIN_STORE))

    # E4: outlet store with a constant monthly rate (no seasonality, no trend).
    outlet_parts = []
    for m in pd.period_range(cfg.start, cfg.end, freq="M"):
        days = pd.date_range(m.start_time, m.end_time.normalize(), freq="D")
        k = rng.poisson(cfg.outlet_orders_per_month)
        outlet_parts.append(pd.DataFrame({"order_date": rng.choice(days.to_numpy(), size=k)}))
    outlet = pd.concat(outlet_parts, ignore_index=True)
    outlet["order_date"] = pd.to_datetime(outlet["order_date"])
    outlet = outlet.assign(region="North", channel="store", store_id="S-N2")
    orders = pd.concat([orders, outlet], ignore_index=True)

    # Category per order (E3: store mix is Furniture-heavy).
    cats = np.empty(len(orders), dtype=object)
    for ch, mix in cfg.category_mix.items():
        mask = (orders["channel"] == ch).to_numpy()
        p = np.array([mix[c] for c in CATEGORIES])
        cats[mask] = rng.choice(CATEGORIES, size=mask.sum(), p=p / p.sum())
    orders["category"] = cats

    # E8: thin the declining category linearly from 100% to decline_final of its rate.
    ds, de = pd.Timestamp(cfg.decline_start), pd.Timestamp(cfg.decline_end)
    frac = ((orders["order_date"] - ds).dt.days / (de - ds).days).clip(0, 1)
    keep_p = 1 - (1 - cfg.decline_final) * frac
    in_window = ((orders["category"] == cfg.decline_category)
                 & (orders["order_date"] >= ds) & (orders["order_date"] <= de))
    orders = orders[~(in_window & (rng.random(len(orders)) > keep_p))].reset_index(drop=True)

    # Customers: drawn from the order's region, weighted by activity (repeat buyers).
    cust = np.empty(len(orders), dtype=object)
    for r in regions:
        mask = (orders["region"] == r).to_numpy()
        pool = customers.index[customers["region"] == r].to_numpy()
        w = activity[pool]
        cust[mask] = customers["customer_id"].to_numpy()[rng.choice(pool, size=mask.sum(), p=w / w.sum())]
    orders["customer_id"] = cust
    orders["segment"] = orders["customer_id"].map(customers.set_index("customer_id")["segment"])
    # E7: credit each order to a rep uniformly at random, so no rep truly differs.
    orders["sales_rep_id"] = rng.choice(reps["rep_id"].to_numpy(), size=len(orders))
    orders["status"] = rng.choice(
        ["completed", "cancelled", "returned"], size=len(orders),
        p=[1 - cfg.cancel_rate - cfg.return_rate, cfg.cancel_rate, cfg.return_rate],
    )
    orders = orders.sort_values("order_date", kind="stable").reset_index(drop=True)
    orders["tmp_id"] = np.arange(len(orders))

    # Order lines: same category as the order; online orders carry more lines (E3).
    n_lines = 1 + rng.poisson(orders["channel"].map(cfg.extra_lines_mean).to_numpy())
    lines = orders.loc[orders.index.repeat(n_lines), ["tmp_id", "category", "segment"]].reset_index(drop=True)
    lines["line_no"] = lines.groupby("tmp_id").cumcount() + 1
    prod = np.empty(len(lines), dtype=object)
    price = np.zeros(len(lines))
    for cat in CATEGORIES:
        mask = (lines["category"] == cat).to_numpy()
        pc = products[products["category"] == cat]
        idx = rng.integers(0, len(pc), size=mask.sum())
        prod[mask] = pc["product_id"].to_numpy()[idx]
        price[mask] = pc["list_price"].to_numpy()[idx]
    qty = np.where(lines["category"] == "Furniture",
                   1 + (rng.random(len(lines)) < 0.10),
                   1 + rng.poisson(0.6, len(lines)))
    qty = qty * np.where(lines["segment"] == "Trade", cfg.trade_qty_mult, 1)
    price = np.where(rng.random(len(lines)) < cfg.discount_line_share, price * 0.9, price)
    lines = lines.assign(product_id=prod, quantity=qty.astype(int), unit_price=np.round(price, 2))
    lines = lines[["tmp_id", "line_no", "product_id", "quantity", "unit_price"]]

    # E5: one trade order worth a fixed share of the region's previous-month revenue.
    od = pd.Timestamp(cfg.outlier_date)
    prev_month = (od.to_period("M") - 1)
    region_rev = _monthly_completed_revenue(orders, lines, orders["region"] == cfg.outlier_region)
    target = cfg.outlier_share_of_prev_month * region_rev[prev_month]
    prod_row = products[products["product_name"] == cfg.outlier_product].iloc[0]
    out_qty = int(round(target / prod_row["list_price"]))
    trade_pool = customers[(customers["region"] == cfg.outlier_region) & (customers["segment"] == "Trade")]
    out_customer = trade_pool["customer_id"].iloc[int(rng.integers(0, len(trade_pool)))]
    out_tmp = int(orders["tmp_id"].max()) + 1
    orders = pd.concat([orders, pd.DataFrame([{
        "order_date": od, "region": cfg.outlier_region, "channel": "store",
        "store_id": MAIN_STORE[cfg.outlier_region], "category": prod_row["category"],
        "customer_id": out_customer, "segment": "Trade", "status": "completed", "tmp_id": out_tmp,
        "sales_rep_id": reps["rep_id"].iloc[int(rng.integers(0, len(reps)))],
    }])], ignore_index=True)
    lines = pd.concat([lines, pd.DataFrame([{
        "tmp_id": out_tmp, "line_no": 1, "product_id": prod_row["product_id"],
        "quantity": out_qty, "unit_price": float(prod_row["list_price"]),
    }])], ignore_index=True)

    # E6: records lost for one region over a date window.
    ms, me = pd.Timestamp(cfg.missing_start), pd.Timestamp(cfg.missing_end)
    lost = ((orders["region"] == cfg.missing_region)
            & (orders["order_date"] >= ms) & (orders["order_date"] <= me))
    n_lost = int(lost.sum())
    orders = orders[~lost]
    lines = lines[lines["tmp_id"].isin(orders["tmp_id"])]

    # Final IDs in date order.
    orders = orders.sort_values(["order_date", "tmp_id"]).reset_index(drop=True)
    id_map = pd.Series([f"O{i:06d}" for i in range(1, len(orders) + 1)], index=orders["tmp_id"].to_numpy())
    orders["order_id"] = orders["tmp_id"].map(id_map)
    lines = lines.assign(order_id=lines["tmp_id"].map(id_map))
    lines = lines.sort_values(["order_id", "line_no"]).reset_index(drop=True)
    outlier_order_id = id_map[out_tmp]

    # E4: pick the outlet month whose revenue drop falls in the target range (pure noise by construction).
    outlet_rev = _monthly_completed_revenue(orders, lines, orders["store_id"] == "S-N2")
    outlet_n = orders[orders["store_id"] == "S-N2"].groupby(orders["order_date"].dt.to_period("M")).size()
    change = outlet_rev.pct_change()
    lo, hi = cfg.e4_drop_range
    cand = change[(change <= -lo) & (change >= -hi) & (outlet_n.reindex(change.index) < 30)]
    if cand.empty:
        raise ValueError("No outlet month fits the E4 drop range; try another seed.")
    e4_month = cand.index[-1]

    orders_out = orders[["order_id", "order_date", "customer_id", "region", "channel", "store_id",
                         "sales_rep_id", "status"]].copy()
    orders_out["order_date"] = orders_out["order_date"].dt.date
    lines_out = lines[["order_id", "line_no", "product_id", "quantity", "unit_price"]]
    tables = {
        "orders": orders_out, "order_lines": lines_out, "products": products,
        "customers": customers, "stores": stores, "sales_reps": reps,
    }

    effects = {
        "E1": {"name": "Seasonality", "kind": "trap",
               "planted": "Monthly demand factors identical in both years: March 0.75, November 1.25, December 1.60 (February = 1.00).",
               "expected_conclusion": "A March fall versus February is a recurring seasonal pattern, not an unusual drop.",
               "month_factor": cfg.month_factor},
        "E2": {"name": "Regional promotion", "kind": "real",
               "planted": f"{cfg.promo_region} demand x{cfg.promo_uplift} from {cfg.promo_start} to {cfg.promo_end}.",
               "expected_conclusion": f"{cfg.promo_region} sales rose in June 2025 beyond seasonality and other regions; the effect is real."},
        "E3": {"name": "Simpson's paradox (channel x category mix)", "kind": "trap",
               "planted": "Stores sell 35% Furniture orders vs 7% online; online orders carry more lines within every category.",
               "expected_conclusion": "Stores have a higher overall average order value only because of category mix; within every category online orders are larger."},
        "E4": {"name": "Small-sample noise at the outlet", "kind": "trap",
               "planted": f"Outlet S-N2 has a constant rate of {cfg.outlet_orders_per_month} orders a month.",
               "expected_conclusion": "The outlet's revenue drop in the target month is noise on a small sample.",
               "target_month": str(e4_month), "previous_month": str(e4_month - 1),
               "revenue_previous": round(float(outlet_rev[e4_month - 1]), 2),
               "revenue_target": round(float(outlet_rev[e4_month]), 2),
               "pct_change": round(float(change[e4_month]), 4),
               "orders_target_month": int(outlet_n[e4_month])},
        "E5": {"name": "Single large order", "kind": "trap",
               "planted": f"One trade order on {cfg.outlier_date} in {cfg.outlier_region} worth {cfg.outlier_share_of_prev_month:.0%} of the region's previous-month completed revenue.",
               "expected_conclusion": f"{cfg.outlier_region}'s October 2025 revenue jump is driven by one order; without it the change is ordinary.",
               "order_id": outlier_order_id, "product_id": prod_row["product_id"], "quantity": out_qty,
               "order_value": round(out_qty * float(prod_row["list_price"]), 2)},
        "E6": {"name": "Missing records", "kind": "trap",
               "planted": f"All {cfg.missing_region} orders from {cfg.missing_start} to {cfg.missing_end} removed ({n_lost} orders).",
               "expected_conclusion": f"{cfg.missing_region}'s August 2025 fall is caused by missing data, not lower sales.",
               "orders_removed": n_lost},
        "E7": {"name": "Equal sales reps", "kind": "trap",
               "planted": f"Each order credited to one of {cfg.n_reps} sales reps chosen uniformly at random.",
               "expected_conclusion": "No sales rep truly under- or over-performs; any ranking reflects chance."},
        "E8": {"name": "Category decline", "kind": "real",
               "planted": f"{cfg.decline_category} order rate falls linearly to {cfg.decline_final:.0%} between {cfg.decline_start} and {cfg.decline_end}.",
               "expected_conclusion": f"{cfg.decline_category} is genuinely declining in H2 2025 relative to other categories."},
    }
    manifest = {
        "description": "Synthetic SME homeware retailer with planted effects for the AI-analyst benchmark.",
        "simplifications": ["Each order contains products from a single category."],
        "business_rules": ["Revenue = quantity x unit_price over order lines of orders with status 'completed'."],
        "config": asdict(cfg),
        "effects": effects,
        "row_counts": {k: len(v) for k, v in tables.items()},
    }
    return tables, manifest


def write_outputs(tables: dict[str, pd.DataFrame], manifest: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    db_path = out_dir / "sme.duckdb"
    db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(db_path))
    for name, df in tables.items():
        con.register("tmp_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    con.close()
    manifest = {**manifest, "file_sha256": hashes}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    tables, manifest = generate(Config(seed=args.seed))
    write_outputs(tables, manifest, Path(args.out))
    print(json.dumps({"row_counts": manifest["row_counts"],
                      "E4_month": manifest["effects"]["E4"]["target_month"],
                      "E5_order": manifest["effects"]["E5"]["order_id"]}, indent=2))


if __name__ == "__main__":
    main()
