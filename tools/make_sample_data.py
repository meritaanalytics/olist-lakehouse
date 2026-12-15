"""Generate a small, Olist-shaped dataset (9 CSVs) so the pipeline can run without the Kaggle download.

The data is synthetic. It has the same columns as the real files and a few planted problems
(duplicate rows, a bad date, an order with no delivery date, a category with no translation)
so the cleaning and data-quality steps have something to catch.

    python tools/make_sample_data.py --out data/raw --orders 6000
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "MA", "PE", "GO"]
STATE_P = [0.42, 0.13, 0.12, 0.06, 0.06, 0.04, 0.04, 0.03, 0.04, 0.06]
STATE_XY = {"SP": (-23.5, -46.6), "RJ": (-22.9, -43.2), "MG": (-19.9, -43.9), "RS": (-30.0, -51.2),
            "PR": (-25.4, -49.3), "BA": (-12.9, -38.5), "SC": (-27.6, -48.5), "MA": (-2.5, -44.3),
            "PE": (-8.0, -34.9), "GO": (-16.7, -49.3)}
CATS_PT = ["beleza_saude", "relogios_presentes", "cama_mesa_banho", "esporte_lazer", "informatica_acessorios",
           "moveis_decoracao", "telefonia", "pc_gamer"]
CATS_EN = {"beleza_saude": "health_beauty", "relogios_presentes": "watches_gifts", "cama_mesa_banho": "bed_bath_table",
           "esporte_lazer": "sports_leisure", "informatica_acessorios": "computers_accessories",
           "moveis_decoracao": "furniture_decor", "telefonia": "telephony"}   # pc_gamer has no translation on purpose


def hexid(rng, n, prefix):
    return [f"{prefix}{x:031x}"[:32] for x in rng.integers(0, 16 ** 15, n) * 7919 + np.arange(n)]


def main(out, n_orders, seed=42):
    rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)

    # geography
    zips, geo_rows = [], []
    for st in STATES:
        lat0, lng0 = STATE_XY[st]
        for k in range(12):
            z = f"{(STATES.index(st) + 1) * 1000 + k * 37:05d}"
            zips.append((z, st))
            for _ in range(rng.integers(2, 6)):
                geo_rows.append((z, lat0 + rng.normal(0, 0.25), lng0 + rng.normal(0, 0.25), "sao paulo", st.lower()))
    geo_rows.append(("99999", 45.0, 10.0, "nowhere", "XX"))      # outside Brazil: must be filtered out
    pd.DataFrame(geo_rows, columns=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
                                    "geolocation_city", "geolocation_state"]).to_csv(
        out / "olist_geolocation_dataset.csv", index=False)

    # customers: about 3% of people order twice
    n_people = int(n_orders * 0.97)
    people = hexid(rng, n_people, "u")
    order_person = np.concatenate([np.arange(n_people), rng.integers(0, n_people, n_orders - n_people)])
    rng.shuffle(order_person)
    p_state = rng.choice(len(STATES), n_people, p=STATE_P)
    cust_ids = hexid(rng, n_orders, "c")
    cust = pd.DataFrame({
        "customer_id": cust_ids, "customer_unique_id": [people[i] for i in order_person],
        "customer_zip_code_prefix": [zips[[j for j, (_, s) in enumerate(zips) if s == STATES[p_state[i]]][0]][0]
                                     for i in order_person],
        "customer_city": ["sao paulo "] * n_orders, "customer_state": [STATES[p_state[i]].lower() if k % 50 == 0
                                                                       else STATES[p_state[i]] for k, i in enumerate(order_person)]})
    cust.to_csv(out / "olist_customers_dataset.csv", index=False)

    # sellers
    n_sellers = max(20, n_orders // 40)
    s_ids = hexid(rng, n_sellers, "s")
    s_state = rng.choice(len(STATES), n_sellers, p=STATE_P)
    s_quality = rng.normal(0, 0.9, n_sellers)          # some sellers are slower than others
    pd.DataFrame({"seller_id": s_ids, "seller_zip_code_prefix": [zips[s_state[i] * 12][0] for i in range(n_sellers)],
                  "seller_city": "campinas", "seller_state": [STATES[i] for i in s_state]}).to_csv(
        out / "olist_sellers_dataset.csv", index=False)

    # products
    n_prod = max(60, n_orders // 10)
    p_ids = hexid(rng, n_prod, "p")
    p_cat = rng.choice(CATS_PT, n_prod, p=[.2, .12, .15, .12, .12, .1, .1, .09])
    prod = pd.DataFrame({"product_id": p_ids, "product_category_name": p_cat,
                         "product_name_lenght": rng.integers(20, 70, n_prod),
                         "product_description_lenght": rng.integers(100, 1500, n_prod),
                         "product_photos_qty": rng.integers(1, 6, n_prod),
                         "product_weight_g": rng.gamma(2, 600, n_prod).astype(int),
                         "product_length_cm": rng.integers(10, 60, n_prod),
                         "product_height_cm": rng.integers(5, 40, n_prod),
                         "product_width_cm": rng.integers(10, 50, n_prod)})
    prod.loc[rng.choice(n_prod, 3, replace=False), "product_category_name"] = np.nan
    prod.to_csv(out / "olist_products_dataset.csv", index=False)
    pd.DataFrame({"product_category_name": list(CATS_EN), "product_category_name_english": list(CATS_EN.values())}
                 ).to_csv(out / "product_category_name_translation.csv", index=False)

    # orders: Jan 2017 - Aug 2018, growing volume
    t = rng.beta(2.0, 1.4, n_orders)
    purchase = pd.Series(pd.Timestamp("2017-01-01") + pd.to_timedelta(t * 600, unit="D") + pd.to_timedelta(
        rng.integers(0, 86400, n_orders), unit="s"))
    order_ids = hexid(rng, n_orders, "o")
    items_per = rng.choice([1, 2, 3], n_orders, p=[.88, .09, .03])
    item_rows = []
    for k in range(n_orders):
        for j in range(items_per[k]):
            item_rows.append((order_ids[k], j + 1, p_ids[rng.integers(n_prod)], s_ids[(sidx := rng.integers(n_sellers))],
                              round(float(rng.gamma(2, 65)) + 5, 2), round(float(rng.gamma(2, 9)) + 4, 2), sidx))
    items = pd.DataFrame(item_rows, columns=["order_id", "order_item_id", "product_id", "seller_id", "price",
                                             "freight_value", "_sidx"])
    first_seller = items.groupby("order_id")["_sidx"].first().reindex(order_ids).values
    cust_state = cust["customer_state"].str.upper().values
    dist_far = np.array([0.0 if STATES[s_state[sx]] == cs else 1.0 for sx, cs in zip(first_seller, cust_state)])

    promised = rng.uniform(12, 38, n_orders)
    actual = promised * rng.normal(0.62, 0.18, n_orders) + 1.5 * dist_far + 2.0 * s_quality[first_seller.astype(int)] ** 2 * (s_quality[first_seller.astype(int)] > 0)
    actual = np.clip(actual, 2, None)
    status = rng.choice(["delivered", "shipped", "canceled", "unavailable", "invoiced"], n_orders,
                        p=[.967, .010, .008, .003, .012])
    delivered = purchase + pd.to_timedelta(actual, unit="D")
    estimated = (purchase + pd.to_timedelta(promised, unit="D")).dt.normalize()
    fmt = lambda s: s.dt.strftime("%Y-%m-%d %H:%M:%S")
    orders = pd.DataFrame({
        "order_id": order_ids, "customer_id": cust_ids, "order_status": status,
        "order_purchase_timestamp": fmt(purchase),
        "order_approved_at": fmt(purchase + pd.to_timedelta(900, unit="s")),
        "order_delivered_carrier_date": fmt(purchase + pd.to_timedelta(actual * 0.2, unit="D")),
        "order_delivered_customer_date": fmt(delivered),
        "order_estimated_delivery_date": fmt(estimated)})
    not_delivered = status != "delivered"
    for c in ["order_delivered_carrier_date", "order_delivered_customer_date"]:
        orders.loc[not_delivered, c] = np.nan
    orders.loc[5, "order_delivered_customer_date"] = np.nan                    # delivered, but no delivery date
    orders.loc[7, "order_purchase_timestamp"] = "not a date"                    # corrupt value
    orders = pd.concat([orders, orders.iloc[[10, 11]]])                         # duplicate rows
    orders.to_csv(out / "olist_orders_dataset.csv", index=False)

    items = pd.concat([items.drop(columns="_sidx"), items.drop(columns="_sidx").iloc[[3]]])
    items["shipping_limit_date"] = "2018-01-01 10:00:00"
    items[["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price",
           "freight_value"]].to_csv(out / "olist_order_items_dataset.csv", index=False)

    # payments
    pay_type = rng.choice(["credit_card", "boleto", "voucher", "debit_card"], n_orders, p=[.76, .19, .04, .01])
    tot = items.drop_duplicates(["order_id", "order_item_id"]).assign(v=lambda d: d.price + d.freight_value) \
        .groupby("order_id")["v"].sum().reindex(order_ids).fillna(0).round(2).values
    pd.DataFrame({"order_id": order_ids, "payment_sequential": 1, "payment_type": pay_type,
                  "payment_installments": np.where(pay_type == "credit_card", rng.integers(1, 10, n_orders), 1),
                  "payment_value": tot}).to_csv(out / "olist_order_payments_dataset.csv", index=False)

    # reviews: late orders get lower scores
    late = (delivered.dt.normalize() > estimated).values
    base = np.where(late, rng.choice([1, 2, 3, 4, 5], n_orders, p=[.45, .2, .15, .1, .1]),
                    rng.choice([1, 2, 3, 4, 5], n_orders, p=[.04, .03, .08, .25, .60]))
    rev = pd.DataFrame({"review_id": hexid(rng, n_orders, "r"), "order_id": order_ids, "review_score": base,
                        "review_comment_title": np.nan,
                        "review_comment_message": np.where(rng.random(n_orders) < .1, "great\nproduct", None),
                        "review_creation_date": fmt(delivered + pd.to_timedelta(2, unit="D")),
                        "review_answer_timestamp": fmt(delivered + pd.to_timedelta(3, unit="D"))})
    rev = rev[~not_delivered | (rng.random(n_orders) < .5)]
    rev.to_csv(out / "olist_order_reviews_dataset.csv", index=False)
    print(f"Sample dataset written to {out} ({n_orders:,} orders, 9 files)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--orders", type=int, default=6000)
    a = ap.parse_args()
    main(a.out, a.orders)
