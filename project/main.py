import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from algorithms import (
    MyHashMap,
    SegmentTreeIndex,
    bootstrap as run_bootstrap,
    build_index,
    custom_signature,
    estimate_jaccard,
    find_candidates,
    generate_hash_params,
    jaccard,
    lower_bound,
    IsolationForest
)


BASE = Path(__file__).parent

cache = BASE / "orders.pkl"
if cache.exists():
    df = pd.read_pickle(cache)
else:
    df = pd.read_excel(BASE / "ecommerce_orders_120000.xlsx", sheet_name="Orders")
    df.to_pickle(cache)

by_order, by_customer = MyHashMap(), MyHashMap()
customers = []
for i, (oid, cid) in enumerate(zip(df.order_id.tolist(), df.customer_id.tolist())):
    by_order.put(oid, i)
    rows = by_customer.get(cid)
    if rows is None:
        rows = []
        by_customer.put(cid, rows)
        customers.append(cid)
    rows.append(i)

amounts = df.total_amount.to_numpy()
order_by_amount = np.argsort(amounts, kind="stable")
sorted_amounts = amounts[order_by_amount]

first_day = dt.date(2025, 1, 1)
daily = np.bincount(df.order_datetime.dt.dayofyear - 1, weights=amounts, minlength=365)
tree = SegmentTreeIndex(daily.tolist())

WIDTH = 2
products = df.product_id.to_numpy()
profiles = {cid: set(products[by_customer.get(cid)].tolist()) for cid in customers}
params = generate_hash_params(128)
signatures = {cid: custom_signature(items, params) for cid, items in profiles.items()}
lsh_index = build_index(signatures, WIDTH)

X = df[["quantity", "unit_price", "discount_pct", "total_amount"]]
scores = IsolationForest().fit(X.to_numpy(float)).score(X.to_numpy(float))
anomaly_order = np.argsort(-scores)


app = FastAPI(title="Анализ заказов")

def records(idx):
    return df.iloc[idx].to_dict("records")

@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/api/order")
def order(order_id: int):
    i = by_order.get(order_id)

    if i is None:
        raise HTTPException(404, "Заказ не найден")

    return {"rows": records([i])}

@app.get("/api/customer")
def customer(customer_id: int):
    idx = by_customer.get(customer_id)

    if idx is None:
        raise HTTPException(404, "Покупатель не найден")

    return {"заказов": len(idx), "сумма": round(float(amounts[idx].sum()), 2),
            "rows": records(idx[:50])}

@app.get("/api/range")
def amount_range(low: float, high: float, limit: int = Query(20, ge=1, le=200)):
    if low > high:
        raise HTTPException(400, "low больше high")

    left, s1 = lower_bound(sorted_amounts, low)
    right, s2 = lower_bound(sorted_amounts, high, strict=True)

    return {"найдено": right - left, "шагов_бинпоиска": s1 + s2,
            "rows": records(order_by_amount[left:min(right, left + limit)])}

@app.get("/api/revenue")
def revenue(start: dt.date, end: dt.date):
    a, b = (start - first_day).days, (end - first_day).days

    if not 0 <= a <= b < 365:
        raise HTTPException(400, "Даты должны быть в пределах 2025 года, start <= end")

    total = tree.query(a, b)
    best = float(daily[a:b + 1].max())

    return {"выручка": round(total, 2), "максимум_за_день": round(best, 2),
            "в_среднем_за_день": round(total / (b - a + 1), 2)}

@app.get("/api/options")
def options():
    return {"category": sorted(df.category.unique().tolist()),
            "city": sorted(df.city.unique().tolist())}

@app.get("/api/bootstrap")
def bootstrap(field: str, value: str, n_boot: int = Query(1000, ge=100, le=5000),
              level: float = Query(0.95, gt=0.5, lt=1)):
    if field not in ("category", "city"):
        raise HTTPException(400, "field: category или city")

    x = amounts[(df[field] == value).to_numpy()]

    if not len(x):
        raise HTTPException(404, "Нет такого значения")

    means = run_bootstrap(x, repeats=n_boot)
    mean = float(x.mean())
    tail = (1 - level) * 50
    low, high = np.percentile(means, [tail, 100 - tail])
    counts, edges = np.histogram(means, bins=20)

    return {
        "заказов": len(x), "средний_чек": round(mean, 2),
        "интервал": f"{low:.2f} – {high:.2f}",
        "hist": [[round(float(e), 1), int(c)] for e, c in zip(edges, counts)]
    }

@app.get("/api/similar")
def similar(customer_id: int):
    if by_customer.get(customer_id) is None:
        raise HTTPException(404, "Покупатель не найден")

    found = find_candidates(customer_id, signatures, lsh_index, WIDTH)
    mine = profiles[customer_id]
    rows = [{"customer_id": c,
             "jaccard_точный": round(jaccard(mine, profiles[c]), 3),
             "jaccard_minhash": round(estimate_jaccard(signatures[customer_id], signatures[c]), 3),
             "общих_товаров": len(mine & profiles[c])} for c in found]
    rows.sort(key=lambda r: r["jaccard_точный"], reverse=True)
    rows = rows[:10]

    return {"кандидатов_LSH": len(found), "всего_покупателей": len(customers), "rows": rows}

@app.get("/api/anomalies")
def anomalies(top: int = Query(20, ge=1, le=200)):
    idx = anomaly_order[:top]
    rows = records(idx)

    for row, s in zip(rows, scores[idx]):
        row["score"] = round(float(s), 3)

    return {"rows": [{"score": r.pop("score"), **r} for r in rows]}
