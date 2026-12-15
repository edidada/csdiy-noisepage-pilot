"""End-to-end verification of CMU 15-799 NoisePage Pilot components & Project 1 PostgreSQL tuning."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import yaml
from sklearn.metrics import mean_absolute_percentage_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Upstream behavior/modeling/featurewiz is an optional 2022 submodule not needed by get_model()
import types
_fw_mod = types.ModuleType("behavior.modeling.featurewiz")
_fw_mod.featurewiz = types.ModuleType("behavior.modeling.featurewiz.featurewiz")
sys.modules.setdefault("behavior.modeling.featurewiz", _fw_mod)

from behavior.modeling.model import get_model
from forecast.model import ForecastDataset, LSTM
from labs.project1_tuner import recommend_actions


def verify_cython_plan_diff():
    import diff_c

    assert hasattr(diff_c, "__file__")
    return {"cython_module": Path(diff_c.__file__).name, "status": "ok"}


def verify_behavior_models():
    cfg = yaml.safe_load((ROOT / "config/behavior/modeling.yaml").read_text(encoding="utf-8"))["modeling"]
    # Keep CI fast and deterministic
    cfg["num_jobs"] = 2
    cfg["rf"]["n_estimators"] = 25
    cfg["gbm"]["n_estimators"] = 120
    cfg["gbm"]["num_leaves"] = 31

    rng = np.random.default_rng(15799)
    n = 600
    rows_scanned = rng.uniform(100, 50000, size=n)
    selectivity = rng.uniform(0.001, 0.5, size=n)
    is_index = rng.integers(0, 2, size=n).astype(float)
    width = rng.uniform(16, 256, size=n)
    X = np.column_stack([rows_scanned, selectivity, is_index, width])
    # Realistic nonlinear operating-unit cost (elapsed_us, buffer_reads)
    y_elapsed = np.maximum(
        np.where(is_index > 0.5, 0.08 * rows_scanned * selectivity + 15.0 * np.log2(rows_scanned), 0.35 * rows_scanned)
        + 0.02 * width
        + rng.normal(0, 15.0, size=n),
        50.0,
    )
    y_buffers = np.maximum(
        np.where(is_index > 0.5, 0.01 * rows_scanned * selectivity + 25.0, 0.05 * rows_scanned + 25.0)
        + rng.normal(0, 2.0, size=n),
        20.0,
    )
    Y = np.column_stack([y_elapsed, y_buffers])
    X_tr, X_te = X[:480], X[480:]
    Y_tr, Y_te = Y[:480], Y[480:]

    scores = {}
    mapes = {}
    for method in ["lr", "dt", "rf", "gbm"]:
        model = get_model(method, cfg)
        model.fit(X_tr, Y_tr)
        preds = model.predict(X_te)
        scores[method] = round(float(r2_score(Y_te, preds)), 4)
        mapes[method] = round(float(mean_absolute_percentage_error(Y_te, preds)), 4)

    assert scores["rf"] > 0.90, f"RF behavior model R2 too low: {scores['rf']}"
    assert scores["gbm"] > 0.70 and mapes["gbm"] < 0.30, (
        f"GBM (MAPE objective) out of tolerance: r2={scores['gbm']}, mape={mapes['gbm']}"
    )
    return {"r2_scores": scores, "mape_scores": mapes, "status": "ok"}


def verify_workload_forecaster():
    idx = pd.date_range("2026-01-01 00:00:00", periods=160, freq="1s")
    t = np.arange(len(idx), dtype=np.float32)
    counts = 50.0 + 30.0 * np.sin(2.0 * np.pi * t / 20.0)
    df = pd.DataFrame({"q_template_0": counts}, index=idx)

    horizon = pd.Timedelta("1s")
    interval = pd.Timedelta("1s")
    seq_len = 8
    train_ds = ForecastDataset(df.iloc[:120], horizon=horizon, interval=interval, sequence_length=seq_len)
    test_ds = ForecastDataset(df.iloc[120:], horizon=horizon, interval=interval, sequence_length=seq_len)

    model = LSTM(
        horizon=horizon,
        interval=interval,
        sequence_length=seq_len,
        input_size=1,
        hidden_layer_size=32,
        num_hidden_layers=1,
        output_size=1,
        lr=0.01,
        epochs=25,
    )
    model.fit(train_ds)

    preds = []
    targets = []
    vals = test_ds.raw_df.values
    for i in range(seq_len, len(vals) - 1):
        seq = vals[i - seq_len : i]
        preds.append(float(model.predict(seq)))
        targets.append(float(vals[i, 0]))
    rmse = float(np.sqrt(np.mean((np.array(preds) - np.array(targets)) ** 2)))
    std = float(np.std(targets))
    assert rmse < 0.35 * std, f"LSTM forecast RMSE too high: {rmse:.3f} vs std {std:.3f}"
    return {"lstm_test_rmse": round(rmse, 4), "series_std": round(std, 4), "rmse_to_std": round(rmse / std, 4)}


def setup_project1_db(conn_str: str):
    with psycopg.connect(conn_str, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS reviews, items, users CASCADE;")
            cur.execute(
                """
                CREATE TABLE users (
                    u_id INT PRIMARY KEY,
                    region INT NOT NULL,
                    name TEXT NOT NULL
                );
                CREATE TABLE items (
                    i_id INT PRIMARY KEY,
                    category INT NOT NULL,
                    title TEXT NOT NULL
                );
                CREATE TABLE reviews (
                    r_id INT PRIMARY KEY,
                    u_id INT NOT NULL,
                    i_id INT NOT NULL,
                    rating INT NOT NULL,
                    created_day INT NOT NULL,
                    comment TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                INSERT INTO users (u_id, region, name)
                SELECT g, (g % 50), 'user_' || g
                FROM generate_series(1, 5000) AS g;
                """
            )
            cur.execute(
                """
                INSERT INTO items (i_id, category, title)
                SELECT g, (g % 40), 'item_' || g
                FROM generate_series(1, 2000) AS g;
                """
            )
            cur.execute(
                """
                INSERT INTO reviews (r_id, u_id, i_id, rating, created_day, comment)
                SELECT
                    g,
                    ((g * 37) % 5000) + 1,
                    ((g * 53) % 2000) + 1,
                    (g % 5) + 1,
                    (g % 365) + 1,
                    repeat('x', 80)
                FROM generate_series(1, 60000) AS g;
                """
            )
            cur.execute("VACUUM ANALYZE;")


def run_workload(conn_str: str, queries: list[str], repeats: int = 3):
    plan_nodes = []
    explain_costs = []
    digests = []
    with psycopg.connect(conn_str, autocommit=True) as conn:
        with conn.cursor() as cur:
            for sql in queries:
                cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
                plan = cur.fetchone()[0][0]["Plan"]
                explain_costs.append(float(plan["Total Cost"]))
                plan_nodes.append(json.dumps(plan))
                cur.execute(sql)
                rows = cur.fetchall()
                digests.append(hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()[:16])

            # Warmup + timed runs
            for sql in queries:
                cur.execute(sql)
                cur.fetchall()
            t0 = time.perf_counter()
            for _ in range(repeats):
                for sql in queries:
                    cur.execute(sql)
                    cur.fetchall()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    used_index = sum(1 for p in plan_nodes if "Index" in p)
    return {
        "total_explain_cost": round(sum(explain_costs), 2),
        "avg_workload_ms": round(elapsed_ms, 3),
        "queries_using_index": used_index,
        "total_queries": len(queries),
        "result_digests": digests,
    }


def verify_project1_postgres():
    conn_str = os.environ.get(
        "PILOT_PG_CONN",
        "host=localhost port=5432 dbname=project1db user=project1user password=project1pass",
    )
    setup_project1_db(conn_str)
    queries = [
        "SELECT r_id, rating FROM reviews WHERE u_id = 421 ORDER BY r_id;",
        "SELECT r_id, rating FROM reviews WHERE i_id = 777 AND rating = 5 ORDER BY r_id;",
        "SELECT u.u_id, COUNT(*) FROM users u JOIN reviews r ON u.u_id = r.u_id WHERE u.region = 12 GROUP BY u.u_id ORDER BY u.u_id;",
        "SELECT i.i_id, AVG(r.rating) FROM items i JOIN reviews r ON i.i_id = r.i_id WHERE i.category = 7 GROUP BY i.i_id ORDER BY i.i_id;",
        "SELECT r_id, u_id FROM reviews WHERE created_day = 180 AND rating >= 4 ORDER BY r_id;",
        "SELECT COUNT(*) FROM reviews WHERE i_id = 1234;",
    ]
    baseline = run_workload(conn_str, queries)

    actions_path = Path("results/actions.sql")
    config_path = Path("results/config.json")
    rec = recommend_actions(conn_str, queries, actions_path, config_path, max_indexes=4)

    # Apply actions.sql and VACUUM per Project 1 grading flow
    actions_sql = [line.strip() for line in actions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with psycopg.connect(conn_str, autocommit=True) as conn:
        with conn.cursor() as cur:
            for stmt in actions_sql:
                cur.execute(stmt)
            if cfg.get("VACUUM"):
                cur.execute("VACUUM ANALYZE;")

    tuned = run_workload(conn_str, queries)
    assert baseline["result_digests"] == tuned["result_digests"], "Query results changed after indexing!"
    cost_speedup = baseline["total_explain_cost"] / max(tuned["total_explain_cost"], 1e-6)
    wall_speedup = baseline["avg_workload_ms"] / max(tuned["avg_workload_ms"], 1e-6)
    assert tuned["queries_using_index"] >= 4, f"Too few queries used indexes: {tuned}"
    assert cost_speedup >= 5.0, f"EXPLAIN cost speedup too small: {cost_speedup:.2f}x"
    assert wall_speedup >= 2.0, f"Wall-clock speedup too small: {wall_speedup:.2f}x"

    return {
        "recommendation": rec,
        "baseline": baseline,
        "tuned": tuned,
        "explain_cost_speedup": round(cost_speedup, 2),
        "wall_clock_speedup": round(wall_speedup, 2),
        "results_exact_match": True,
    }


def main():
    os.makedirs("results", exist_ok=True)
    summary = {
        "cython_plan_diff": verify_cython_plan_diff(),
        "behavior_modeling": verify_behavior_models(),
        "workload_forecasting": verify_workload_forecaster(),
        "project1_postgres_tuning": verify_project1_postgres(),
        "status": "PASS",
    }
    (Path("results") / "pilot-15799-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("NOISEPAGE_PILOT_15799_VERIFIED")


if __name__ == "__main__":
    main()
