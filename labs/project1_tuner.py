"""CMU 15-799 Project 1: Self-Driving PostgreSQL Action Generator (actions.sql + config.json)."""
import json
from collections import Counter
from pathlib import Path

import pglast
from pglast import ast as pg_ast
import psycopg


def extract_candidate_indexes(queries: list[str], table_columns: dict[str, set[str]]) -> list[tuple[str, tuple[str, ...]]]:
    """Parse SQL queries with pglast and propose candidate single and 2-column indexes."""
    col_hits: Counter[tuple[str, str]] = Counter()
    pair_hits: Counter[tuple[str, tuple[str, str]]] = Counter()

    for sql in queries:
        tree = pglast.parse_sql(sql)
        tables_in_query: dict[str, str] = {}
        preds_by_table: dict[str, list[str]] = {}

        def walk(node):
            if node is None:
                return
            if isinstance(node, (list, tuple)):
                for item in node:
                    walk(item)
                return
            if isinstance(node, pg_ast.RangeVar) and node.relname:
                tname = node.relname.lower()
                alias = node.alias.aliasname.lower() if node.alias and node.alias.aliasname else tname
                if tname in table_columns:
                    tables_in_query[alias] = tname
                    tables_in_query[tname] = tname
            if isinstance(node, pg_ast.Node):
                for attr in node:
                    walk(getattr(node, attr))

        def walk_predicates(node):
            if node is None:
                return
            if isinstance(node, (list, tuple)):
                for item in node:
                    walk_predicates(item)
                return
            if isinstance(node, pg_ast.ColumnRef):
                fields = [f.sval.lower() for f in node.fields if isinstance(f, pg_ast.String)]
                if len(fields) == 2 and fields[0] in tables_in_query:
                    tname = tables_in_query[fields[0]]
                    cname = fields[1]
                    if cname in table_columns.get(tname, set()):
                        preds_by_table.setdefault(tname, []).append(cname)
                elif len(fields) == 1:
                    cname = fields[0]
                    matches = [t for t in set(tables_in_query.values()) if cname in table_columns.get(t, set())]
                    if len(matches) == 1:
                        preds_by_table.setdefault(matches[0], []).append(cname)
            if isinstance(node, pg_ast.Node):
                for attr in node:
                    walk_predicates(getattr(node, attr))

        walk(tree)
        # Walk WHERE and ORDER BY clauses specifically
        for raw_stmt in tree:
            stmt = raw_stmt.stmt
            if isinstance(stmt, pg_ast.SelectStmt):
                walk_predicates(stmt.whereClause)
                walk_predicates(stmt.sortClause)
                walk_predicates(stmt.fromClause)

        for tname, cols in preds_by_table.items():
            uniq = []
            for c in cols:
                if c not in uniq:
                    uniq.append(c)
            for c in uniq:
                col_hits[(tname, c)] += 1
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair_hits[(tname, (uniq[i], uniq[j]))] += 1

    candidates: list[tuple[str, tuple[str, ...]]] = []
    seen = set()
    for (tname, cols), _ in pair_hits.most_common(12):
        key = (tname, cols)
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    for (tname, col), _ in col_hits.most_common(12):
        key = (tname, (col,))
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    return candidates


def total_explain_cost(conn: psycopg.Connection, queries: list[str]) -> float:
    total = 0.0
    with conn.cursor() as cur:
        for sql in queries:
            cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
            plan = cur.fetchone()[0][0]["Plan"]
            total += float(plan["Total Cost"])
    return total


def recommend_actions(
    conn_str: str,
    queries: list[str],
    out_actions_path: Path,
    out_config_path: Path,
    max_indexes: int = 4,
    min_improvement_ratio: float = 0.05,
) -> dict:
    """Greedily pick CREATE INDEX actions using PostgreSQL EXPLAIN cost evaluation."""
    with psycopg.connect(conn_str, autocommit=True) as conn:
        table_columns: dict[str, set[str]] = {}
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name, column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                """
            )
            for tname, cname in cur.fetchall():
                table_columns.setdefault(tname.lower(), set()).add(cname.lower())

        candidates = extract_candidate_indexes(queries, table_columns)
        base_cost = total_explain_cost(conn, queries)
        current_cost = base_cost
        selected_sql: list[str] = []
        created_names: list[str] = []

        # Evaluate candidates greedily inside temporary index trials, then drop before returning
        # so the caller applies actions.sql cleanly per Project 1 grading flow.
        remaining = list(candidates)
        for step in range(max_indexes):
            best_gain = 0.0
            best_cand = None
            best_cost = current_cost
            for idx_num, (tname, cols) in enumerate(remaining):
                trial_name = f"idx_p1_trial_{step}_{idx_num}"
                col_list = ", ".join(cols)
                with conn.cursor() as cur:
                    cur.execute(f"CREATE INDEX {trial_name} ON {tname} ({col_list});")
                    cur.execute(f"ANALYZE {tname};")
                cand_cost = total_explain_cost(conn, queries)
                with conn.cursor() as cur:
                    cur.execute(f"DROP INDEX {trial_name};")
                gain = current_cost - cand_cost
                if gain > best_gain:
                    best_gain = gain
                    best_cand = (tname, cols)
                    best_cost = cand_cost

            if best_cand is None or best_gain < current_cost * min_improvement_ratio:
                break
            tname, cols = best_cand
            idx_name = f"idx_pilot_{tname}_{'_'.join(cols)}"
            col_list = ", ".join(cols)
            create_sql = f"CREATE INDEX IF NOT EXISTS {idx_name} ON {tname} ({col_list});"
            with conn.cursor() as cur:
                cur.execute(create_sql)
                cur.execute(f"ANALYZE {tname};")
            created_names.append(idx_name)
            selected_sql.append(create_sql)
            current_cost = best_cost
            remaining.remove(best_cand)

        # Roll back trial indexes so the evaluation harness starts from a clean baseline
        with conn.cursor() as cur:
            for idx_name in created_names:
                cur.execute(f"DROP INDEX IF EXISTS {idx_name};")
            for tname in table_columns:
                cur.execute(f"ANALYZE {tname};")

    out_actions_path.write_text("\n".join(selected_sql) + ("\n" if selected_sql else ""), encoding="utf-8")
    out_config_path.write_text(json.dumps({"VACUUM": True}, indent=2) + "\n", encoding="utf-8")
    return {
        "candidates_considered": len(candidates),
        "baseline_explain_cost": round(base_cost, 2),
        "estimated_tuned_explain_cost": round(current_cost, 2),
        "selected_actions": selected_sql,
    }
