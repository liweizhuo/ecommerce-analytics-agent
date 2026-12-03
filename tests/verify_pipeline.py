"""Independent source-data checks. Run with .venv/Scripts/python tests/verify_pipeline.py."""

import hashlib
import json
import os
import unittest
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("OLIST_DATA_DIR", ROOT / "data")).resolve()


class PipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = duckdb.connect(str(DATA_ROOT / "database/olist.duckdb"), read_only=True)
        cls.orders = pd.read_csv(DATA_ROOT / "raw/olist_orders_dataset.csv")
        cls.reviews = pd.read_csv(
            DATA_ROOT / "raw/olist_order_reviews_dataset.csv", dtype={"review_id": "string", "order_id": "string"}
        )
        r = cls.reviews.copy()
        for c in ["review_creation_date", "review_answer_timestamp"]:
            r[c] = pd.to_datetime(r[c], errors="coerce")
        for c in ["review_comment_message", "review_comment_title"]:
            r[c] = r[c].fillna("")
        cls.canonical = r.sort_values(
            [
                "order_id",
                "review_answer_timestamp",
                "review_creation_date",
                "review_id",
                "review_score",
                "review_comment_message",
                "review_comment_title",
            ],
            ascending=[True, False, False, False, False, False, False],
            na_position="last",
        ).drop_duplicates("order_id")

    @classmethod
    def tearDownClass(cls):
        cls.con.close()

    def scalar(self, sql):
        return self.con.execute(sql).fetchone()[0]

    def test_01_order_grain(self):
        self.assertEqual(self.scalar("SELECT count(*) FROM fact_order"), len(self.orders))
        self.assertEqual(self.scalar("SELECT count(DISTINCT order_id) FROM fact_order"), len(self.orders))

    def test_02_review_choice_independent_pandas(self):
        actual = self.con.execute(
            "SELECT order_id,review_id,review_score,review_comment_message FROM review_canonical ORDER BY order_id"
        ).df()
        expected = (
            self.canonical[["order_id", "review_id", "review_score", "review_comment_message"]]
            .sort_values("order_id")
            .reset_index(drop=True)
        )
        actual["review_score"] = pd.to_numeric(actual["review_score"])
        actual["review_comment_message"] = actual["review_comment_message"].fillna("")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    def test_03_review_denominators(self):
        scores = self.canonical["review_score"]
        valid = scores.between(1, 5)
        self.assertEqual(self.scalar("SELECT count(*) FROM fact_order WHERE valid_review"), int(valid.sum()))
        self.assertEqual(
            self.scalar("SELECT count(*) FROM fact_order WHERE low_score"), int((valid & scores.le(2)).sum())
        )

    def test_04_item_money_no_fanout(self):
        for col in ["price", "freight_value"]:
            source = self.scalar(f"SELECT sum(cast({col} AS DECIMAL(18,2))) FROM raw_items")
            target = "item_value" if col == "price" else col
            self.assertEqual(source, self.scalar(f"SELECT sum({target}) FROM fact_order"))

    def test_05_payment_money_no_fanout(self):
        self.assertEqual(
            self.scalar("SELECT sum(cast(payment_value AS DECIMAL(18,2))) FROM raw_payments"),
            self.scalar("SELECT sum(payment_value) FROM fact_order"),
        )

    def test_06_delay_independent_pandas(self):
        o = self.orders.copy()
        p = pd.to_datetime(o.order_purchase_timestamp, errors="coerce")
        d = pd.to_datetime(o.order_delivered_customer_date, errors="coerce")
        e = pd.to_datetime(o.order_estimated_delivery_date, errors="coerce")
        valid = o.order_status.eq("delivered") & d.ge(p) & e.notna()
        late = d.dt.normalize().gt(e.dt.normalize()) & valid
        self.assertEqual(self.scalar("SELECT count(is_late) FROM fact_order"), int(valid.sum()))
        self.assertEqual(self.scalar("SELECT count(*) FROM fact_order WHERE is_late"), int(late.sum()))

    def test_07_category_population_partition(self):
        self.assertEqual(
            self.scalar("SELECT count(*) FROM diagnosis_population"),
            self.scalar("SELECT sum(rated_orders) FROM mart_category"),
        )
        self.assertEqual(
            self.scalar("SELECT count(*) FROM diagnosis_population WHERE low_score"),
            self.scalar("SELECT sum(low_score_orders) FROM mart_category"),
        )
        self.assertEqual(
            self.scalar(
                "SELECT count(*) FROM diagnosis_population WHERE category_count<>1 OR single_category IS NULL OR single_category='unknown'"
            ),
            0,
        )

    def test_08_seller_population_partition(self):
        self.assertEqual(
            self.scalar("SELECT sum(rated_orders) FROM mart_seller"),
            self.scalar(
                "SELECT count(*) FROM fact_order WHERE seller_count=1 AND valid_review AND is_late IS NOT NULL"
            ),
        )

    def test_09_foreign_keys(self):
        audit = json.loads((ROOT / "tests/fixtures/source_manifest.json").read_text(encoding="utf-8"))
        for rel in audit["foreign_keys"]:
            left, right = rel["relationship"].split(" -> ")
            table, column = left.split(".")
            parent, parent_column = right.split(".")
            unmatched = self.scalar(
                f"SELECT count(*) FROM raw_{table} a LEFT JOIN raw_{parent} b "
                f"ON a.{column}=b.{parent_column} WHERE a.{column} IS NOT NULL AND b.{parent_column} IS NULL"
            )
            self.assertEqual(unmatched, 0, rel["relationship"])

    def test_10_raw_files_unchanged(self):
        audit = json.loads((ROOT / "tests/fixtures/source_manifest.json").read_text(encoding="utf-8"))
        names = {"category_translation": "product_category_name_translation.csv"}
        for table, info in audit["tables"].items():
            name = names.get(
                table,
                f"olist_{'order_items' if table == 'items' else 'order_payments' if table == 'payments' else 'order_reviews' if table == 'reviews' else table}_dataset.csv",
            )
            self.assertEqual(hashlib.sha256((DATA_ROOT / "raw" / name).read_bytes()).hexdigest(), info["sha256"])

    def test_11_saved_baseline_reproducible(self):
        baselines = json.loads((ROOT / "tests/fixtures/query_baselines.json").read_text(encoding="utf-8"))
        for item in baselines:
            if "sql" not in item:
                continue
            cur = self.con.execute(item["sql"])
            cols = [c[0] for c in cur.description]
            actual = [dict(zip(cols, r)) for r in cur.fetchall()]
            normalized = json.loads(json.dumps(actual, default=str))
            self.assertEqual(normalized, item["expected"], item["id"])

    def test_12_evidence_is_actual_low_score_text(self):
        rows = self.con.execute(
            "SELECT order_id, review_id, review_comment_message FROM fact_order "
            "WHERE low_score AND review_comment_message IS NOT NULL ORDER BY order_id LIMIT 10"
        ).fetchall()
        self.assertEqual(len(rows), 10)
        canonical = self.canonical.set_index("order_id")
        for order_id, review_id, text in rows:
            expected = canonical.loc[order_id]
            self.assertEqual((review_id, text), (expected["review_id"], expected["review_comment_message"]))
            self.assertLessEqual(expected["review_score"], 2)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PipelineChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    summary = {
        "tests": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
        "checks": [name for name in dir(PipelineChecks) if name.startswith("test_")],
    }
    report_path = Path(os.environ.get("OLIST_PIPELINE_REPORT_PATH", ROOT / "evaluation/verification_results.json"))
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
