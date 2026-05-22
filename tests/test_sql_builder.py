from __future__ import annotations

from chatbot.sql_builder import DEFAULT_ANALYTICS_TABLE, DEFAULT_DETAIL_TABLE, build_mode_sql
from tests.support import TraceTestCase


class SqlBuilderTests(TraceTestCase):
    def test_summary_sql_uses_date_and_filter_binds(self):
        """SQL builder: summary mode becomes an aggregate Oracle query."""
        params = {
            "date_start": "2025-01-01",
            "date_end": "2025-01-31",
            "category": "Mobil Bankacilik",
            "comment_type": "Sikayet",
            "segment": "Detractor",
        }

        sql = build_mode_sql("summary", params)

        self.trace("SQL", sql.to_dict())
        self.assertIn("COUNT(*) AS TOTAL_COMMENTS", sql.query)
        self.assertEqual(sql.tables["detail"], DEFAULT_DETAIL_TABLE)
        self.assertEqual(sql.tables["analytics"], DEFAULT_ANALYTICS_TABLE)
        self.assertIn("FROM DM.FACT_SURVEYS_DETAIL detail_rows", sql.query)
        self.assertIn("FROM DDM.ANALYTIC_NPS_RESULTS analytic_rows", sql.query)
        self.assertIn("d.AS_OF_DATE >= TO_DATE(:date_start, 'YYYYMMDD')", sql.query)
        self.assertIn("UPPER(r.FIRST_MAIN_CATEGORY) = UPPER(:category)", sql.query)
        self.assertIn("UPPER(r.SECOND_MAIN_CATEGORY) = UPPER(:category)", sql.query)
        self.assertIn("d.NPS_SCORE <= 6", sql.query)
        self.assertEqual(sql.binds["date_start"], "20250101")
        self.assertEqual(sql.binds["date_end"], "20250131")
        self.assertEqual(sql.binds["category"], "Mobil Bankacilik")

    def test_topic_sql_groups_by_subcategory_when_category_is_known(self):
        """SQL builder: topic mode drills into subcategories after category filtering."""
        params = {
            "date_start": "2025-01-01",
            "date_end": "2025-01-31",
            "category": "ATM",
        }

        sql = build_mode_sql("topic", params)

        self.trace("SQL", sql.to_dict())
        self.assertIn("WHEN UPPER(r.FIRST_MAIN_CATEGORY) = UPPER(:category) THEN r.FIRST_SUBCATEGORY", sql.query)
        self.assertIn("WHEN UPPER(r.SECOND_MAIN_CATEGORY) = UPPER(:category) THEN r.SECOND_SUBCATEGORY", sql.query)
        self.assertIn("GROUP BY CASE", sql.query)
        self.assertIn("FETCH FIRST 10 ROWS ONLY", sql.query)

    def test_sentiment_filter_uses_comment_type_and_emotion(self):
        """SQL builder: positive/negative sentiment slots map to analytic result columns."""
        sql = build_mode_sql("summary", {"sentiment": "positive"})

        self.trace("SQL", sql.to_dict())
        self.assertIn("UPPER(r.COMMENT_TYPE) = UPPER('Memnuniyet')", sql.query)
        self.assertIn("UPPER(r.EMOTION) IN (UPPER('Mutlu'), UPPER('Umutlu'), UPPER('Minnettar'))", sql.query)

    def test_trend_intent_groups_topic_sql_by_requested_grain(self):
        """SQL builder: trend intent changes topic grouping from categories to dates."""
        params = {
            "date_start": "2025-01-01",
            "date_end": "2025-03-31",
            "primary_intent": "trend_analysis",
            "aggregation_level": "weekly",
        }

        sql = build_mode_sql("topic", params)

        self.trace("SQL", sql.to_dict())
        self.assertIn("TRUNC(d.AS_OF_DATE, 'IW') AS TOPIC", sql.query)
        self.assertIn("GROUP BY TRUNC(d.AS_OF_DATE, 'IW')", sql.query)
        self.assertNotIn("FETCH FIRST 10 ROWS ONLY", sql.query)

    def test_example_sql_caps_limit_and_selects_comment_columns(self):
        """SQL builder: example mode emits a limited raw comment query."""
        params = {
            "period": "aylik",
            "limit": 999,
            "emotion": "Kizgin",
        }

        sql = build_mode_sql("example", params)

        self.trace("SQL", sql.to_dict())
        self.assertIn("SESSION_ID", sql.query)
        self.assertIn("CUSTOMER_NUMBER", sql.query)
        self.assertIn("TEXT_REVIEW", sql.query)
        self.assertIn("d.AS_OF_DATE >= SYSDATE - 30", sql.query)
        self.assertIn("d.TEXT_REVIEW IS NOT NULL", sql.query)
        self.assertIn("FETCH FIRST 20 ROWS ONLY", sql.query)
        self.assertEqual(sql.binds["emotion"], "Kizgin")

    def test_non_data_mode_does_not_generate_sql(self):
        """SQL builder: greetings and detail turns are not data SQL."""
        self.assertIsNone(build_mode_sql("greeting", {}))
        self.assertIsNone(build_mode_sql("detail", {}))


if __name__ == "__main__":
    import unittest

    unittest.main()
