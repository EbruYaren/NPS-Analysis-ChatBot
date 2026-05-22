from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DETAIL_TABLE = "DM.FACT_SURVEYS_DETAIL"
DEFAULT_ANALYTICS_TABLE = "DDM.ANALYTIC_NPS_RESULTS"
DATE_COLUMN = "d.AS_OF_DATE"
SCORE_COLUMN = "d.NPS_SCORE"
TEXT_COLUMN = "d.TEXT_REVIEW"


@dataclass(frozen=True)
class SqlQuery:
    mode: str
    tables: dict[str, str]
    query: str
    binds: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_mode_sql(
    mode: str,
    params: dict[str, Any],
    table: str | None = None,
    detail_table: str | None = None,
    analytics_table: str | None = None,
) -> SqlQuery | None:
    """Build a parameterized Oracle SQL query for a router mode."""

    detail_table_name = _safe_table_name(
        detail_table
        or table
        or os.getenv("ORACLE_SURVEY_DETAIL_TABLE")
        or DEFAULT_DETAIL_TABLE
    )
    analytics_table_name = _safe_table_name(
        analytics_table
        or os.getenv("ORACLE_ANALYTIC_RESULTS_TABLE")
        or DEFAULT_ANALYTICS_TABLE
    )
    tables = {
        "detail": detail_table_name,
        "analytics": analytics_table_name,
    }
    normalized_mode = (mode or "").casefold()

    if normalized_mode == "summary":
        return _summary_sql(tables, params)
    if normalized_mode == "topic":
        return _topic_sql(tables, params)
    if normalized_mode == "example":
        return _example_sql(tables, params)
    return None


def _summary_sql(tables: dict[str, str], params: dict[str, Any]) -> SqlQuery:
    where_sql, binds = _where_clause(params)
    query = f"""SELECT
    COUNT(*) AS TOTAL_COMMENTS,
    COUNT(DISTINCT d.CUSTOMER_NUMBER) AS UNIQUE_CUSTOMERS,
    ROUND(AVG({SCORE_COLUMN}), 2) AS AVG_NPS,
    SUM(CASE WHEN {SCORE_COLUMN} <= 6 THEN 1 ELSE 0 END) AS DETRACTOR_COUNT,
    SUM(CASE WHEN {SCORE_COLUMN} BETWEEN 7 AND 8 THEN 1 ELSE 0 END) AS PASSIVE_COUNT,
    SUM(CASE WHEN {SCORE_COLUMN} >= 9 THEN 1 ELSE 0 END) AS PROMOTER_COUNT,
    ROUND(SUM(CASE WHEN {SCORE_COLUMN} >= 9 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0) * 100, 2) AS PROMOTER_PCT,
    ROUND(SUM(CASE WHEN {SCORE_COLUMN} <= 6 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0) * 100, 2) AS DETRACTOR_PCT
{_from_clause(tables)}
{where_sql}"""
    return SqlQuery("summary", tables, query, binds)


def _topic_sql(tables: dict[str, str], params: dict[str, Any]) -> SqlQuery:
    where_sql, binds = _where_clause(params)
    group_column = _topic_group_expression(params)
    order_column = "TOPIC" if params.get("primary_intent") == "trend_analysis" else "COMMENT_COUNT DESC"
    limit_clause = "" if params.get("primary_intent") == "trend_analysis" else "\nFETCH FIRST 10 ROWS ONLY"
    query = f"""SELECT
    {group_column} AS TOPIC,
    COUNT(*) AS COMMENT_COUNT,
    ROUND(AVG({SCORE_COLUMN}), 2) AS AVG_NPS,
    SUM(CASE WHEN {SCORE_COLUMN} <= 6 THEN 1 ELSE 0 END) AS DETRACTOR_COUNT,
    SUM(CASE WHEN {SCORE_COLUMN} BETWEEN 7 AND 8 THEN 1 ELSE 0 END) AS PASSIVE_COUNT,
    SUM(CASE WHEN {SCORE_COLUMN} >= 9 THEN 1 ELSE 0 END) AS PROMOTER_COUNT
{_from_clause(tables)}
{where_sql}
GROUP BY {group_column}
ORDER BY {order_column}{limit_clause}"""
    return SqlQuery("topic", tables, query, binds)


def _example_sql(tables: dict[str, str], params: dict[str, Any]) -> SqlQuery:
    where_sql, binds = _where_clause(params)
    where_sql = f"{where_sql} AND {TEXT_COLUMN} IS NOT NULL"
    limit = _safe_limit(params.get("limit"))
    query = f"""SELECT
    d.SESSION_ID,
    d.CUSTOMER_NUMBER,
    {DATE_COLUMN} AS AS_OF_DATE,
    {SCORE_COLUMN} AS NPS_SCORE,
    r.FIRST_MAIN_CATEGORY,
    r.FIRST_SUBCATEGORY,
    r.SECOND_MAIN_CATEGORY,
    r.SECOND_SUBCATEGORY,
    r.COMMENT_TYPE,
    r.EMOTION,
    {TEXT_COLUMN} AS TEXT_REVIEW
{_from_clause(tables)}
{where_sql}
ORDER BY {DATE_COLUMN} DESC
FETCH FIRST {limit} ROWS ONLY"""
    return SqlQuery("example", tables, query, binds)


def _from_clause(tables: dict[str, str]) -> str:
    return f"""FROM (
    SELECT *
    FROM (
        SELECT
            detail_rows.AS_OF_DATE,
            detail_rows.CUSTOMER_NUMBER,
            detail_rows.SESSION_ID,
            detail_rows.SURVEY_ID,
            detail_rows.SURVEYFLOW_ID,
            detail_rows.SURVEY_TITLE,
            detail_rows.SURVEY_NAME,
            detail_rows.SURVEY_TOPIC,
            detail_rows.SCORE AS NPS_SCORE,
            text_rows.TEXT_REVIEW,
            ROW_NUMBER() OVER (
                PARTITION BY detail_rows.SESSION_ID
                ORDER BY detail_rows.AS_OF_DATE DESC, detail_rows.LOAD_DATE DESC, detail_rows.QUESTION_ORDER
            ) AS rn
        FROM {tables["detail"]} detail_rows
        LEFT JOIN (
            SELECT
                SESSION_ID,
                TEXT_REVIEW,
                ROW_NUMBER() OVER (
                    PARTITION BY SESSION_ID
                    ORDER BY AS_OF_DATE DESC, LOAD_DATE DESC, QUESTION_ORDER DESC
                ) AS rn
            FROM {tables["detail"]}
            WHERE TEXT_REVIEW IS NOT NULL
        ) text_rows
            ON text_rows.SESSION_ID = detail_rows.SESSION_ID
           AND text_rows.rn = 1
        WHERE detail_rows.SCORE BETWEEN 0 AND 10
    )
    WHERE rn = 1
) d
LEFT JOIN (
    SELECT *
    FROM (
        SELECT
            analytic_rows.AS_OF_DATE,
            analytic_rows.SESSION_ID,
            analytic_rows.FIRST_MAIN_CATEGORY,
            analytic_rows.FIRST_SUBCATEGORY,
            analytic_rows.SECOND_MAIN_CATEGORY,
            analytic_rows.SECOND_SUBCATEGORY,
            analytic_rows.COMMENT_TYPE,
            analytic_rows.EMOTION,
            ROW_NUMBER() OVER (
                PARTITION BY analytic_rows.SESSION_ID
                ORDER BY analytic_rows.LOAD_DATE DESC, analytic_rows.AS_OF_DATE DESC
            ) AS rn
        FROM {tables["analytics"]} analytic_rows
    )
    WHERE rn = 1
) r
    ON r.SESSION_ID = d.SESSION_ID"""


def _where_clause(params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    conditions = ["1=1"]
    binds: dict[str, Any] = {}

    if params.get("date_start"):
        conditions.append(f"{DATE_COLUMN} >= TO_DATE(:date_start, 'YYYYMMDD')")
        binds["date_start"] = _oracle_date_bind(params["date_start"])
    if params.get("date_end"):
        conditions.append(f"{DATE_COLUMN} < TO_DATE(:date_end, 'YYYYMMDD') + 1")
        binds["date_end"] = _oracle_date_bind(params["date_end"])

    period_key = _period_key(params.get("period"))
    if not params.get("date_start") and not params.get("date_end"):
        if period_key == "weekly":
            conditions.append(f"{DATE_COLUMN} >= SYSDATE - 7")
        elif period_key == "monthly":
            conditions.append(f"{DATE_COLUMN} >= SYSDATE - 30")
        elif period_key == "daily":
            conditions.append(f"{DATE_COLUMN} >= SYSDATE - 1")

    _add_category_filter(conditions, binds, params.get("category"))
    _add_sentiment_filter(conditions, params.get("sentiment"))
    _add_text_filter(conditions, binds, "emotion", "r.EMOTION", params.get("emotion"))
    _add_text_filter(conditions, binds, "comment_type", "r.COMMENT_TYPE", params.get("comment_type"))

    if params.get("nps_min") is not None:
        conditions.append(f"{SCORE_COLUMN} >= :nps_min")
        binds["nps_min"] = int(params["nps_min"])
    if params.get("nps_max") is not None:
        conditions.append(f"{SCORE_COLUMN} <= :nps_max")
        binds["nps_max"] = int(params["nps_max"])

    if params.get("nps_min") is None and params.get("nps_max") is None:
        segment_condition = _segment_condition(params.get("segment"))
        if segment_condition:
            conditions.append(segment_condition)

    return "WHERE " + " AND ".join(conditions), binds


def _oracle_date_bind(value: Any) -> str:
    if hasattr(value, "strftime"):
        return value.strftime("%Y%m%d")
    return str(value).strip().replace("-", "")


def _add_text_filter(
    conditions: list[str],
    binds: dict[str, Any],
    bind_name: str,
    column: str,
    value: Any,
) -> None:
    if value:
        conditions.append(f"UPPER({column}) = UPPER(:{bind_name})")
        binds[bind_name] = str(value)


def _add_category_filter(conditions: list[str], binds: dict[str, Any], value: Any) -> None:
    if value:
        conditions.append(
            "("
            "UPPER(r.FIRST_MAIN_CATEGORY) = UPPER(:category) "
            "OR UPPER(r.SECOND_MAIN_CATEGORY) = UPPER(:category)"
            ")"
        )
        binds["category"] = str(value)


def _add_sentiment_filter(conditions: list[str], value: Any) -> None:
    if value == "positive":
        conditions.append(
            "("
            "UPPER(r.COMMENT_TYPE) = UPPER('Memnuniyet') "
            "OR UPPER(r.EMOTION) IN (UPPER('Mutlu'), UPPER('Umutlu'), UPPER('Minnettar'))"
            ")"
        )
    elif value == "negative":
        conditions.append(
            "("
            "UPPER(r.COMMENT_TYPE) = UPPER('Şikayet') "
            "OR UPPER(r.EMOTION) IN (UPPER('Mutsuz'), UPPER('Kızgın'), UPPER('Endişeli'))"
            ")"
        )
    elif value == "neutral":
        conditions.append(
            "("
            "UPPER(r.COMMENT_TYPE) = UPPER('Veri Yetersiz') "
            "OR UPPER(r.EMOTION) = UPPER('Veri Yetersiz')"
            ")"
        )


def _segment_condition(segment: Any) -> str | None:
    if segment == "Detractor":
        return f"{SCORE_COLUMN} <= 6"
    if segment == "Passive":
        return f"{SCORE_COLUMN} BETWEEN 7 AND 8"
    if segment == "Promoter":
        return f"{SCORE_COLUMN} >= 9"
    return None


def _topic_group_expression(params: dict[str, Any]) -> str:
    if params.get("primary_intent") == "trend_analysis":
        aggregation = params.get("aggregation_level") or "monthly"
        if aggregation == "daily":
            return "TRUNC(d.AS_OF_DATE)"
        if aggregation == "weekly":
            return "TRUNC(d.AS_OF_DATE, 'IW')"
        if aggregation == "quarterly":
            return "TRUNC(d.AS_OF_DATE, 'Q')"
        return "TRUNC(d.AS_OF_DATE, 'MM')"
    if not params.get("category"):
        return "r.FIRST_MAIN_CATEGORY"
    return (
        "CASE "
        "WHEN UPPER(r.FIRST_MAIN_CATEGORY) = UPPER(:category) THEN r.FIRST_SUBCATEGORY "
        "WHEN UPPER(r.SECOND_MAIN_CATEGORY) = UPPER(:category) THEN r.SECOND_SUBCATEGORY "
        "ELSE r.FIRST_SUBCATEGORY "
        "END"
    )


def _period_key(period: str | None) -> str | None:
    if not period:
        return None
    normalized = str(period).casefold()
    if "hafta" in normalized:
        return "weekly"
    if "ay" in normalized:
        return "monthly"
    if "gun" in normalized or "gün" in normalized:
        return "daily"
    return None


def _safe_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 5
    return max(1, min(limit, 20))


def _safe_table_name(table: str) -> str:
    raw = table.strip() or DEFAULT_DETAIL_TABLE
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.$")
    if not raw or any(ch not in allowed for ch in raw):
        raise ValueError(f"Unsafe Oracle table name: {table!r}")
    return raw
