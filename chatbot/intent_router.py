"""
Conversation router for the NPS analytics assistant.

The router is LLM-first. Rules are intentionally limited to:
- date expression normalization,
- category canonicalization,
- validation and slot completion checks.

The public RouterResult shape is kept compatible with engine.py.
"""

from __future__ import annotations

import calendar
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from enum import Enum, auto
from typing import Any, Literal

from config.constants import COMMENT_TYPES, EMOTIONS, MAIN_CATEGORIES
from config.llm_config import chat

logger = logging.getLogger("nps_chatbot.router")


class State(Enum):
    DIRECT = auto()
    DETAIL = auto()
    RESPONSE = auto()


MessageType = Literal["small_talk", "help", "out_of_scope", "analytics", "ambiguous"]
TargetMode = Literal["summary", "topic", "example", "none"]
RouterAction = Literal["answer", "ask_detail", "run_query"]

_VALID_INTENTS = {
    "count_metric",
    "average_score",
    "nps_score",
    "trend_analysis",
    "category_breakdown",
    "subcategory_breakdown",
    "comment_summary",
    "recommendation_extraction",
    "complaint_analysis",
    "sample_comments",
    "customer_lookup",
    "comparison_analysis",
    "root_cause_analysis",
    "sentiment_analysis",
}

_INTENT_TO_MODE = {
    "count_metric": "summary",
    "average_score": "summary",
    "nps_score": "summary",
    "comment_summary": "summary",
    "recommendation_extraction": "topic",
    "trend_analysis": "topic",
    "category_breakdown": "topic",
    "subcategory_breakdown": "topic",
    "complaint_analysis": "topic",
    "comparison_analysis": "topic",
    "root_cause_analysis": "topic",
    "sentiment_analysis": "topic",
    "sample_comments": "example",
    "customer_lookup": "example",
}


@dataclass
class StructuredQuery:
    intents: list[str] = field(default_factory=list)
    primary_intent: str | None = None
    metric: str | None = None
    analysis_type: str | None = None
    date_range: dict[str, Any] = field(default_factory=dict)
    filters: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    follow_up_questions: list[dict[str, Any]] = field(default_factory=list)
    ready_for_query: bool = False
    raw_slots: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterOutput:
    message_type: MessageType
    target_mode: TargetMode
    action: RouterAction
    confidence: float
    complete: bool
    slots: dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    requires_confirmation: bool = False
    assistant_message: str | None = None
    structured_query: StructuredQuery | None = None
    source: str = "llm"


@dataclass
class ConversationState:
    state: State = State.DIRECT
    detail_nonsense_count: int = 0
    pending_mode: str | None = None
    pending_params: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    last_structured_query: dict[str, Any] | None = None


@dataclass
class RouterResult:
    mode: str
    response: str | None
    params: dict
    needs_data: bool = False
    structured_query: dict | None = None


_CATEGORY_ALIASES = {
    "alisveris kredisi": "Alışveriş Kredisi",
    "atm": "ATM",
    "ihtiyac kredisi": "İhtiyaç Kredileri",
    "kredi": "İhtiyaç Kredileri",
    "mobil": "Mobil Bankacılık",
    "mobil uygulama": "Mobil Bankacılık",
    "mobil bankacilik": "Mobil Bankacılık",
    "sube": "Şube",
    "banka": "Banka",
    "borsa": "Borsa Market",
    "fon": "Fon Market",
    "getirfinans": "Getirfinans",
    "fx": "FX Market",
    "goruntulu bankacilik": "Görüntülü Bankacılık",
    "kart": "Kartlar",
    "kartlar": "Kartlar",
    "kiraz": "Kiraz (Vadeli Hesap)",
    "hizli para": "Hızlı Para (KMH)",
    "kmh": "Hızlı Para (KMH)",
    "kripto": "Kripto Market",
    "kurumsal": "Kurumsal Bankacılık",
    "kampanya": "Kampanyalar",
    "kampanyalar": "Kampanyalar",
    "cagri merkezi": "Çağrı Merkezi",
}

_COMMENT_TYPE_ALIASES = {
    "sikayet": "Şikayet",
    "sikayetler": "Şikayet",
    "memnuniyet": "Memnuniyet",
    "memnun": "Memnuniyet",
    "talep": "Talep/Öneri",
    "oneri": "Talep/Öneri",
    "talep oneri": "Talep/Öneri",
}

_EMOTION_ALIASES = {
    "mutsuz": "Mutsuz",
    "kizgin": "Kızgın",
    "sinirli": "Kızgın",
    "endisel": "Endişeli",
    "endiseli": "Endişeli",
    "mutlu": "Mutlu",
    "umutlu": "Umutlu",
    "minnettar": "Minnettar",
}

_SENTIMENT_ALIASES = {
    "pozitif": "positive",
    "olumlu": "positive",
    "memnun": "positive",
    "memnuniyet": "positive",
    "mutlu": "positive",
    "umutlu": "positive",
    "minnettar": "positive",
    "positive": "positive",
    "negatif": "negative",
    "olumsuz": "negative",
    "sikayet": "negative",
    "sikayetler": "negative",
    "mutsuz": "negative",
    "kizgin": "negative",
    "sinirli": "negative",
    "endise": "negative",
    "endiseli": "negative",
    "negative": "negative",
    "notr": "neutral",
    "neutral": "neutral",
}

_AGGREGATION_ALIASES = {
    "gunluk": "daily",
    "günlük": "daily",
    "daily": "daily",
    "haftalik": "weekly",
    "haftalık": "weekly",
    "weekly": "weekly",
    "aylik": "monthly",
    "aylık": "monthly",
    "monthly": "monthly",
    "ceyreklik": "quarterly",
    "çeyreklik": "quarterly",
    "quarterly": "quarterly",
}

_OUTPUT_TYPE_ALIASES = {
    "ozet": "summary",
    "özet": "summary",
    "summary": "summary",
    "tablo": "table",
    "table": "table",
    "grafik": "chart",
    "chart": "chart",
    "liste": "list",
    "list": "list",
    "ornekler": "examples",
    "örnekler": "examples",
    "examples": "examples",
}

_COUNT_SUBJECT_ALIASES = {
    "yorum": "comment",
    "comment": "comment",
    "musteri": "unique_customer",
    "müşteri": "unique_customer",
    "kisi": "unique_customer",
    "kişi": "unique_customer",
    "customer": "unique_customer",
    "unique_customer": "unique_customer",
}

_CONTEXT_METADATA_KEYS = {"primary_intent", "intents"}
_MEANINGFUL_FOLLOWUP_SLOT_KEYS = {
    "date_expression",
    "category",
    "subcategory",
    "segment",
    "nps_min",
    "nps_max",
    "emotion",
    "comment_type",
    "sentiment",
    "aggregation_level",
    "score_buckets",
    "count_subject",
    "comparison_period",
    "output_type",
    "limit",
    "sample_size",
    "customer_id",
}

_MONTHS = {
    "ocak": 1,
    "subat": 2,
    "mart": 3,
    "nisan": 4,
    "mayis": 5,
    "haziran": 6,
    "temmuz": 7,
    "agustos": 8,
    "eylul": 9,
    "ekim": 10,
    "kasim": 11,
    "aralik": 12,
}

_SYSTEM_PROMPT = """\
Sen bir banka NPS conversational analytics router'isin.
Kullanici mesajini anlamlandir ve SADECE JSON dondur.

Mesaj tipleri:
- small_talk: selamlama, sohbet
- help: kullanici ne sorabilecegini veya yardim ister
- out_of_scope: NPS/banka musteri geri bildirimi analitigi disi
- analytics: NPS yorumlari, skor, trend, kategori, segment, duygu, ornek yorum, kok neden analizi
- ambiguous: anlamli ama karar vermek icin guven dusuk

Target mode degerleri:
- summary: skor/ozet/NPS dagilimi/segment ozeti gibi sayisal veya genel ozet istekleri
- topic: kategori, konu, trend, kirilim, kok neden, issue veya insight analizi
- example: musteri yorumu ornekleri veya belirli yorum/musteri bulma istekleri
- none: analytics disi mesajlar veya kullanicinin hangi analizi istedigi net degilse

Primary intent degerleri:
- count_metric: kac yorum/kac musteri/toplam sayi
- average_score: ortalama puan/skor
- nps_score: NPS skoru veya NPS genel metrigi
- trend_analysis: zaman trendi, gun/hafta/ay kirilimi
- category_breakdown: ana kategori kirilimi, one cikan kategoriler
- subcategory_breakdown: alt kategori kirilimi
- comment_summary: yorum ozeti, musteriler ne demis
- recommendation_extraction: onerileri veya iyilestirme alanlarini cikar
- complaint_analysis: sikayet analizi
- sample_comments: ornek yorum listele/goster
- customer_lookup: belirli musteri veya session yorumu
- comparison_analysis: iki donemi veya iki segmenti karsilastir
- root_cause_analysis: kok neden/sebep analizi
- sentiment_analysis: pozitif/negatif/notr duygu analizi

Slotlari dogal dilden cikar. Kelime listesine bagli kalma; anlami yorumla.
Eksik slotlari kod tarafi belirleyecek; sen sadece kullanicinin soyledigi bilgileri slots alanina yaz.
Tarih ifadesini normalize etme; ham ifadeyi date_expression alanina yaz.
Kategori adini kullanicinin dedigi haliyle yaz, canonical yapmak kod tarafinda yapilacak.
Pozitif/olumlu/memnuniyet ifadelerini sentiment=positive; negatif/olumsuz/sikayet ifadelerini sentiment=negative yaz.
Trend sorularinda aggregation_level alanini daily/weekly/monthly/quarterly olarak yaz.
"kac kisi/kac musteri" sorularinda count_subject=unique_customer; "kac yorum" sorularinda count_subject=comment yaz.
Emin degilsen confidence dusuk tut.

assistant_message alanina veri sorgusu gerektirmeyen cevaplarda veya takip sorusu gerekiyorsa
mutlaka kisa, dogal ve sohbet hissi veren Turkce cevap/takip sorusu yaz.
Sorgu calismaya hazirsa assistant_message null olabilir.
Analytics mesajlarda target_mode sadece summary/topic/example olabilir.
Kullanici "NPS ile ilgili soru soracagim" gibi hazirlik cumlesi yazarsa target_mode none olsun.
Summary ve topic icin tarih yoksa date_expression eksik say.
Example icin kategori, segment, NPS araligi, duygu, sentiment, yorum tipi veya customer_id filtrelerinden en az biri yoksa filter eksik say.
Conversation context verildiyse onceki target_mode ve slotlari dikkate al.
Kullanici "subattan da getir", "aynisini mart icin", "bundan 5 tane daha" gibi takip mesaji yazarsa
onceki query'deki eksik birakilan mode/filtreleri koru, sadece kullanicinin degistirdigi slotlari yenile.

JSON semasi:
{
  "message_type": "small_talk|help|out_of_scope|analytics|ambiguous",
  "target_mode": "summary|topic|example|none",
  "primary_intent": "count_metric|average_score|nps_score|trend_analysis|category_breakdown|subcategory_breakdown|comment_summary|recommendation_extraction|complaint_analysis|sample_comments|customer_lookup|comparison_analysis|root_cause_analysis|sentiment_analysis|null",
  "intents": [],
  "confidence": 0.0,
  "slots": {
    "date_expression": null,
    "metric": null,
    "category": null,
    "subcategory": null,
    "sentiment": null,
    "segment": null,
    "nps_min": null,
    "nps_max": null,
    "emotion": null,
    "comment_type": null,
    "aggregation_level": null,
    "score_buckets": null,
    "count_subject": null,
    "comparison_period": null,
    "output_type": null,
    "limit": null,
    "sample_size": null,
    "customer_id": null
  },
  "requires_confirmation": false,
  "assistant_message": null
}
"""


# Normalization helpers make Turkish/ascii/mojibake variants comparable without touching source data.
def _repair_mojibake(text: str) -> str:
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _normalize(text: str) -> str:
    text = _repair_mojibake(text).casefold()
    text = text.replace("i̇", "i")
    replacements = str.maketrans({
        "ç": "c", "ğ": "g", "ı": "i",
        "ö": "o", "ş": "s", "ü": "u",
    })
    text = text.translate(replacements)
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )


def _clean_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("LLM response did not contain JSON")
    return json.loads(match.group())


def _enrich_with_text_hints(data: dict, text: str) -> dict:
    """Fill obvious Faz1-style slots deterministically before validation."""
    enriched = data.copy()
    slots = (enriched.get("slots") or {}).copy()
    norm = _normalize(text)
    detected = False

    date_expr = _extract_date_expression(text)
    if date_expr and not slots.get("date_expression"):
        slots["date_expression"] = date_expr
        detected = True

    sentiment = _detect_by_alias(norm, _SENTIMENT_ALIASES)
    if sentiment and not slots.get("sentiment"):
        slots["sentiment"] = sentiment
        detected = True

    aggregation = _detect_by_alias(norm, _AGGREGATION_ALIASES)
    if aggregation and not slots.get("aggregation_level"):
        slots["aggregation_level"] = aggregation
        detected = True

    output_type = _detect_by_alias(norm, _OUTPUT_TYPE_ALIASES)
    if output_type and not slots.get("output_type"):
        slots["output_type"] = output_type
        detected = True

    if re.search(r"\bkac\s+(kisi|musteri)\b", norm):
        slots["count_subject"] = "unique_customer"
        detected = True
    elif re.search(r"\bkac\s+(yorum|adet|tane|kayit)\b", norm) and not slots.get("count_subject"):
        slots["count_subject"] = "comment"
        detected = True

    ranges = [
        {"min_score": int(lo), "max_score": int(hi)}
        for lo, hi in re.findall(r"(?<!\d)(10|[0-9])\s*[-/]\s*(10|[0-9])(?=\D|$)", norm)
        if int(lo) <= int(hi)
    ]
    if len(ranges) > 1 and not slots.get("score_buckets"):
        slots["score_buckets"] = ranges
        detected = True
    elif len(ranges) == 1 and slots.get("nps_min") is None and slots.get("nps_max") is None:
        slots["nps_min"] = ranges[0]["min_score"]
        slots["nps_max"] = ranges[0]["max_score"]
        detected = True

    exact_score = re.search(r"(?<!\d)(10|[0-9])\s*(puan|skor|veren|vermis|vermiş)", norm)
    if exact_score and slots.get("nps_min") is None and slots.get("nps_max") is None:
        score = int(exact_score.group(1))
        slots["nps_min"] = score
        slots["nps_max"] = score
        detected = True

    limit = _extract_limit(norm)
    if limit and not slots.get("limit"):
        slots["limit"] = limit
        slots["sample_size"] = limit
        detected = True

    if not slots.get("comment_type"):
        comment_type = _comment_type_from_text(norm)
        if comment_type:
            slots["comment_type"] = comment_type
            detected = True

    inferred_intent = _infer_primary_intent(norm)
    if inferred_intent and not enriched.get("primary_intent"):
        enriched["primary_intent"] = inferred_intent
        detected = True
    if inferred_intent and not enriched.get("intents"):
        enriched["intents"] = [inferred_intent]

    inferred_mode = _mode_from_intent(enriched.get("primary_intent"), enriched.get("target_mode") or "none")
    if inferred_mode in {"summary", "topic", "example"} and (enriched.get("target_mode") in {None, "none"}):
        enriched["target_mode"] = inferred_mode
        detected = True

    if detected and enriched.get("message_type") in {None, "ambiguous"}:
        enriched["message_type"] = "analytics"
        enriched["confidence"] = max(float(enriched.get("confidence") or 0.0), 0.65)
        enriched["assistant_message"] = None

    enriched["slots"] = slots
    return enriched


def _detect_by_alias(norm_text: str, aliases: dict[str, str]) -> str | None:
    for alias, value in aliases.items():
        if alias in norm_text:
            return value
    return None


def _has_word(norm_text: str, term: str) -> bool:
    pattern = r"(?<![a-z0-9_])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![a-z0-9_])"
    return bool(re.search(pattern, norm_text))


def _has_stem(norm_text: str, stem: str) -> bool:
    pattern = r"(?<![a-z0-9_])" + re.escape(stem) + r"[a-z0-9_]*(?![a-z0-9_])"
    return bool(re.search(pattern, norm_text))


def _extract_date_expression(text: str) -> str | None:
    norm = _normalize(text)
    month_pattern = _month_token_pattern()

    relative = re.search(r"\bson\s+(\d+)\s*(gun|hafta|ay|yil)[a-z0-9_]*\b", norm)
    if relative:
        return f"son {relative.group(1)} {relative.group(2)}"

    named_relative = re.search(r"\b(bu|gecen|gecmis)\s+(gun|hafta|ay|yil)[a-z0-9_]*\b", norm)
    if named_relative:
        return f"{named_relative.group(1)} {named_relative.group(2)}"

    patterns = [
        rf"\b{month_pattern}\s+\d{{4}}\b",
        rf"\b\d{{4}}\s+{month_pattern}\b",
        r"\b(bugun|dun)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, norm)
        if match:
            return match.group(0)
    return None


def _extract_limit(norm_text: str) -> int | None:
    match = re.search(r"\b(\d{1,3})\s+(ornek|yorum|adet|tane)\b", norm_text)
    if not match:
        return None
    try:
        return max(1, min(int(match.group(1)), 20))
    except ValueError:
        return None


def _comment_type_from_text(norm_text: str) -> str | None:
    if _has_word(norm_text, "sikayet") or _has_word(norm_text, "sikayetler"):
        return "Şikayet"
    if _has_word(norm_text, "memnun") or _has_word(norm_text, "memnuniyet"):
        return "Memnuniyet"
    if _has_word(norm_text, "oneri") or _has_word(norm_text, "talep"):
        return "Talep/Öneri"
    return None


def _infer_primary_intent(norm_text: str) -> str | None:
    if re.search(r"\bkac\s+(yorum|adet|tane|kisi|musteri|kayit)\b", norm_text):
        return "count_metric"
    if _has_word(norm_text, "ornek") and (_has_word(norm_text, "yorum") or _has_word(norm_text, "yorumlar")):
        return "sample_comments"
    if _has_word(norm_text, "musteri") and (_has_word(norm_text, "id") or re.search(r"\b\d{3,}\b", norm_text)):
        return "customer_lookup"
    if any(_has_word(norm_text, term) for term in ["trend", "seyir", "artti", "azaldi"]):
        return "trend_analysis"
    if _has_word(norm_text, "alt kategori") or _has_word(norm_text, "subcategory"):
        return "subcategory_breakdown"
    if (
        _has_stem(norm_text, "kategori")
        or re.search(r"(?<![a-z0-9_])one\s+cik[a-z0-9_]*", norm_text)
        or _has_word(norm_text, "hangi konu")
    ):
        return "category_breakdown"
    if _has_word(norm_text, "karsilastir") or _has_word(norm_text, "kiyasla") or " vs " in norm_text:
        return "comparison_analysis"
    if any(_has_word(norm_text, term) for term in ["kok neden", "sebebi", "neden"]):
        return "root_cause_analysis"
    if _has_word(norm_text, "sikayet analizi"):
        return "complaint_analysis"
    if _has_word(norm_text, "duygu") or _has_word(norm_text, "sentiment"):
        return "sentiment_analysis"
    if (
        _has_word(norm_text, "ozet")
        or _has_word(norm_text, "yorum")
        or _has_word(norm_text, "yorumlar")
        or _has_word(norm_text, "ne demis")
    ):
        return "comment_summary"
    return None


def _llm_extract(text: str, conversation_context: dict[str, Any] | None = None) -> dict:
    logger.info("[classifier] llm request chars=%s", len(text))
    user_content = {
        "current_user_message": text,
        "conversation_context": conversation_context or {},
    }
    raw = chat(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)},
        ],
        temperature=0.0,
        max_tokens=700,
    )
    logger.info("[classifier] llm raw=%s", raw[:1500])
    data = _clean_json(raw)
    data["_source"] = "llm"
    return data


# Canonicalizers are the deterministic guardrail after the LLM extracts raw slots.
def _canonical_category(value: Any) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    norm = _normalize(raw)
    for category in MAIN_CATEGORIES:
        if norm == _normalize(category):
            return category
    for alias, category in _CATEGORY_ALIASES.items():
        if norm == alias or alias in norm:
            return category
    return None


def _canonical_comment_type(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for item in COMMENT_TYPES:
        if norm == _normalize(item):
            return item
    for alias, item in _COMMENT_TYPE_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_emotion(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for item in EMOTIONS:
        if norm == _normalize(item):
            return item
    for alias, item in _EMOTION_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_sentiment(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for alias, item in _SENTIMENT_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_aggregation_level(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for alias, item in _AGGREGATION_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_output_type(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for alias, item in _OUTPUT_TYPE_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_count_subject(value: Any) -> str | None:
    if not value:
        return None
    norm = _normalize(str(value))
    for alias, item in _COUNT_SUBJECT_ALIASES.items():
        if alias in norm:
            return item
    return None


def _canonical_intents(data: dict[str, Any], target_mode: str) -> tuple[list[str], str | None]:
    raw_intents = data.get("intents")
    if not raw_intents:
        raw_intents = []
    if isinstance(raw_intents, str):
        raw_intents = [raw_intents]

    primary = data.get("primary_intent") or data.get("intent")
    if primary:
        raw_intents = [primary, *raw_intents]

    intents = []
    for item in raw_intents:
        if not item:
            continue
        norm = _normalize(str(item)).replace(" ", "_")
        if norm in _VALID_INTENTS and norm not in intents:
            intents.append(norm)

    if not intents and target_mode in {"summary", "topic", "example"}:
        fallback = {
            "summary": "comment_summary",
            "topic": "category_breakdown",
            "example": "sample_comments",
        }[target_mode]
        intents.append(fallback)

    return intents, intents[0] if intents else None


def _mode_from_intent(primary_intent: str | None, current_mode: str) -> str:
    if current_mode in {"summary", "topic", "example"}:
        return current_mode
    if primary_intent in _INTENT_TO_MODE:
        return _INTENT_TO_MODE[primary_intent]
    return current_mode


def _normalize_score_buckets(value: Any) -> list[dict[str, int]] | None:
    if not value:
        return None
    buckets = []
    if isinstance(value, list):
        items = value
    else:
        items = [value]
    for item in items:
        if isinstance(item, dict):
            lo = item.get("min_score", item.get("min", item.get("nps_min")))
            hi = item.get("max_score", item.get("max", item.get("nps_max")))
        else:
            match = re.search(r"(10|[0-9])\s*[-/]\s*(10|[0-9])", str(item))
            if not match:
                continue
            lo, hi = match.group(1), match.group(2)
        try:
            lo_i, hi_i = int(lo), int(hi)
        except (TypeError, ValueError):
            continue
        if 0 <= lo_i <= hi_i <= 10:
            buckets.append({"min_score": lo_i, "max_score": hi_i})
    return buckets or None


def _segment_from_slots(slots: dict[str, Any]) -> tuple[str | None, int | None, int | None]:
    segment = slots.get("segment")
    nps_min = slots.get("nps_min")
    nps_max = slots.get("nps_max")

    if isinstance(segment, str):
        norm = _normalize(segment)
        if "detractor" in norm or "0-6" in norm:
            return "Detractor", 0, 6
        if "passive" in norm or "pasif" in norm or "7-8" in norm:
            return "Passive", 7, 8
        if "promoter" in norm or "9-10" in norm:
            return "Promoter", 9, 10

    if nps_min is not None and nps_max is not None:
        try:
            lo, hi = int(nps_min), int(nps_max)
            if lo == 0 and hi == 6:
                return "Detractor", lo, hi
            if lo == 7 and hi == 8:
                return "Passive", lo, hi
            if lo == 9 and hi == 10:
                return "Promoter", lo, hi
            return None, lo, hi
        except (TypeError, ValueError):
            pass

    return None, None, None


def _add_months(base: date, months: int) -> date:
    month = base.month - 1 + months
    year = base.year + month // 12
    month = month % 12 + 1
    day = min(base.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _date_range(start: date, end: date, grain: str, raw: str) -> dict[str, str]:
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "grain": grain,
        "raw": raw,
    }


def _month_range(year: int, month: int, raw: str) -> dict[str, str]:
    start = date(year, month, 1)
    end = date(year, month, calendar.monthrange(year, month)[1])
    return _date_range(start, end, "month", raw)


def _month_token_pattern() -> str:
    suffix = r"(?:\s+ayi|\s+ayina|\s+ayinda|\s+ayinin|tan|ten|dan|den|ta|te|da|de)?"
    return rf"({'|'.join(_MONTHS.keys())}){suffix}"


def _contains_month_name(text: Any) -> bool:
    if not text:
        return False
    return re.search(rf"\b{_month_token_pattern()}\b", _normalize(str(text))) is not None


# Date parsing stays code-side so relative ranges and month/year rules are testable.
def _normalize_date_expression(raw_value: Any, today: date | None = None) -> tuple[dict[str, str], str | None]:
    if not raw_value:
        return {}, None

    today = today or date.today()
    raw = str(raw_value).strip()
    norm = _normalize(raw)
    month_pattern = _month_token_pattern()

    month_year = re.search(rf"\b{month_pattern}\s+(\d{{4}})\b", norm)
    if month_year:
        month = _MONTHS[month_year.group(1)]
        year = int(month_year.group(2))
        return _month_range(year, month, raw), "aylık"

    year_month = re.search(rf"\b(\d{{4}})\s+{month_pattern}\b", norm)
    if year_month:
        year = int(year_month.group(1))
        month = _MONTHS[year_month.group(2)]
        return _month_range(year, month, raw), "aylık"

    if re.search(r"\bbugun\b", norm):
        return _date_range(today, today, "day", raw), "günlük"
    if re.search(r"\bdun\b", norm):
        d = today - timedelta(days=1)
        return _date_range(d, d, "day", raw), "günlük"

    m = re.search(r"son\s+(\d+)\s*(gun|hafta|ay|yil)", norm)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit == "gun":
            start = today - timedelta(days=amount)
            return _date_range(start, today, "day", raw), "günlük"
        if unit == "hafta":
            start = today - timedelta(weeks=amount)
            return _date_range(start, today, "week", raw), "haftalık"
        if unit == "ay":
            start = _add_months(today, -amount)
            return _date_range(start, today, "month", raw), "aylık"
        if unit == "yil":
            start = _add_months(today, -12 * amount)
            return _date_range(start, today, "year", raw), None

    if "bu hafta" in norm or "haftalik" in norm:
        start = today - timedelta(days=today.weekday())
        return _date_range(start, today, "week", raw), "haftalık"
    if "gecen hafta" in norm or "gecmis hafta" in norm:
        this_week = today - timedelta(days=today.weekday())
        start = this_week - timedelta(days=7)
        end = this_week - timedelta(days=1)
        return _date_range(start, end, "week", raw), "haftalık"
    if "bu ay" in norm or "aylik" in norm:
        start = today.replace(day=1)
        return _date_range(start, today, "month", raw), "aylık"
    if "gecen ay" in norm or "gecmis ay" in norm:
        first_this_month = today.replace(day=1)
        end = first_this_month - timedelta(days=1)
        start = end.replace(day=1)
        return _date_range(start, end, "month", raw), "aylık"
    if "bu yil" in norm:
        start = today.replace(month=1, day=1)
        return _date_range(start, today, "year", raw), None
    if "gecen yil" in norm or "gecmis yil" in norm or "gectigimiz yil" in norm:
        start = date(today.year - 1, 1, 1)
        end = date(today.year - 1, 12, 31)
        return _date_range(start, end, "year", raw), None

    return {}, None


def _build_structured_query(
    target_mode: str,
    slots: dict[str, Any],
    date_range: dict[str, str],
    intents: list[str] | None = None,
    primary_intent: str | None = None,
) -> StructuredQuery:
    intents = intents or []
    primary_intent = primary_intent or (intents[0] if intents else None)
    segment, nps_min, nps_max = _segment_from_slots(slots)
    category = _canonical_category(slots.get("category"))
    comment_type = _canonical_comment_type(slots.get("comment_type"))
    emotion = _canonical_emotion(slots.get("emotion"))
    sentiment = _canonical_sentiment(slots.get("sentiment"))
    aggregation_level = _canonical_aggregation_level(slots.get("aggregation_level"))
    output_type = _canonical_output_type(slots.get("output_type"))
    count_subject = _canonical_count_subject(slots.get("count_subject"))
    score_buckets = _normalize_score_buckets(slots.get("score_buckets"))

    filters = {
        "nps_segment": segment,
        "nps_min": nps_min,
        "nps_max": nps_max,
        "score_buckets": score_buckets,
        "category": category,
        "subcategory": slots.get("subcategory"),
        "sentiment": sentiment,
        "emotion": emotion,
        "comment_type": comment_type,
        "customer_id": slots.get("customer_id"),
    }

    if not output_type:
        output_type = "examples" if target_mode == "example" else "summary"

    return StructuredQuery(
        intents=intents.copy(),
        primary_intent=primary_intent,
        metric=slots.get("metric") or "nps_score",
        analysis_type=target_mode,
        date_range=date_range,
        filters=filters,
        output={
            "format": output_type,
            "limit": slots.get("limit"),
            "aggregation_level": aggregation_level,
            "count_subject": count_subject,
            "comparison_period": slots.get("comparison_period"),
        },
        raw_slots=slots.copy(),
    )


def _params_from_query(query: StructuredQuery) -> dict:
    params = {}
    date_range = query.date_range or {}
    filters = query.filters or {}
    output = query.output or {}

    if date_range.get("grain") == "day":
        params["period"] = "günlük"
    elif date_range.get("grain") == "week":
        params["period"] = "haftalık"
    elif date_range.get("grain") == "month":
        params["period"] = "aylık"

    if date_range.get("start"):
        params["date_start"] = date_range["start"]
    if date_range.get("end"):
        params["date_end"] = date_range["end"]
    if date_range.get("raw"):
        params["date_label"] = date_range["raw"]

    if filters.get("category"):
        params["category"] = filters["category"]
    if filters.get("nps_segment"):
        params["segment"] = filters["nps_segment"]
    if filters.get("sentiment"):
        params["sentiment"] = filters["sentiment"]
    if filters.get("emotion"):
        params["emotion"] = filters["emotion"]
    if filters.get("comment_type"):
        params["comment_type"] = filters["comment_type"]
    if filters.get("score_buckets"):
        params["score_buckets"] = filters["score_buckets"]
    if filters.get("nps_min") is not None:
        params["nps_min"] = filters["nps_min"]
    if filters.get("nps_max") is not None:
        params["nps_max"] = filters["nps_max"]
    if output.get("limit"):
        params["limit"] = output["limit"]
    if output.get("aggregation_level"):
        params["aggregation_level"] = output["aggregation_level"]
    if output.get("count_subject"):
        params["count_subject"] = output["count_subject"]
    if output.get("comparison_period"):
        params["comparison_period"] = output["comparison_period"]
    if query.primary_intent:
        params["primary_intent"] = query.primary_intent
    if query.intents:
        params["intents"] = query.intents.copy()

    return params


def _has_meaningful_followup_slot(slots: dict[str, Any]) -> bool:
    for key in _MEANINGFUL_FOLLOWUP_SLOT_KEYS:
        value = slots.get(key)
        if value not in (None, "", [], {}):
            return True
    return False


# Validate and enrich the LLM JSON: normalize slots, find missing info, and build mode-ready params.
def _validate_and_complete(data: dict) -> RouterOutput:
    message_type = data.get("message_type") or "ambiguous"
    target_mode = data.get("target_mode") or "none"
    slots = (data.get("slots") or {}).copy()
    missing_slots: list[str] = []
    confidence = float(data.get("confidence") or 0.0)

    if message_type not in {"small_talk", "help", "out_of_scope", "analytics", "ambiguous"}:
        message_type = "ambiguous"
    if target_mode not in {"summary", "topic", "example", "none"}:
        target_mode = "none"

    intents, primary_intent = _canonical_intents(data, target_mode)
    target_mode = _mode_from_intent(primary_intent, target_mode)

    date_range, period = _normalize_date_expression(slots.get("date_expression"))
    if period:
        slots["period"] = period

    canonical_category = _canonical_category(slots.get("category"))
    if slots.get("category") and not canonical_category:
        missing_slots.append("category")
    if canonical_category:
        slots["category"] = canonical_category

    comment_type = _canonical_comment_type(slots.get("comment_type"))
    if comment_type:
        slots["comment_type"] = comment_type
    emotion = _canonical_emotion(slots.get("emotion"))
    if emotion:
        slots["emotion"] = emotion

    sentiment = _canonical_sentiment(slots.get("sentiment"))
    if sentiment:
        slots["sentiment"] = sentiment
    aggregation_level = _canonical_aggregation_level(slots.get("aggregation_level"))
    if aggregation_level:
        slots["aggregation_level"] = aggregation_level
    output_type = _canonical_output_type(slots.get("output_type"))
    if output_type:
        slots["output_type"] = output_type
    count_subject = _canonical_count_subject(slots.get("count_subject"))
    if count_subject:
        slots["count_subject"] = count_subject
    score_buckets = _normalize_score_buckets(slots.get("score_buckets"))
    if score_buckets:
        slots["score_buckets"] = score_buckets
    if slots.get("sample_size") and not slots.get("limit"):
        slots["limit"] = slots["sample_size"]

    query = None
    complete = message_type in {"small_talk", "help", "out_of_scope", "ambiguous"}
    if message_type != "analytics":
        target_mode = "none"

    if message_type == "analytics":
        query = _build_structured_query(target_mode, slots, date_range, intents, primary_intent)
        if target_mode == "none" or confidence < 0.45:
            missing_slots.append("target_mode")
        if target_mode in {"summary", "topic", "example"} and not date_range:
            if _contains_month_name(slots.get("date_expression")):
                missing_slots.append("date_year")
            else:
                missing_slots.append("date_range")
        if target_mode == "example" and not any([
            query.filters.get("category"),
            query.filters.get("nps_segment"),
            query.filters.get("emotion"),
            query.filters.get("sentiment"),
            query.filters.get("comment_type"),
            query.filters.get("customer_id"),
        ]):
            missing_slots.append("filter")
        if primary_intent == "customer_lookup" and not query.filters.get("customer_id"):
            missing_slots.append("customer_id")
        if primary_intent == "trend_analysis" and not query.output.get("aggregation_level"):
            query.output["aggregation_level"] = "monthly"
        complete = not missing_slots
        query.follow_up_questions = [
            {"slot": slot, "reason": "required_slot_missing"}
            for slot in missing_slots
        ]
        query.ready_for_query = complete

    missing_aliases = {
        "date": "date_range",
        "date_expression": "date_range",
        "period": "date_range",
        "year": "date_year",
        "target": "target_mode",
        "mode": "target_mode",
    }
    missing_slots = [missing_aliases.get(slot, slot) for slot in missing_slots]
    missing_slots = list(dict.fromkeys(missing_slots))
    if message_type == "analytics":
        action = "run_query" if complete else "ask_detail"
    else:
        action = "answer"

    return RouterOutput(
        message_type=message_type,
        target_mode=target_mode,
        action=action,
        confidence=confidence,
        complete=complete,
        slots=slots,
        missing_slots=missing_slots,
        requires_confirmation=bool(data.get("requires_confirmation")),
        assistant_message=data.get("assistant_message"),
        structured_query=query,
        source=data.get("_source", "llm"),
    )


def _assistant_reply(output: RouterOutput, situation: str, context: dict[str, Any] | None = None) -> str:
    """Prefer the router LLM's own wording; ask it once more only when code found a missing detail."""
    if output.assistant_message:
        return output.assistant_message

    fallback = {
        "ask_detail": "Sorguyu tamamlamak icin biraz daha detay verir misiniz?",
        "confirm": "Bu sorguyu calistirmadan once onaylar misiniz?",
        "out_of_scope": "NPS yorumlari, skorlar, trendler veya ornek musteri yorumlari hakkinda yardimci olabilirim.",
        "detail_retry": "Sorguyu tamamlamak icin tarih, kategori veya filtre bilgisini biraz daha net yazar misiniz?",
        "detail_cancel": "Bu akisi kapatiyorum; yeni bir NPS sorusu sorabilirsiniz.",
    }.get(situation, "Size NPS yorumlari ve musteri geri bildirimleri konusunda yardimci olabilirim.")

    if output.source != "llm":
        return fallback

    try:
        return chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Sen bir banka NPS chatbot'usun. Kullaniciya tek veya iki cumlelik, "
                        "dogal, Turkce ve yardimci bir cevap yaz. JSON yazma."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "situation": situation,
                            "target_mode": output.target_mode,
                            "missing_slots": output.missing_slots,
                            "known_slots": output.slots,
                            "conversation_context": context or {},
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=140,
        )
    except Exception as e:
        logger.warning("[assistant_reply] llm error=%s", e)
        return fallback


class IntentRouter:
    """Small state machine: understand message -> complete slots -> return a mode dispatch result."""

    def __init__(self):
        self.conv = ConversationState()
        self.last_debug_json: dict[str, Any] | None = None

    def process(self, user_message: str) -> RouterResult:
        text = user_message.strip()
        start_state = self.conv.state.name
        logger.info("[router.input] state=%s text=%r", self.conv.state.name, text)
        self.last_debug_json = None

        if self.conv.state == State.DIRECT:
            output = self._prepare_output(self._understand(text))
            result = self._handle_output(output)
        elif self.conv.state == State.DETAIL:
            result = self._handle_detail(text)
        else:
            self._go_direct("unexpected_response_state")
            output = self._prepare_output(self._understand(text))
            result = self._handle_output(output)

        self.last_debug_json = self._debug_json(result, start_state)
        return result

    def reset(self):
        old_state = self.conv.state
        self.conv = ConversationState()
        self.last_debug_json = None
        logger.info("[router.transition] %s -> %s reason=reset", old_state.name, self.conv.state.name)

    @property
    def current_state(self) -> State:
        return self.conv.state

    def _handle_detail(self, text: str) -> RouterResult:
        if self.conv.last_structured_query and self.conv.pending_mode:
            command = _normalize(text)
            if command in {"evet", "onay", "onayla", "tamam", "calistir", "baslat", "olur"}:
                old_state = self.conv.state
                self.conv.state = State.RESPONSE
                self._log_transition(old_state, self.conv.state, "confirmation_accepted")
                logger.info(
                    "[router.ready] mode=%s structured_query=%s params=%s",
                    self.conv.pending_mode,
                    self.conv.last_structured_query,
                    self.conv.pending_params,
                )
                return RouterResult(
                    mode=self.conv.pending_mode,
                    response=None,
                    params=self.conv.pending_params.copy(),
                    needs_data=True,
                    structured_query=self.conv.last_structured_query,
                )
            if command in {"hayir", "iptal", "vazgec", "dur", "calistirma"}:
                self._go_direct("confirmation_rejected")
                return RouterResult("cancelled", None, {})

        output = self._understand(text)
        output = self._prepare_output(output)
        return self._handle_output(output)

    def _understand(self, text: str) -> RouterOutput:
        try:
            raw = _llm_extract(
                text,
                {
                    "state": self.conv.state.name,
                    "pending_mode": self.conv.pending_mode,
                    "known_slots": self.conv.context,
                    "last_structured_query": self.conv.last_structured_query,
                },
            )
        except Exception as e:
            logger.warning("[classifier] llm error=%s", e)
            raw = {
                "message_type": "ambiguous",
                "target_mode": "none",
                "confidence": 0.0,
                "slots": {},
                "requires_confirmation": False,
                "assistant_message": f"LLM baglantisi sirasinda hata olustu: {e}",
                "_source": "llm_error",
            }

        raw = _enrich_with_text_hints(raw, text)
        output = _validate_and_complete(raw)
        logger.info(
            "[router.decision] state=%s source=%s message_type=%s target_mode=%s action=%s confidence=%s complete=%s missing=%s slots=%s",
            self.conv.state.name,
            output.source,
            output.message_type,
            output.target_mode,
            output.action,
            output.confidence,
            output.complete,
            output.missing_slots,
            output.slots,
        )
        return output

    def _prepare_output(self, output: RouterOutput) -> RouterOutput:
        # Follow-up messages like "Mart icin de" inherit the previous mode and filters.
        context_mode = self.conv.pending_mode if self.conv.pending_mode in {"summary", "topic", "example"} else None
        if context_mode is None and self.conv.last_structured_query:
            mode = self.conv.last_structured_query.get("analysis_type")
            if mode in {"summary", "topic", "example"}:
                context_mode = mode
        has_context = bool(self.conv.context or self.conv.last_structured_query)

        if (
            output.message_type == "ambiguous"
            and has_context
            and _has_meaningful_followup_slot(output.slots)
        ):
            output.message_type = "analytics"
            output.target_mode = context_mode or "none"
            output.action = "ask_detail"
            output.complete = False
            output.missing_slots = []
            logger.info(
                "[router.followup] ambiguous -> analytics target_mode=%s slots=%s",
                output.target_mode,
                output.slots,
            )

        if output.message_type == "analytics" and output.target_mode == "none" and context_mode:
            output.target_mode = context_mode
            output.action = "ask_detail"
            output.complete = False
            output.missing_slots = []
            logger.info("[router.followup] target_mode filled from context=%s", context_mode)

        if output.message_type == "analytics":
            self.conv.detail_nonsense_count = 0
            self._merge_context(output)
            output = self._rebuild_from_context(output)

        return output

    def _handle_output(self, output: RouterOutput) -> RouterResult:
        # Non-analytics turns answer directly; analytics turns either ask detail or dispatch a mode.
        if output.message_type == "small_talk":
            self._log_transition(self.conv.state, self.conv.state, "small_talk")
            return RouterResult("greeting", None, {}, needs_data=True)

        if output.message_type == "help":
            self._log_transition(self.conv.state, self.conv.state, "help")
            return RouterResult("help", output.assistant_message, {})

        if output.message_type in {"out_of_scope", "ambiguous"}:
            if self.conv.state == State.DETAIL:
                return self._handle_detail_non_analytics(output)
            self._log_transition(self.conv.state, self.conv.state, output.message_type)
            return RouterResult("nonsense", _assistant_reply(output, "out_of_scope"), {})

        self._merge_context(output)

        if output.requires_confirmation and output.complete:
            query = output.structured_query or _build_structured_query(output.target_mode, output.slots, {})
            mode = output.target_mode if output.target_mode in {"summary", "topic", "example"} else "summary"
            params = _params_from_query(query)
            self.conv.pending_mode = mode
            self.conv.pending_params = params
            self.conv.last_structured_query = asdict(query)
            old_state = self.conv.state
            self.conv.state = State.DETAIL
            self._log_transition(old_state, self.conv.state, "requires_confirmation")
            return RouterResult(
                "confirm",
                _assistant_reply(output, "confirm", {"params": params}),
                self.conv.context.copy(),
            )

        if output.action == "ask_detail" or not output.complete:
            self.conv.pending_mode = None if output.target_mode == "none" else output.target_mode
            old_state = self.conv.state
            self.conv.state = State.DETAIL
            self._log_transition(old_state, self.conv.state, f"missing_slots_{','.join(output.missing_slots)}")
            return RouterResult("detail", _assistant_reply(output, "ask_detail"), self.conv.context.copy())

        query = output.structured_query or _build_structured_query(output.target_mode, output.slots, {})
        params = _params_from_query(query)
        mode = output.target_mode if output.target_mode in {"summary", "topic", "example"} else "summary"
        self.conv.pending_mode = mode
        self.conv.pending_params = params
        self.conv.last_structured_query = asdict(query)
        old_state = self.conv.state
        self.conv.state = State.RESPONSE
        self._log_transition(old_state, self.conv.state, f"ready_{output.target_mode}")
        logger.info("[router.ready] mode=%s structured_query=%s params=%s", mode, self.conv.last_structured_query, params)

        return RouterResult(
            mode=mode,
            response=None,
            params=params,
            needs_data=True,
            structured_query=self.conv.last_structured_query,
        )

    def _handle_detail_non_analytics(self, output: RouterOutput) -> RouterResult:
        self.conv.detail_nonsense_count += 1
        if self.conv.detail_nonsense_count >= 2:
            self._go_direct("detail_non_analytics_limit")
            return RouterResult(
                "nonsense",
                _assistant_reply(output, "detail_cancel", {"pending_mode": self.conv.pending_mode}),
                {},
            )

        self._log_transition(self.conv.state, self.conv.state, output.message_type)
        return RouterResult(
            "detail",
            _assistant_reply(output, "detail_retry", {"pending_mode": self.conv.pending_mode}),
            self.conv.context.copy(),
        )

    def _debug_json(self, result: RouterResult, start_state: str) -> dict:
        params = result.params or {}
        query = result.structured_query or {}
        date_range = query.get("date_range") or {}
        filters = query.get("filters") or {}
        output = query.get("output") or {}

        return {
            "state_json": {
                "type": "state",
                "changed": start_state != self.conv.state.name,
                "from": start_state,
                "to": self.conv.state.name,
            },
            "final_json": {
                "type": "final",
                "mode": result.mode,
                "primary_intent": params.get("primary_intent") or query.get("primary_intent"),
                "intents": params.get("intents") or query.get("intents"),
                "needs_data": result.needs_data,
                "date": {
                    "start": params.get("date_start") or date_range.get("start"),
                    "end": params.get("date_end") or date_range.get("end"),
                    "label": params.get("date_label") or date_range.get("raw"),
                },
                "category": params.get("category") or filters.get("category"),
                "segment": params.get("segment") or filters.get("nps_segment"),
                "sentiment": params.get("sentiment") or filters.get("sentiment"),
                "emotion": params.get("emotion") or filters.get("emotion"),
                "comment_type": params.get("comment_type") or filters.get("comment_type"),
                "aggregation_level": params.get("aggregation_level") or output.get("aggregation_level"),
                "count_subject": params.get("count_subject") or output.get("count_subject"),
                "score_buckets": params.get("score_buckets") or filters.get("score_buckets"),
                "comparison_period": params.get("comparison_period") or output.get("comparison_period"),
                "limit": params.get("limit") or output.get("limit"),
            },
        }

    def _merge_context(self, output: RouterOutput):
        before = self.conv.context.copy()
        if output.structured_query:
            params = _params_from_query(output.structured_query)
            for key, value in params.items():
                if value is not None:
                    self.conv.context[key] = value
            if output.structured_query.primary_intent:
                self.conv.context["primary_intent"] = output.structured_query.primary_intent
            if output.structured_query.intents:
                self.conv.context["intents"] = output.structured_query.intents.copy()
        for key, value in output.slots.items():
            if value is not None:
                self.conv.context[key] = value
        if before != self.conv.context:
            logger.info("[router.context] %s -> %s", before, self.conv.context)

    def _rebuild_from_context(self, output: RouterOutput) -> RouterOutput:
        # Re-run validation after context merge so inherited slots become a complete query.
        slots = output.slots.copy()
        for key, value in self.conv.context.items():
            if key in _CONTEXT_METADATA_KEYS:
                continue
            if slots.get(key) is None:
                slots[key] = value
        raw_date = slots.get("date_expression")
        if raw_date and _contains_month_name(raw_date) and not re.search(r"\b\d{4}\b", str(raw_date)):
            year = None
            context_date = self.conv.context.get("date_expression")
            if context_date:
                match = re.search(r"\b(\d{4})\b", str(context_date))
                if match:
                    year = int(match.group(1))
            if year is None and self.conv.last_structured_query:
                start = (self.conv.last_structured_query.get("date_range") or {}).get("start")
                match = re.match(r"(\d{4})-", str(start or ""))
                if match:
                    year = int(match.group(1))
            if year:
                slots["date_expression"] = f"{raw_date} {year}"
        date_range, _ = _normalize_date_expression(slots.get("date_expression"))
        if not date_range and slots.get("period"):
            date_range, _ = _normalize_date_expression(slots["period"])
        inherited_intents = (
            output.structured_query.intents
            if output.structured_query and output.structured_query.intents
            else self.conv.context.get("intents", [])
        )
        inherited_primary = (
            output.structured_query.primary_intent
            if output.structured_query and output.structured_query.primary_intent
            else self.conv.context.get("primary_intent")
        )
        query = _build_structured_query(
            output.target_mode,
            slots,
            date_range,
            inherited_intents,
            inherited_primary,
        )
        missing = [
            slot for slot in output.missing_slots
            if slot not in {"date_range", "date_year", "category", "filter", "target_mode"}
        ]
        if output.target_mode == "none":
            missing.append("target_mode")
        if output.target_mode in {"summary", "topic", "example"} and not date_range:
            if _contains_month_name(slots.get("date_expression")):
                missing.append("date_year")
            else:
                missing.append("date_range")
        if output.target_mode == "example" and not any([
            query.filters.get("category"),
            query.filters.get("nps_segment"),
            query.filters.get("emotion"),
            query.filters.get("sentiment"),
            query.filters.get("comment_type"),
            query.filters.get("customer_id"),
        ]):
            missing.append("filter")
        if query.primary_intent == "customer_lookup" and not query.filters.get("customer_id"):
            missing.append("customer_id")
        if query.primary_intent == "trend_analysis" and not query.output.get("aggregation_level"):
            query.output["aggregation_level"] = "monthly"
        output.slots = slots
        output.structured_query = query
        output.missing_slots = list(dict.fromkeys(missing))
        output.complete = not output.missing_slots
        output.action = "run_query" if output.complete else "ask_detail"
        query.follow_up_questions = [
            {"slot": slot, "reason": "required_slot_missing"}
            for slot in output.missing_slots
        ]
        query.ready_for_query = output.complete
        return output

    def _log_transition(self, old_state: State, new_state: State, reason: str):
        logger.info(
            "[router.transition] %s -> %s reason=%s pending=%s context=%s",
            old_state.name,
            new_state.name,
            reason,
            self.conv.pending_mode,
            self.conv.context,
        )

    def _go_direct(self, reason: str):
        old_state = self.conv.state
        self.conv.state = State.DIRECT
        self.conv.detail_nonsense_count = 0
        self.conv.pending_mode = None
        self.conv.pending_params = {}
        self.conv.last_structured_query = None
        self._log_transition(old_state, self.conv.state, reason)
