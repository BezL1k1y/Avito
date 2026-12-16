#!/usr/bin/env python3
"""Извлечение максимальной цены покупателя из диалогов Авито: базовый вариант.

Что делает скрипт: разведочный анализ данных, генерация кандидатов-подстрок,
модель по кандидатам на разреженных признаках, групповая OOF-валидация,
подбор порога по каждой категории и запись answer.csv.

Внешние API не используются, метки test не читаются.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

LOG = logging.getLogger("avito_price")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
EXPECTED_SPLIT_ROWS = {"train": 19_876, "val": 3_621, "test": 3_349}

# Маскируем только копию для поиска. Маска той же длины, поэтому позиции в тексте не сдвигаются.
MASK_RE = re.compile(
    r"<[A-ZА-ЯЁ_]+(?:-#\d+)?[^>]*>|\\u[0-9a-fA-F]{4}|https?://\S+|www\.\S+",
    re.IGNORECASE,
)
NUM = (
    r"(?:"
    r"\d{1,3}(?:[ \u00a0\u202f.,']\d{3})+"  # grouped thousands: 1 800 / 1.800.000
    r"|\d+(?:[.,]\d+)?"                    # integer / decimal
    r")"
)
MULT = (
    r"(?:тысяч(?:а|и|у|е|ей|ам)?|тыщ(?:а|и|у)?|тыс\.?|т\.?\s?р\.?|тр|"
    r"кк|к|k|тысч|миллион(?:а|ов|у|е)?|млн\.?|мил+|лям(?:а|ов|у)?|"
    r"сот(?:ен|ни|ка|ку|ку?)?)(?![а-яёa-z])"
)
CUR = r"(?:рубл(?:ей|я|ь|и)?|руб\.?|рэ|р\.?|₽)(?![а-яёa-z])"
PRICE_RE = re.compile(
    rf"(?<![\w\d])(?P<num>{NUM})(?P<mult>[ \u00a0]?{MULT})?(?:[ \u00a0]*(?P<cur>{CUR}))?\.?",
    re.IGNORECASE,
)
NUM_RE = re.compile(rf"(?<![\w\d])(?P<num>{NUM})(?![\w\d])", re.IGNORECASE)
REVERSE_RE = re.compile(
    rf"(?<![а-яёa-z])(?P<mult>{MULT})[ \u00a0]+(?P<num>{NUM})(?![\w\d])",
    re.IGNORECASE,
)

DIGIT_COMPOUND_RE = re.compile(
    rf"(?<![\w\d])(?P<first>{NUM})[ \u00a0]*(?P<scale1>миллион(?:а|ов)?|млн\.?|тысяч(?:а|и|у)?|тыс\.?)"
    rf"[ \u00a0]+(?P<second>{NUM})(?:[ \u00a0]*(?P<scale2>тысяч(?:а|и|у)?|тыс\.?))?(?![\w\d])",
    re.IGNORECASE,
)
WORD_COMPOUND_RE = re.compile(
    r"(?<![а-яё])(?:миллион(?:а|ов)?|млн|лям(?:а|ов)?)\s+"
    r"(?:сто|двести|триста|четыреста|пятьсот|(?:одна|один|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять))"
    r"(?:\s+тысяч(?:и|а|у)?)?(?![а-яё])",
    re.IGNORECASE,
)
TWO_AND_HALF_RE = re.compile(
    r"(?<![а-яё])(?:один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)"
    r"\s+с\s+половиной(?:\s+(?:тысяч(?:и|а|у)?|тыс\.?|миллион(?:а|ов)?|млн|лям(?:а|ов)?))?(?![а-яё])",
    re.IGNORECASE,
)

WORD_NUMBER_ATOM = (
    r"(?:полторы|полтора|девяносто|восемьдесят|семьдесят|шестьдесят|пятьдесят|"
    r"сорок|тридцать|двадцать|девятьсот|восемьсот|семьсот|шестьсот|пятьсот|"
    r"четыреста|триста|двести|сто|одиннадцать|двенадцать|тринадцать|"
    r"четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"десять|девять|восемь|семь|шесть|пять|четыре|три|две|два|одна|один|ноль)"
)
WORD_SCALE = r"(?:миллиард(?:а|ов)?|млрд\.?|миллион(?:а|ов)?|млн\.?|мил+|лям(?:а|ов)?|тысяч(?:а|и|у|е|ей|ам)?|тыщ(?:а|и|у)?|тыс\.?)"
WORD_AMOUNT_RE = re.compile(
    rf"(?<![а-яё])(?:{WORD_NUMBER_ATOM})(?:\s+{WORD_NUMBER_ATOM}){{0,2}}"
    rf"\s+{WORD_SCALE}(?:\s+(?:{WORD_NUMBER_ATOM})(?:\s+{WORD_NUMBER_ATOM})?(?:\s+{WORD_SCALE})?)?(?![а-яё])",
    re.IGNORECASE,
)

# Разговорные формы чисел и ценовой сленг; в ответ идёт исходный фрагмент без изменений.
WORD_PRICE_RE = re.compile(
    r"(?<![а-яё])(?:"
    r"пол(?:тора|торы)?[ -]?(?:ляма|лимона|миллиона|тысячи)|"
    r"полторы(?:\s+тысячи)?|полтинник|полтин|"
    r"сот(?:ка|ку|ки|ен|ни)|косар(?:ь|я|ей)|"
    r"пятихатк(?:а|у|и)|пятер(?:ку|ка|очку)|десятк(?:а|у|и)|"
    r"лям(?:а|ов)?|миллион(?:а|ов)?|миллиард(?:а|ов)?|"
    r"(?:две|три|четыре|пять|шесть|семь|восемь|девять|десять|одна|один|два)\s+"
    r"(?:тысяч(?:и|а|у)?|тыщ(?:и|а)?|сот(?:ен|ни)|миллион\w*|лям\w*)|"
    r"пятьсот|четыреста|триста|двести|сто|"
    r"(?:одна|один|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)"
    r")(?=$|[^а-яё])",
    re.IGNORECASE,
)

AGREE_RE = re.compile(
    r"\b(беру|забираю|согласен|согласна|подходит|устраивает|договорились|"
    r"выезжаю|приеду|оформляем|оплачу|готов(?:а)?\s+купить)\b", re.I
)
REFUSE_RE = re.compile(
    r"\b(нет|не\s+подойд[её]т|дорого|отказ|не\s+устраивает|не\s+согласен|"
    r"не\s+буду|не\s+интересно)\b", re.I
)
PRICE_CUES = {
    "budget": re.compile(r"\b(бюджет|располагаю|есть\s+|имею|могу\s+дать|в\s+пределах)\b", re.I),
    "max": re.compile(r"\b(максимум|макс|до|выше\s+не|больше\s+не)\b", re.I),
    "offer": re.compile(r"\b(предложу|предлагаю|дам|даю|заберу|куплю|возьму|за)\b", re.I),
    "discount": re.compile(r"\b(скидк|уступ|торг)\w*", re.I),
    "delivery": re.compile(r"\b(доставк|доставка|курьер)\w*", re.I),
    "exchange": re.compile(r"\b(доплат|обмен|взамен)\w*", re.I),
    "per_unit": re.compile(r"\b(за\s+штук|в\s+час|в\s+месяц|за\s+день|за\s+кг|за\s+м²)\b", re.I),
}


# Мягкие признаки роли числа-кандидата; решение принимает классификатор по контексту.
BUYER_OFFER_CUES = re.compile(
    r"\b(предлагаю|предложу|могу\s+предложить|готов(?:а)?\s+(?:дать|предложить|забрать|купить)|"
    r"возьму|заберу|куплю|беру|забрать|приеду\s+заберу|могу\s+дать|"
    r"рассмотрите\s+(?:продажу|вариант)|устроит\s+за)\b", re.I
)
SELLER_PRICE_CUES = re.compile(
    r"\b(цена|стоимость|стоит|обойд[её]тся|отдам|продам|край(?:няя)?|"
    r"ниже\s+не|не\s+ниже|окончательно|могу\s+скинуть|скидк[ауи])\b", re.I
)
PRICE_QUESTION_CUES = re.compile(
    r"\b(сколько|поч[её]м|какая\s+(?:цена|стоимость)|крайняя\s+цена|"
    r"за\s+сколько|по\s+ч[её]м|торг\s+уместен)\b", re.I
)
NEGATIVE_PRICE_CUES = re.compile(
    r"\b(не\s+отдам|не\s+продам|не\s+подойд[её]т|дорого|нет|отказ|"
    r"не\s+устраивает|не\s+интересно|не\s+согласен)\b", re.I
)

RU_NUM = {
    "ноль": 0, "один": 1, "одна": 1, "одно": 1, "одну": 1,
    "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "полтинник": 50, "полтин": 50,
    "пятихатка": 500, "пятихатки": 500, "пятихатку": 500,
    "косарь": 1000, "косаря": 1000, "косарей": 1000,
    "сотка": 100000, "сотку": 100000, "сотки": 100000,
    "лям": 1000000, "ляма": 1000000, "лямов": 1000000,
    "миллион": 1000000, "миллиона": 1000000, "миллионов": 1000000,
    "миллиард": 1000000000, "миллиарда": 1000000000,
    "полтора": 1.5, "полторы": 1.5,
    "десятка": 10, "десятку": 10, "десятки": 10,
    "пятерка": 5, "пятерку": 5, "пятерочка": 5, "пятерочку": 5,
}


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    s = str(value).strip().lower()
    if s in {"true", "1", "1.0", "yes", "да"}:
        return True
    if s in {"false", "0", "0.0", "no", "нет", ""}:
        return False
    raise ValueError(f"Не удалось разобрать side={value!r} как булево значение")


def parse_payload(value: Any, row_id: str = "?") -> list[dict[str, Any]]:
    if isinstance(value, list):
        raw = value
    else:
        try:
            raw = json.loads(value)
        except Exception as exc:
            raise ValueError(f"Некорректный JSON в payload для chat_id={row_id}: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError(f"payload для chat_id={row_id} должен быть JSON-списком")
    messages = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"payload[{i}] для chat_id={row_id} не является объектом")
        text = item.get("text", "")
        if text is None:
            text = ""
        messages.append({"text": str(text), "side": parse_bool(item.get("side", False))})
    return messages


def detect_and_read_csv(path: Path, require_target: bool) -> pd.DataFrame:
    # csv.Sniffer путается на JSON с запятыми, поэтому смотрим только заголовок.
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        header = f.readline()
    delimiter = "\t" if header.count("\t") > header.count(",") else ","
    df = pd.read_csv(path, sep=delimiter, dtype=str, keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    required = {"chat_id", "vertical", "payload"}
    if require_target:
        required.add("target")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: не хватает колонок {sorted(missing)}; найдены {list(df.columns)}")
    if require_target:
        df["target"] = df["target"].replace({"": "NONE"})
        df.loc[df["target"].str.upper() == "NONE", "target"] = "NONE"
    if df["chat_id"].duplicated().any():
        if not require_target:
            examples = df.loc[df["chat_id"].duplicated(), "chat_id"].head(5).tolist()
            raise ValueError(f"{path}: в файле без разметки повторяются chat_id, примеры: {examples}")

        # Одинаковые диалоги с одной меткой схлопываем, группы с конфликтом меток исключаем целиком.
        keep_indices: list[int] = []
        conflicting: list[tuple[str, list[str]]] = []
        collapsed_rows = 0
        for chat_id, group in df.groupby("chat_id", sort=False, dropna=False):
            if len(group) == 1:
                keep_indices.append(int(group.index[0]))
                continue

            if group["payload"].nunique(dropna=False) != 1 or group["vertical"].nunique(dropna=False) != 1:
                raise ValueError(
                    f"{path}: у повторяющегося chat_id={chat_id!r} разные payload или vertical; "
                    "безопасно убрать дубликаты нельзя"
                )

            targets = group["target"].astype(str).str.strip().str.upper().unique().tolist()
            if len(targets) != 1:
                conflicting.append((str(chat_id), targets))
                continue

            keep_indices.append(int(group.index[0]))
            collapsed_rows += len(group) - 1

        removed_conflict_rows = int(df["chat_id"].isin([x[0] for x in conflicting]).sum())
        df = df.loc[keep_indices].copy().reset_index(drop=True)
        if collapsed_rows:
            LOG.warning(
                "%s: схлопнуто %d точных дубликатов с одинаковой меткой",
                path, collapsed_rows,
            )
        if conflicting:
            LOG.warning(
                "%s: исключено %d строк из %d групп chat_id с противоречивыми target: %s",
                path, removed_conflict_rows, len(conflicting),
                "; ".join(f"{cid}={labels}" for cid, labels in conflicting),
            )
        LOG.info("%s: после обработки дубликатов осталось %d размеченных строк", path, len(df))
    unknown_verticals = set(df["vertical"].astype(str)) - set(VERTICALS)
    if unknown_verticals:
        raise ValueError(f"{path}: неизвестные значения vertical: {sorted(unknown_verticals)}")
    return df


def numeric_value(span_text: str) -> Optional[float]:
    """Приблизительная величина суммы для ранжирования и признаков. В текст ответа не попадает."""
    s = span_text.lower().replace("\u00a0", " ").replace("\u202f", " ").strip()
    s_clean = s.replace("'", "")
    compound = DIGIT_COMPOUND_RE.fullmatch(s)
    if compound:
        first = numeric_value(compound.group("first")) or 0.0
        second = numeric_value(compound.group("second")) or 0.0
        scale1 = 1e6 if re.search(r"(миллион|млн)", compound.group("scale1"), re.I) else 1e3
        if compound.group("scale2") or second < 1000:
            second *= 1e3
        return first * scale1 + second
    half_match = re.search(r"(?<![а-яё])(один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)\s+с\s+половиной", s)
    if half_match:
        whole = RU_NUM.get(half_match.group(1), 0)
        scale = 1e6 if re.search(r"(миллион|млн|лям)", s) else (1e3 if re.search(r"(тысяч|тыс)", s) else 1.0)
        return (whole + 0.5) * scale
    m = re.search(NUM, s_clean, re.I)
    if m:
        token = m.group(0).replace(" ", "")
        # Если после каждого разделителя ровно три цифры, это разряды тысяч (1.800, 1.800.000).
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", token):
            token = re.sub(r"[.,]", "", token)
        else:
            token = token.replace(",", ".")
        try:
            base = float(token)
        except ValueError:
            return None

        # Множители («тыс», «к», «млн») умножают число, валюта значение не меняет.
        if re.search(r"(миллиард|млрд)", s):
            mult = 1e9
        elif re.search(r"(миллион|млн|мил+|лям)", s):
            mult = 1e6
        elif re.search(r"\d\s*(?:кк|kk)\s*$", s):
            mult = 1e6
        elif re.search(r"(тысяч|тыщ|тыс|тр|т\.?\s?р|косар)", s) or re.search(r"\d\s*[кk]\s*$", s):
            mult = 1e3
        elif re.search(r"сотк", s):
            mult = 1e5
        else:
            mult = 1.0
        return base * mult

    # Суммы, записанные только словами, включая составные числительные.
    words = re.findall(r"[а-яё]+", s)
    if not words:
        return None
    if re.match(r"пол(?:миллион|лям)", s):
        return 500_000.0
    if any(w.startswith("пятихат") for w in words):
        return 500.0
    if any(w.startswith("полтин") for w in words):
        return 50.0
    if any(w.startswith("косар") for w in words):
        return 1000.0
    if any(w.startswith("сотк") for w in words):
        return 100000.0

    half_match = re.search(
        r"(один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)\s+с\s+половиной",
        s,
    )
    if half_match:
        base = RU_NUM.get(half_match.group(1), 0.0) + 0.5
        scale = 1e9 if re.search(r"(миллиард|млрд)", s) else (
            1e6 if re.search(r"(миллион|млн|лям)", s) else (
                1e3 if re.search(r"(тысяч|тыс)", s) else 1.0
            )
        )
        return base * scale

    billion_positions = [i for i, w in enumerate(words) if w.startswith("миллиард") or w == "млрд"]
    million_positions = [i for i, w in enumerate(words) if w.startswith(("миллион", "лям")) or w == "млн"]
    thousand_positions = [i for i, w in enumerate(words) if w.startswith(("тысяч", "тыщ", "тыс"))]

    def word_sum(tokens: list[str]) -> float:
        return float(sum(RU_NUM[w] for w in tokens if w in RU_NUM))

    if billion_positions:
        pos = billion_positions[0]
        head = word_sum(words[:pos]) or 1.0
        tail = words[pos + 1:]
        if tail:
            if any(w.startswith(("тысяч", "тыщ", "тыс")) for w in tail):
                k = next(i for i, w in enumerate(tail) if w.startswith(("тысяч", "тыщ", "тыс")))
                tail_value = word_sum(tail[:k]) * 1000.0
            else:
                tail_value = word_sum(tail) * 1_000_000.0
        else:
            tail_value = 0.0
        return head * 1e9 + tail_value
    if million_positions:
        pos = million_positions[0]
        head = word_sum(words[:pos]) or 1.0
        tail = words[pos + 1:]
        if tail:
            if any(w.startswith(("тысяч", "тыщ", "тыс")) for w in tail):
                k = next(i for i, w in enumerate(tail) if w.startswith(("тысяч", "тыщ", "тыс")))
                tail_value = word_sum(tail[:k]) * 1000.0
            else:
                # Сокращённая речь: «миллион двести» означает 1,2 млн.
                tail_value = word_sum(tail) * 1000.0
        else:
            tail_value = 0.0
        return head * 1e6 + tail_value
    if thousand_positions:
        pos = thousand_positions[0]
        head = word_sum(words[:pos]) or 1.0
        tail = word_sum(words[pos + 1:])
        return head * 1000.0 + tail
    vals = [RU_NUM[w] for w in words if w in RU_NUM]
    return float(sum(vals)) if vals else None



@dataclass
class Candidate:
    row_idx: int
    chat_id: str
    group_id: str
    vertical: str
    msg_idx: int
    side: bool
    start: int
    end: int
    text: str
    value: Optional[float]
    context: str
    feature: dict[str, Any]


def _add_span(spans: set[tuple[int, int]], start: int, end: int, n: int) -> None:
    if 0 <= start < end <= n:
        spans.add((start, end))


def generate_message_spans(raw: str) -> list[tuple[int, int]]:
    masked = MASK_RE.sub(lambda m: "\x00" * len(m.group(0)), raw)
    spans: set[tuple[int, int]] = set()
    for rx in (PRICE_RE, NUM_RE, REVERSE_RE, DIGIT_COMPOUND_RE, WORD_COMPOUND_RE, TWO_AND_HALF_RE, WORD_AMOUNT_RE, WORD_PRICE_RE):
        for m in rx.finditer(masked):
            _add_span(spans, m.start(), m.end(), len(raw))
            # Конечная точка может быть частью сокращения, поэтому берём оба варианта.
            if rx is PRICE_RE and m.end() > m.start() and masked[m.end() - 1] == ".":
                _add_span(spans, m.start(), m.end() - 1, len(raw))
            # Для цены с валютой добавляем и варианты без неё: в разметке бывают оба.
            if rx is PRICE_RE:
                _add_span(spans, m.start("num"), m.end("num"), len(raw))
                if m.groupdict().get("mult"):
                    _add_span(spans, m.start("num"), m.end("mult"), len(raw))
    # Убираем фрагменты, состоящие только из пробелов или замаскированных плейсхолдеров.
    result = []
    for a, b in spans:
        piece = raw[a:b]
        if not piece.strip() or "\x00" in piece:
            continue
        result.append((a, b))
    return sorted(result, key=lambda x: (x[0], x[1] - x[0]))


def make_context(messages: list[dict[str, Any]], msg_idx: int, start: int, end: int) -> str:
    """Весь диалог с пометками ролей и более узким окном вокруг кандидата."""
    parts = []
    for i, message in enumerate(messages):
        role = "SELLER" if message["side"] else "BUYER"
        text = message["text"]
        if i == msg_idx:
            left = max(0, start - 220)
            right = min(len(text), end + 220)
            snippet = text[left:start] + " [CANDIDATE] " + text[start:end] + " [/CANDIDATE] " + text[end:right]
            text = snippet
        elif len(text) > 360:
            text = text[:180] + " ... " + text[-180:]
        parts.append(f"[{role}] {text}")
    return " ".join(parts)


def build_candidate_features(
    candidate_text: str,
    context: str,
    messages: list[dict[str, Any]],
    msg_idx: int,
    side: bool,
    start: int,
    end: int,
    value: Optional[float],
    vertical: str,
    n_candidates: int,
) -> dict[str, Any]:
    low = context.lower()
    msg = messages[msg_idx]["text"]
    local = msg[max(0, start - 80):min(len(msg), end + 80)].lower()
    prev = messages[msg_idx - 1]["text"].lower() if msg_idx else ""
    nxt = messages[msg_idx + 1]["text"].lower() if msg_idx + 1 < len(messages) else ""
    later_other = [m["text"].lower() for m in messages[msg_idx + 1:] if m["side"] != side]
    later_other_text = " ".join(later_other)
    f: dict[str, Any] = {
        "vertical": vertical,
        "is_seller": int(side),
        "msg_idx": msg_idx,
        "msg_idx_from_end": len(messages) - msg_idx - 1,
        "n_messages": len(messages),
        "n_candidates": n_candidates,
        "candidate_len": len(candidate_text),
        "has_digit": int(bool(re.search(r"\d", candidate_text))),
        "has_currency": int(bool(re.search(CUR, candidate_text, re.I))),
        "has_multiplier": int(bool(re.search(MULT, candidate_text, re.I))),
        "has_space": int(" " in candidate_text or "\u00a0" in candidate_text),
        "has_comma": int("," in candidate_text),
        "has_dot": int("." in candidate_text),
        "has_range_near": int(bool(re.search(r"\d\s*[-–—]\s*\d", local))),
        "value_log10": math.log10(max(value, 1.0)) if value is not None and value > 0 else 0.0,
        "value_missing": int(value is None),
        "local_has_year": int(bool(re.search(r"\b(?:19|20)\d{2}\b", local))),
        "local_has_date": int(bool(re.search(r"\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b", local))),
        "local_has_time": int(bool(re.search(r"\b\d{1,2}:\d{2}\b", local))),
        "local_has_age": int(bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:год|года|лет|месяц|месяца)\b", local))),
        "buyer_next_agrees": int(bool(AGREE_RE.search(nxt))) if side else 0,
        "buyer_next_refuses": int(bool(REFUSE_RE.search(nxt))) if side else 0,
        "seller_next_agrees": int(bool(AGREE_RE.search(nxt))) if not side else 0,
        "seller_next_refuses": int(bool(REFUSE_RE.search(nxt))) if not side else 0,
        "prev_has_agreement": int(bool(AGREE_RE.search(prev))),
        "next_has_agreement": int(bool(AGREE_RE.search(nxt))),
        "next_has_refusal": int(bool(REFUSE_RE.search(nxt))),
        "later_other_messages": len(later_other),
        "later_other_agrees": int(bool(AGREE_RE.search(later_other_text))),
        "later_other_refuses": int(bool(REFUSE_RE.search(later_other_text))),
        "seller_price_later_accepted": int(bool(side and AGREE_RE.search(later_other_text))),
        "seller_price_later_rejected": int(bool(side and REFUSE_RE.search(later_other_text))),
    }
    for name, rx in PRICE_CUES.items():
        f[f"cue_{name}"] = int(bool(rx.search(local)))
        f[f"context_cue_{name}"] = int(bool(rx.search(low)))

    # Число в реплике покупателя ещё не его предложение, поэтому роль и контекст отдельно.
    f["local_buyer_offer_cue"] = int(bool(BUYER_OFFER_CUES.search(local)))
    f["local_seller_price_cue"] = int(bool(SELLER_PRICE_CUES.search(local)))
    f["local_price_question_cue"] = int(bool(PRICE_QUESTION_CUES.search(local)))
    f["local_negative_price_cue"] = int(bool(NEGATIVE_PRICE_CUES.search(local)))
    f["context_buyer_offer_cue"] = int(bool(BUYER_OFFER_CUES.search(low)))
    f["context_seller_price_cue"] = int(bool(SELLER_PRICE_CUES.search(low)))
    f["context_price_question_cue"] = int(bool(PRICE_QUESTION_CUES.search(low)))
    f["context_negative_price_cue"] = int(bool(NEGATIVE_PRICE_CUES.search(low)))
    f["message_is_buyer"] = int(not side)
    f["message_is_seller"] = int(side)
    return f


def extract_candidates(df: pd.DataFrame) -> tuple[list[Candidate], list[list[dict[str, Any]]]]:
    all_candidates: list[Candidate] = []
    all_messages: list[list[dict[str, Any]]] = []
    for row_idx, row in df.reset_index(drop=True).iterrows():
        messages = parse_payload(row["payload"], str(row["chat_id"]))
        all_messages.append(messages)
        group_id = text_fingerprint(messages)
        raw_spans: list[tuple[int, int, int]] = []
        for msg_idx, m in enumerate(messages):
            raw_spans.extend((msg_idx, a, b) for a, b in generate_message_spans(m["text"]))
        n_candidates = len(raw_spans)
        for msg_idx, a, b in raw_spans:
            m = messages[msg_idx]
            text = m["text"][a:b]
            value = numeric_value(text)
            context = make_context(messages, msg_idx, a, b)
            feature = build_candidate_features(
                text, context, messages, msg_idx, m["side"], a, b,
                value, str(row["vertical"]), n_candidates,
            )
            all_candidates.append(Candidate(
                row_idx=row_idx,
                chat_id=str(row["chat_id"]),
                group_id=group_id,
                vertical=str(row["vertical"]),
                msg_idx=msg_idx,
                side=m["side"],
                start=a,
                end=b,
                text=text,
                value=value,
                context=context,
                feature=feature,
            ))
    return all_candidates, all_messages


def text_fingerprint(messages: list[dict[str, Any]]) -> str:
    normalized = " ".join(
        ("S:" if m["side"] else "B:") + re.sub(r"\s+", " ", m["text"].lower()).strip()
        for m in messages
    )
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def candidate_summary_by_chat(df: pd.DataFrame, candidates: list[Candidate]) -> dict[int, list[Candidate]]:
    out: dict[int, list[Candidate]] = defaultdict(list)
    for c in candidates:
        out[c.row_idx].append(c)
    return out


def analyze_dataset(name: str, df: pd.DataFrame, candidates: list[Candidate], messages: list[list[dict[str, Any]]]) -> dict[str, Any]:
    by_chat = candidate_summary_by_chat(df, candidates)
    summary: dict[str, Any] = {
        "name": name,
        "n_rows": int(len(df)),
        "vertical_counts": {str(k): int(v) for k, v in df["vertical"].value_counts().items()},
        "target_none_rate": {},
        "target_occurs_in_message": {},
        "target_occurs_buyer": {},
        "target_occurs_seller": {},
        "target_exact_candidate_coverage": {},
        "target_candidate_only_buyer": {},
        "target_candidate_only_seller": {},
        "target_without_digits": {},
        "target_near_placeholder": {},
        "candidate_count_stats": {},
        "max_buyer_candidate_match": {},
        "max_all_candidate_match": {},
        "last_buyer_candidate_match": {},
        "exact_duplicate_fingerprints": 0,
        "uncovered_gold_examples": [],
        "per_vertical": {},
    }
    fingerprints = [text_fingerprint(ms) for ms in messages]
    summary["exact_duplicate_fingerprints"] = int(len(fingerprints) - len(set(fingerprints)))

    for vertical in sorted(set(df["vertical"].astype(str))):
        idxs = [i for i, v in enumerate(df["vertical"].astype(str)) if v == vertical]
        total = len(idxs)
        prices = [i for i in idxs if str(df.iloc[i]["target"]) != "NONE"]
        t_none = 1.0 - len(prices) / total if total else 0.0
        in_message = buyer = seller = candidate_hit = buyer_only = seller_only = no_digits = near_ph = 0
        max_buyer_match = max_all_match = last_buyer_match = 0
        max_buyer_eligible = max_all_eligible = last_buyer_eligible = 0
        cand_counts = []
        for i in idxs:
            target = str(df.iloc[i]["target"])
            ms = messages[i]
            cs = by_chat.get(i, [])
            cand_counts.append(len(cs))
            if target == "NONE":
                continue
            occurrences_b = [m for m in ms if not m["side"] and target in m["text"]]
            occurrences_s = [m for m in ms if m["side"] and target in m["text"]]
            found = bool(occurrences_b or occurrences_s)
            in_message += int(found)
            buyer += int(bool(occurrences_b))
            seller += int(bool(occurrences_s))
            no_digits += int(not bool(re.search(r"\d", target)))
            near_ph += int(bool(re.search(r"<[^>]*>\s*" + re.escape(target), " ".join(m["text"] for m in ms), re.I)))
            exact = [c for c in cs if c.text == target]
            candidate_hit += int(bool(exact))
            if not exact and len(summary["uncovered_gold_examples"]) < 100:
                occurrences = []
                for mi, message in enumerate(ms):
                    if target in message["text"]:
                        pos = message["text"].find(target)
                        occurrences.append({
                            "side": "seller" if message["side"] else "buyer",
                            "message_index": mi,
                            "snippet": message["text"][max(0, pos - 80):min(len(message["text"]), pos + len(target) + 80)],
                        })
                summary["uncovered_gold_examples"].append({
                    "chat_id": str(df.iloc[i]["chat_id"]),
                    "vertical": vertical,
                    "target": target,
                    "target_is_substring": bool(occurrences),
                    "occurrences": occurrences[:3],
                })
            buyer_only += int(bool(exact) and all(not c.side for c in exact))
            seller_only += int(bool(exact) and all(c.side for c in exact))
            if exact:
                buyer_cs = [c for c in cs if not c.side and c.value is not None]
                all_num = [c for c in cs if c.value is not None]
                if buyer_cs:
                    max_buyer_eligible += 1
                    last_buyer_eligible += 1
                    winner = max(buyer_cs, key=lambda c: c.value)
                    max_buyer_match += int(winner.text == target)
                    last = max(buyer_cs, key=lambda c: (c.msg_idx, c.start))
                    last_buyer_match += int(last.text == target)
                if all_num:
                    max_all_eligible += 1
                    winner_all = max(all_num, key=lambda c: c.value)
                    max_all_match += int(winner_all.text == target)
        n_price = len(prices)
        denom = max(n_price, 1)
        per = {
            "n": total,
            "n_with_price": n_price,
            "none_rate": t_none,
            "target_in_any_message_rate": in_message / denom,
            "target_in_buyer_message_rate": buyer / denom,
            "target_in_seller_message_rate": seller / denom,
            "target_exact_candidate_coverage": candidate_hit / denom,
            "target_candidates_buyer_only_rate": buyer_only / denom,
            "target_candidates_seller_only_rate": seller_only / denom,
            "target_without_digits_rate": no_digits / denom,
            "target_near_placeholder_rate": near_ph / denom,
            "max_buyer_candidate_matches_rate": max_buyer_match / max(max_buyer_eligible, 1),
            "max_buyer_candidate_eligible_targets": max_buyer_eligible,
            "max_all_candidate_matches_rate": max_all_match / max(max_all_eligible, 1),
            "max_all_candidate_eligible_targets": max_all_eligible,
            "last_buyer_candidate_matches_rate": last_buyer_match / max(last_buyer_eligible, 1),
            "last_buyer_candidate_eligible_targets": last_buyer_eligible,
            "candidate_count_mean": float(np.mean(cand_counts)) if cand_counts else 0.0,
            "candidate_count_p50": float(np.median(cand_counts)) if cand_counts else 0.0,
            "candidate_count_p95": float(np.percentile(cand_counts, 95)) if cand_counts else 0.0,
        }
        summary["per_vertical"][vertical] = per
    summary["target_none_rate"] = {v: p["none_rate"] for v, p in summary["per_vertical"].items()}
    return summary


def write_eda_report(train_summary: dict[str, Any], val_summary: Optional[dict[str, Any]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"train": train_summary, "val": val_summary}
    (outdir / "eda_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Анализ данных: максимальная цена покупателя", "", "Если не указано иное, все доли считаются только по строкам с target != NONE.", ""]
    for label, summary in (("train", train_summary), ("val", val_summary)):
        if summary is None:
            continue
        lines += [f"## {label}", "", f"Строк: **{summary['n_rows']}**; точных дубликатов диалогов: **{summary['exact_duplicate_fingerprints']}**.", ""]
        lines += ["| Категория | Строк | С ценой | Доля NONE | Target в сообщении | У покупателя | У продавца | Покрытие кандидатами |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for v, p in summary["per_vertical"].items():
            lines.append(
                f"| {v} | {p['n']} | {p['n_with_price']} | {p['none_rate']:.3f} | "
                f"{p['target_in_any_message_rate']:.3f} | {p['target_in_buyer_message_rate']:.3f} | "
                f"{p['target_in_seller_message_rate']:.3f} | {p['target_exact_candidate_coverage']:.3f} |"
            )
        lines.append("")
    lines += [
        "## Как читать отчёт", "",
        "- H1: сравните `target_in_any_message_rate` и `target_exact_candidate_coverage`.",
        "- H2: сравните доли target у покупателя и у продавца; `target_candidates_seller_only_rate` — более строгая мера по кандидатам.",
        "- H3: сравните, как часто совпадают кандидат с максимальным значением и последний кандидат покупателя; считается только там, где точный кандидат есть.",
        "- H4: посмотрите долю NONE и число кандидатов по категориям.",
        "- H5: точные дубликаты считаются внутри каждой выборки; пересечение между выборками проверяет сам пайплайн.",
        "- H7: посмотрите `target_without_digits_rate` и добавьте непокрытые словесные формы до обучения.",
        "- H8: посмотрите `target_near_placeholder_rate` и разберите примеры вручную.",
        "",
        "Отчёт только диагностический и не заменяет ручной разбор спорных правил разметки.",
    ]
    (outdir / "eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


class SparseCandidateModel:
    def __init__(self, c: float = 2.0, max_features: int = 250_000, random_state: int = 42):
        self.dict_vectorizer = DictVectorizer(sparse=True)
        self.text_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.model = LogisticRegression(
            C=c,
            class_weight="balanced",
            solver="liblinear",
            max_iter=400,
            random_state=random_state,
        )
        self.constant: Optional[float] = None

    def _matrix(self, features: list[dict[str, Any]], texts: list[str], fit: bool = False):
        if fit:
            x_num = self.dict_vectorizer.fit_transform(features)
            x_text = self.text_vectorizer.fit_transform(texts)
        else:
            x_num = self.dict_vectorizer.transform(features)
            x_text = self.text_vectorizer.transform(texts)
        return hstack([x_num, x_text], format="csr", dtype=np.float32)

    def fit(self, features: list[dict[str, Any]], texts: list[str], y: np.ndarray):
        if len(y) == 0 or len(np.unique(y)) < 2:
            self.constant = float(y[0]) if len(y) else 0.0
            # Обучаем векторизаторы так, чтобы transform работал и в вырожденном фолде.
            if features:
                self._matrix(features, texts, fit=True)
            return self
        x = self._matrix(features, texts, fit=True)
        self.model.fit(x, y)
        return self

    def predict_proba(self, features: list[dict[str, Any]], texts: list[str]) -> np.ndarray:
        if not features:
            return np.zeros(0, dtype=float)
        if self.constant is not None:
            return np.full(len(features), self.constant, dtype=float)
        x = self._matrix(features, texts, fit=False)
        probs = self.model.predict_proba(x)
        classes = list(self.model.classes_)
        if 1 not in classes:
            return np.zeros(len(features), dtype=float)
        return probs[:, classes.index(1)]


class HybridSemanticCandidateModel(SparseCandidateModel):
    """Разреженная модель по кандидатам с признаками на уровне символов и слов.

    Символьные n-граммы сохраняют разные варианты написания и ошибки в числах.
    Словесные n-граммы ловят русские фразы-предложения и смысл соседних реплик.
    Все векторизаторы обучаются внутри каждого OOF-фолда, поэтому словарь
    валидации не попадает в обучение.
    """

    def __init__(self, c: float = 2.0, max_features: int = 180_000, random_state: int = 42):
        super().__init__(c=c, max_features=max_features, random_state=random_state)
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_features=120_000,
            sublinear_tf=True,
            dtype=np.float32,
        )

    def _matrix(self, features: list[dict[str, Any]], texts: list[str], fit: bool = False):
        base = super()._matrix(features, texts, fit=fit)
        if fit:
            word = self.word_vectorizer.fit_transform(texts)
        else:
            word = self.word_vectorizer.transform(texts)
        return hstack([base, word], format="csr", dtype=np.float32)


def make_candidate_model(model_kind: str, c: float, seed: int):
    if model_kind == "baseline":
        return SparseCandidateModel(c=c, random_state=seed)
    if model_kind == "hybrid":
        return HybridSemanticCandidateModel(c=c, random_state=seed)
    raise ValueError(f"Неизвестный model_kind={model_kind!r}")


SEMANTIC_FEATURE_KEYS = {
    "local_buyer_offer_cue", "local_seller_price_cue", "local_price_question_cue",
    "local_negative_price_cue", "context_buyer_offer_cue", "context_seller_price_cue",
    "context_price_question_cue", "context_negative_price_cue",
    "message_is_buyer", "message_is_seller",
}


def make_model_features(c: Candidate, model_kind: str) -> dict[str, Any]:
    if model_kind == "hybrid":
        return c.feature
    # Входы базовой модели оставляем побайтово совместимыми с прошлым экспериментом.
    return {key: value for key, value in c.feature.items() if key not in SEMANTIC_FEATURE_KEYS}


def make_model_text(c: Candidate, model_kind: str = "hybrid") -> str:
    if model_kind == "baseline":
        return f"VERTICAL {c.vertical} CANDIDATE {c.text} CONTEXT {c.context}"
    role = "SELLER" if c.side else "BUYER"
    value = "UNKNOWN" if c.value is None else f"{c.value:.6g}"
    return (
        f"VERTICAL {c.vertical} MESSAGE_ROLE {role} CANDIDATE_VALUE {value} "
        f"CANDIDATE_TEXT {c.text} ROLE_TAGGED_DIALOGUE {c.context}"
    )


def labels_for_candidates(df: pd.DataFrame, candidates: list[Candidate]) -> np.ndarray:
    targets = df["target"].astype(str).tolist()
    return np.asarray([int(targets[c.row_idx] != "NONE" and c.text == targets[c.row_idx]) for c in candidates], dtype=np.int8)


def choose_group_folds(candidates: list[Candidate], y: np.ndarray, n_splits: int, seed: int):
    # Точные дубликаты диалогов остаются в одном OOF-фолде.
    groups = np.asarray([c.group_id for c in candidates])
    n_groups = len(np.unique(groups))
    splits = min(n_splits, n_groups)
    if splits < 2:
        raise ValueError("Для групповой OOF-валидации нужно минимум два диалога с кандидатами")
    try:
        cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), y, groups))
    except Exception as exc:
        LOG.warning("StratifiedGroupKFold недоступен (%s), используем GroupKFold", exc)
        return list(GroupKFold(n_splits=splits).split(np.zeros(len(y)), y, groups))


def aggregate_chat_predictions(
    df: pd.DataFrame,
    candidates: list[Candidate],
    probabilities: np.ndarray,
) -> pd.DataFrame:
    best: dict[int, tuple[float, Candidate]] = {}
    for c, p in zip(candidates, probabilities):
        cur = best.get(c.row_idx)
        if cur is None or float(p) > cur[0]:
            best[c.row_idx] = (float(p), c)
    rows = []
    for i, row in df.reset_index(drop=True).iterrows():
        if i in best:
            p, c = best[i]
            rows.append({
                "chat_id": str(row["chat_id"]),
                "vertical": str(row["vertical"]),
                "best_probability": p,
                "candidate_text": c.text,
                "candidate_msg_idx": c.msg_idx,
                "candidate_side": "seller" if c.side else "buyer",
                "candidate_value": c.value,
                "row_idx": i,
            })
        else:
            rows.append({
                "chat_id": str(row["chat_id"]),
                "vertical": str(row["vertical"]),
                "best_probability": 0.0,
                "candidate_text": "NONE",
                "candidate_msg_idx": -1,
                "candidate_side": "none",
                "candidate_value": None,
                "row_idx": i,
            })
    return pd.DataFrame(rows)


def rule_baseline_predictions(df: pd.DataFrame, candidates: list[Candidate]) -> list[str]:
    """Простое правило без обучения: максимальная сумма покупателя плюс принятые суммы продавца."""
    by_chat: dict[int, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.value is None:
            continue
        if not candidate.side or candidate.feature.get("seller_price_later_accepted", 0):
            by_chat[candidate.row_idx].append(candidate)
    predictions = []
    for i in range(len(df)):
        eligible = by_chat.get(i, [])
        if not eligible:
            predictions.append("NONE")
        else:
            winner = max(eligible, key=lambda c: (float(c.value or 0), c.msg_idx, c.start))
            predictions.append(winner.text)
    return predictions


def exact_metric(y_true: Iterable[str], y_pred: Iterable[str]) -> dict[str, float]:
    yt, yp = list(y_true), list(y_pred)
    t = sum(x != "NONE" for x in yt)
    p = sum(x != "NONE" for x in yp)
    c = sum(a == b and a != "NONE" for a, b in zip(yt, yp))
    f1 = 2 * c / (p + t) if p + t else 0.0
    precision = c / p if p else 0.0
    recall = c / t if t else 0.0
    return {"C": int(c), "P": int(p), "T": int(t), "precision": precision, "recall": recall, "f1": f1}


def apply_thresholds(best_df: pd.DataFrame, thresholds: dict[str, float]) -> list[str]:
    out = []
    for row in best_df.itertuples(index=False):
        threshold = thresholds.get(str(row.vertical), 1.0)
        if row.candidate_text != "NONE" and float(row.best_probability) >= threshold:
            out.append(str(row.candidate_text))
        else:
            out.append("NONE")
    return out


def optimize_thresholds(best_oof: pd.DataFrame, df: pd.DataFrame) -> tuple[dict[str, float], dict[str, Any]]:
    true = df["target"].astype(str).tolist()
    thresholds: dict[str, float] = {}
    details: dict[str, Any] = {}
    for vertical in VERTICALS:
        idxs = [i for i, v in enumerate(df["vertical"].astype(str)) if v == vertical]
        if not idxs:
            thresholds[vertical] = 1.000001
            details[vertical] = {"threshold": 1.000001, **exact_metric([], [])}
            continue
        probs = best_oof.iloc[idxs]["best_probability"].astype(float).to_numpy()
        texts = best_oof.iloc[idxs]["candidate_text"].astype(str).tolist()
        y = [true[i] for i in idxs]
        unique = np.unique(probs)
        # Добавляем порог выше максимума (везде NONE) и порог, равный нулю.
        grid = np.unique(np.concatenate(([0.0, 1.000001], unique)))
        best_f1, best_t, best_metrics = -1.0, 0.5, None
        for th in grid:
            pred = [txt if (txt != "NONE" and pr >= th) else "NONE" for txt, pr in zip(texts, probs)]
            metric = exact_metric(y, pred)
            if metric["f1"] > best_f1 or (metric["f1"] == best_f1 and th > best_t):
                best_f1, best_t, best_metrics = metric["f1"], float(th), metric
        thresholds[vertical] = best_t
        details[vertical] = {"threshold": best_t, **(best_metrics or {})}
    return thresholds, details


def evaluate_predictions(df: pd.DataFrame, pred: list[str]) -> dict[str, Any]:
    true = df["target"].astype(str).tolist()
    by_vertical = {}
    for vertical in VERTICALS:
        idxs = [i for i, v in enumerate(df["vertical"].astype(str)) if v == vertical]
        by_vertical[vertical] = exact_metric([true[i] for i in idxs], [pred[i] for i in idxs])
    macro = float(np.mean([by_vertical[v]["f1"] for v in VERTICALS]))
    return {"macro_f1": macro, "verticals": by_vertical}


def paired_bootstrap_macro(df: pd.DataFrame, pred: list[str], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    true = df["target"].astype(str).to_numpy()
    vertical = df["vertical"].astype(str).to_numpy()
    values = []
    for _ in range(n_boot):
        fs = []
        for v in VERTICALS:
            idx = np.flatnonzero(vertical == v)
            if len(idx) == 0:
                fs.append(0.0)
                continue
            sample = rng.choice(idx, size=len(idx), replace=True)
            fs.append(exact_metric(true[sample], np.asarray(pred, dtype=object)[sample])["f1"])
        if fs:
            values.append(float(np.mean(fs)))
    if not values:
        return {"low": 0.0, "median": 0.0, "high": 0.0}
    return {
        "low": float(np.quantile(values, 0.025)),
        "median": float(np.quantile(values, 0.5)),
        "high": float(np.quantile(values, 0.975)),
    }


def fit_platt_calibration(raw_probabilities: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Подбирает сигмоиду с двумя параметрами по вероятностям кандидатов из кросс-валидации."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"slope": 1.0, "intercept": 0.0}
    p = np.clip(np.asarray(raw_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
    calibrator.fit(logits, y)
    return {"slope": float(calibrator.coef_[0, 0]), "intercept": float(calibrator.intercept_[0])}


def apply_platt_calibration(raw_probabilities: np.ndarray, params: dict[str, float]) -> np.ndarray:
    p = np.clip(np.asarray(raw_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    z = params["slope"] * logits + params["intercept"]
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def train_oof(
    train_df: pd.DataFrame,
    train_candidates: list[Candidate],
    n_splits: int = 5,
    seed: int = 42,
    c: float = 2.0,
    model_kind: str = "hybrid",
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    y = labels_for_candidates(train_df, train_candidates)
    if len(train_candidates) == 0:
        raise ValueError("Генератор кандидатов не нашёл ни одного кандидата в train")
    if int(y.sum()) == 0:
        raise ValueError("Нет ни одного положительного кандидата. Расширьте генератор перед обучением.")
    splits = choose_group_folds(train_candidates, y, n_splits, seed)
    oof = np.full(len(train_candidates), np.nan, dtype=float)
    fold_stats = []
    for fold, (tr, va) in enumerate(splits, start=1):
        model = make_candidate_model(model_kind, c=c, seed=seed + fold)
        tr_features = [make_model_features(train_candidates[i], model_kind) for i in tr]
        tr_texts = [make_model_text(train_candidates[i], model_kind) for i in tr]
        va_features = [make_model_features(train_candidates[i], model_kind) for i in va]
        va_texts = [make_model_text(train_candidates[i], model_kind) for i in va]
        model.fit(tr_features, tr_texts, y[tr])
        oof[va] = model.predict_proba(va_features, va_texts)
        fold_stats.append({
            "fold": fold,
            "n_train_candidates": int(len(tr)),
            "n_valid_candidates": int(len(va)),
            "n_train_positive_candidates": int(y[tr].sum()),
            "n_valid_positive_candidates": int(y[va].sum()),
            "valid_groups": int(len({train_candidates[i].group_id for i in va})),
        })
        LOG.info("OOF-фолд %d/%d готов: кандидатов в проверке %d, положительных %d", fold, len(splits), len(va), int(y[va].sum()))
    if np.isnan(oof).any():
        raise RuntimeError("Для части кандидатов не посчитаны OOF-вероятности")
    platt = fit_platt_calibration(oof, y)
    calibrated_oof = apply_platt_calibration(oof, platt)
    best_oof = aggregate_chat_predictions(train_df, train_candidates, calibrated_oof)
    thresholds, threshold_metrics = optimize_thresholds(best_oof, train_df)
    pred_oof = apply_thresholds(best_oof, thresholds)
    metrics = evaluate_predictions(train_df, pred_oof)
    ci = paired_bootstrap_macro(train_df, pred_oof, n_boot=1000, seed=seed)
    gold_rows = {train_candidates[i].row_idx for i, label in enumerate(y) if label == 1}
    gold_coverage_by_vertical = {}
    for vertical in VERTICALS:
        eligible_rows = [i for i, row in train_df.iterrows() if str(row["vertical"]) == vertical and str(row["target"]) != "NONE"]
        hit_rows = sum(i in gold_rows for i in eligible_rows)
        gold_coverage_by_vertical[vertical] = {
            "covered_price_chats": int(hit_rows),
            "price_chats": int(len(eligible_rows)),
            "coverage": float(hit_rows / max(1, len(eligible_rows))),
        }
    report = {
        "model_kind": model_kind,
        "n_candidates": len(train_candidates),
        "positive_candidate_rows": int(y.sum()),
        "candidate_positive_rate": float(y.mean()),
        "folds": fold_stats,
        "platt_calibration": platt,
        "thresholds": thresholds,
        "threshold_metrics": threshold_metrics,
        "oof_metrics": metrics,
        "oof_macro_f1_bootstrap_95ci": ci,
        "generator_gold_coverage": float(len(gold_rows) / max(1, (train_df["target"] != "NONE").sum())),
        "generator_gold_coverage_by_vertical": gold_coverage_by_vertical,
    }
    return oof, best_oof, report


def fit_full_and_predict(
    fit_df: pd.DataFrame,
    fit_candidates: list[Candidate],
    target_df: pd.DataFrame,
    target_candidates: list[Candidate],
    c: float = 2.0,
    seed: int = 42,
    calibration: Optional[dict[str, float]] = None,
    model_kind: str = "hybrid",
) -> tuple[pd.DataFrame, np.ndarray]:
    y = labels_for_candidates(fit_df, fit_candidates)
    if len(fit_candidates) == 0 or int(y.sum()) == 0:
        raise ValueError("Для финальной модели нет положительных примеров")
    model = make_candidate_model(model_kind, c=c, seed=seed)
    model.fit(
        [make_model_features(x, model_kind) for x in fit_candidates],
        [make_model_text(x, model_kind) for x in fit_candidates],
        y,
    )
    probs = model.predict_proba(
        [make_model_features(x, model_kind) for x in target_candidates],
        [make_model_text(x, model_kind) for x in target_candidates],
    )
    if calibration is not None and len(probs):
        probs = apply_platt_calibration(probs, calibration)
    return aggregate_chat_predictions(target_df, target_candidates, probs), probs


def check_cross_split_duplicates(
    train_messages: list[list[dict[str, Any]]],
    other_messages: list[list[dict[str, Any]]],
) -> int:
    train_hashes = {text_fingerprint(x) for x in train_messages}
    return sum(text_fingerprint(x) in train_hashes for x in other_messages)


def export_answer(test_df: pd.DataFrame, best: pd.DataFrame, thresholds: dict[str, float], out_path: Path) -> None:
    pred = apply_thresholds(best, thresholds)
    if len(pred) != len(test_df):
        raise ValueError("Число предсказаний не совпадает с числом строк test")
    if any(x == "" for x in pred):
        raise ValueError("Пустой ответ недопустим, используйте NONE")
    # Ответ, отличный от NONE, должен быть точной подстрокой одного из сообщений этого чата.
    parsed = [parse_payload(x, str(cid)) for x, cid in zip(test_df["payload"], test_df["chat_id"])]
    for i, (answer, msgs) in enumerate(zip(pred, parsed)):
        if answer != "NONE" and not any(answer in m["text"] for m in msgs):
            raise ValueError(f"Ответ не является подстрокой текста для chat_id={test_df.iloc[i]['chat_id']}: {answer!r}")
    out = pd.DataFrame({"chat_id": test_df["chat_id"].astype(str), "target_price": pred})
    out.to_csv(out_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)


def run(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train = detect_and_read_csv(Path(args.train), require_target=True)
    if len(train) != EXPECTED_SPLIT_ROWS["train"]:
        LOG.warning("По условию в train должно быть %d строк, найдено %d", EXPECTED_SPLIT_ROWS["train"], len(train))
    train_candidates, train_messages = extract_candidates(train)
    LOG.info("Загружен train: %d диалогов, %d кандидатов", len(train), len(train_candidates))
    train_eda = analyze_dataset("train", train, train_candidates, train_messages)

    val = val_candidates = val_messages = None
    val_eda = None
    if args.val:
        val = detect_and_read_csv(Path(args.val), require_target=True)
        if len(val) != EXPECTED_SPLIT_ROWS["val"]:
            LOG.warning("По условию в val должно быть %d строк, найдено %d", EXPECTED_SPLIT_ROWS["val"], len(val))
        val_candidates, val_messages = extract_candidates(val)
        LOG.info("Загружен val: %d диалогов, %d кандидатов", len(val), len(val_candidates))
        val_eda = analyze_dataset("val", val, val_candidates, val_messages)
        LOG.info("Точных совпадений диалогов между train и val: %d", check_cross_split_duplicates(train_messages, val_messages))

    write_eda_report(train_eda, val_eda, outdir)

    # Правило «максимум покупателя» оставлено как простое и понятное сравнение.
    rule_train_pred = rule_baseline_predictions(train, train_candidates)
    rule_report: dict[str, Any] = {
        "note": "Диагностика только по правилу; метрики на train считаются на тех же данных, так как у правила нет обучаемых параметров.",
        "train": evaluate_predictions(train, rule_train_pred),
    }
    pd.DataFrame({"chat_id": train["chat_id"].astype(str), "target": train["target"].astype(str), "prediction": rule_train_pred}).to_csv(
        outdir / "rule_train_predictions.csv", index=False, encoding="utf-8"
    )
    if val is not None:
        rule_val_pred = rule_baseline_predictions(val, val_candidates)
        rule_report["val"] = evaluate_predictions(val, rule_val_pred)
        pd.DataFrame({"chat_id": val["chat_id"].astype(str), "target": val["target"].astype(str), "prediction": rule_val_pred}).to_csv(
            outdir / "rule_val_predictions.csv", index=False, encoding="utf-8"
        )
    (outdir / "rule_baseline_report.json").write_text(json.dumps(rule_report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.eda_only:
        LOG.info("Анализ данных и правило завершены. Отчёты записаны в %s", outdir)
        return

    LOG.info("Модель по кандидатам: %s", args.model)
    oof_probs, best_oof, oof_report = train_oof(
        train, train_candidates, n_splits=args.folds, seed=args.seed, c=args.c,
        model_kind=args.model,
    )
    pred_oof = apply_thresholds(best_oof, oof_report["thresholds"])
    best_oof["target"] = train["target"].astype(str).to_numpy()
    best_oof["prediction"] = pred_oof
    best_oof.to_csv(outdir / "oof_predictions.csv", index=False, encoding="utf-8")
    (outdir / "oof_report.json").write_text(json.dumps(oof_report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("OOF макро-F1: %.5f (95%% бутстрэп-интервал %.5f–%.5f)",
             oof_report["oof_metrics"]["macro_f1"],
             oof_report["oof_macro_f1_bootstrap_95ci"]["low"],
             oof_report["oof_macro_f1_bootstrap_95ci"]["high"])

    val_report = None
    if val is not None:
        best_val, _ = fit_full_and_predict(
            train, train_candidates, val, val_candidates, c=args.c, seed=args.seed,
            calibration=oof_report["platt_calibration"], model_kind=args.model,
        )
        best_val["target"] = val["target"].astype(str).to_numpy()
        val_pred = apply_thresholds(best_val, oof_report["thresholds"])
        best_val["prediction"] = val_pred
        best_val.to_csv(outdir / "val_predictions.csv", index=False, encoding="utf-8")
        val_metrics = evaluate_predictions(val, val_pred)
        val_ci = paired_bootstrap_macro(val, val_pred, n_boot=1000, seed=args.seed)
        val_report = {"metrics": val_metrics, "macro_f1_bootstrap_95ci": val_ci}
        (outdir / "val_report.json").write_text(json.dumps(val_report, ensure_ascii=False, indent=2), encoding="utf-8")
        LOG.info("VAL макро-F1: %.5f (95%% бутстрэп-интервал %.5f–%.5f)",
                 val_metrics["macro_f1"], val_ci["low"], val_ci["high"])

    if args.test:
        test = detect_and_read_csv(Path(args.test), require_target=False)
        if len(test) != EXPECTED_SPLIT_ROWS["test"]:
            LOG.warning("По условию в test должно быть %d строк, найдено %d", EXPECTED_SPLIT_ROWS["test"], len(test))
        test_candidates, test_messages = extract_candidates(test)
        LOG.info("Загружен test: %d диалогов, %d кандидатов", len(test), len(test_candidates))
        if len(train) + (len(val) if val is not None else 0) > 0:
            if val is not None:
                fit_df = pd.concat([train, val], ignore_index=True)
                fit_candidates, _ = extract_candidates(fit_df)
            else:
                fit_df, fit_candidates = train, train_candidates
        best_test, _ = fit_full_and_predict(
            fit_df, fit_candidates, test, test_candidates, c=args.c, seed=args.seed,
            calibration=oof_report["platt_calibration"], model_kind=args.model,
        )
        export_answer(test, best_test, oof_report["thresholds"], outdir / "answer.csv")
        # Сохраняем диагностику для проверки; метки test не используются (их никто не читает).
        test_best = best_test.copy()
        test_best["threshold"] = test_best["vertical"].map(oof_report["thresholds"]).astype(float)
        test_best["prediction"] = apply_thresholds(test_best, oof_report["thresholds"])
        test_best.to_csv(outdir / "test_predictions_audit.csv", index=False, encoding="utf-8")
        LOG.info("Записано: %s", outdir / "answer.csv")

    experiment_log = {
        "experiment": f"candidate_{args.model}_tfidf_logreg_v2",
        "model_kind": args.model,
        "seed": args.seed,
        "folds": args.folds,
        "regularization_C": args.c,
        "candidate_features": (
            "смысловые признаки + символьный TF-IDF (2-5 грамм) + словесный TF-IDF (1-3 грамма) "
            "+ роль и значение кандидата + весь диалог с пометками ролей"
            if args.model == "hybrid" else
            "структурные признаки + символьный TF-IDF (2-5 грамм) + весь диалог с пометками ролей"
        ),
        "calibration": "калибровка Платта по OOF-вероятностям кандидатов",
        "threshold_selection": "F1 по условию задачи по OOF-предсказаниям, отдельно для каждой категории",
        "rule_baseline": rule_report,
        "oof": oof_report,
        "validation": val_report,
        "test_rows": int(len(test)) if args.test else None,
    }
    (outdir / "experiment_log.json").write_text(json.dumps(experiment_log, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("Все запрошенные этапы выполнены. Результаты: %s", outdir.resolve())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, help="путь к train.csv")
    p.add_argument("--val", default=None, help="путь к val.csv (необязательно)")
    p.add_argument("--test", default=None, help="путь к test.csv (необязательно; создаёт answer.csv)")
    p.add_argument("--outdir", default="outputs", help="папка для результатов")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--c", type=float, default=2.0, help="параметр регуляризации C у логистической регрессии")
    p.add_argument(
        "--model", choices=["baseline", "hybrid"], default="hybrid",
        help="baseline: прежняя модель на символьном TF-IDF; hybrid: символы и слова (по умолчанию)",
    )
    p.add_argument("--eda-only", action="store_true", help="только анализ данных и полнота кандидатов")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        run(args)
    except Exception as exc:
        LOG.exception("Пайплайн завершился с ошибкой: %s", exc)
        sys.exit(1)
