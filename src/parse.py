from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

import numpy as np

from src.config import CSV_COLUMNS, QR_FIELD_ALIASES


PRICE_RE = re.compile(r"(?<!\d)(\d{1,5})[\s,.](\d{2})(?!\d)")
PRICE_SPLIT_RE = re.compile(r"(?<!\d)(\d{1,5})\s+(?:руб|р|₽)\s*(\d{2})(?!\d)", re.IGNORECASE)
DATE_RE = re.compile(r"(\d{2}[./-]\d{2}[./-]\d{2,4}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)")
BARCODE_RE = re.compile(r"(?<!\d)(\d{8,14})(?!\d)")
SKU_RE = re.compile(r"(?:арт\.?|артикул|sku|id\s*sku|код\s*товара)[:\s№-]*(\d{3,})", re.IGNORECASE)
DISCOUNT_RE = re.compile(r"(\d{1,3})\s*%")
CODE_RE = re.compile(r"(?:код|zone|зона)[:\s№-]*([A-Za-zА-Яа-я0-9_-]{2,})", re.IGNORECASE)


def empty_row(filename: str) -> dict[str, str]:
    return {col: "" for col in CSV_COLUMNS} | {"filename": filename}


def parse_text_fields(text: str, filename: str) -> dict[str, str]:
    row = empty_row(filename)
    normalized = normalize_text(text)
    lines = [line.strip(" -:;|") for line in normalized.splitlines() if line.strip(" -:;|")]

    prices = extract_prices(normalized)
    prices = sorted(prices, key=lambda x: float(x), reverse=True)

    if prices:
        row["price_default"] = prices[0]
    if len(prices) >= 2:
        row["price_card"] = prices[1]
    if len(prices) >= 3:
        row["price_discount"] = prices[2]

    barcode = first_match(BARCODE_RE, normalized)
    if barcode:
        row["barcode"] = barcode

    sku = first_match(SKU_RE, normalized)
    if sku:
        row["id_sku"] = sku

    date = first_match(DATE_RE, normalized)
    if date:
        row["print_datetime"] = date

    discount = first_match(DISCOUNT_RE, normalized)
    if discount:
        row["discount_amount"] = discount + "%"

    code = first_match(CODE_RE, normalized)
    if code:
        row["code"] = code

    row["product_name"] = guess_product_name(lines)
    row["additional_info"] = guess_additional_info(lines)
    row["special_symbols"] = guess_special_symbols(normalized)
    return row


def parse_qr_fields(qr_text: str) -> dict[str, str]:
    result = {field: "" for field in QR_FIELD_ALIASES}
    if not qr_text:
        return result

    data = parse_qr_payload(qr_text)
    for output_field, aliases in QR_FIELD_ALIASES.items():
        for alias in aliases:
            if alias in data and data[alias]:
                result[output_field] = data[alias]
                break
    return result


def parse_qr_payload(qr_text: str) -> dict[str, str]:
    text = qr_text.strip()
    parsed: dict[str, str] = {}

    try:
        url = urlparse(text)
        if url.query:
            qs = parse_qs(url.query)
            for k, v in qs.items():
                if v:
                    parsed[k] = v[0]
    except Exception:
        pass

    for key, value in re.findall(r"([A-Za-z0-9_]+)\s*[:=]\s*([^;&,\s{}]+)", text):
        parsed[key] = value.strip('"')

    for part in re.split(r"[;&]", text):
        if "=" in part:
            k, v = part.split("=", 1)
            parsed[k.strip()] = v.strip()

    return parsed


def normalize_text(text: str) -> str:
    replacements = {
        "\r": "\n",
        "₽": " руб ",
        "р.": " руб ",
        "руб.": " руб ",
        "Р.": " руб ",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_prices(text: str) -> list[str]:
    prices = []

    for pattern in [PRICE_RE, PRICE_SPLIT_RE]:
        for rub, kop in pattern.findall(text):
            try:
                value = f"{int(rub)}.{kop}"
            except ValueError:
                continue
            if value not in prices:
                prices.append(value)

    # Fallback: иногда OCR видит цену как 4-6 цифр подряд: 12999 -> 129.99 или 1299.9.
    for token in re.findall(r"(?<!\d)(\d{3,6})(?!\d)", text):
        if token.startswith("20") and len(token) in (4, 6):
            continue
        if len(token) >= 4:
            value = f"{int(token[:-2])}.{token[-2:]}"
            number = float(value)
            if 1 <= number <= 99999 and value not in prices:
                prices.append(value)

    return prices


def first_match(pattern: re.Pattern, text: str) -> str:
    m = pattern.search(text)
    if not m:
        return ""
    return m.group(1)


def guess_product_name(lines: list[str]) -> str:
    bad_words = (
        "руб", "цена", "скид", "арт", "штрих", "код", "%", "карта", "лента",
        "дата", "печати", "товар", "акция", "выгода", "quality", "seen"
    )
    candidates = []
    for line in lines:
        low = line.lower()
        if any(word in low for word in bad_words):
            continue
        if PRICE_RE.search(line) or BARCODE_RE.search(line) or DATE_RE.search(line):
            continue
        if is_gibberish_product(line):
            continue
        candidates.append(line)

    if not candidates:
        return ""
    return max(candidates[:8], key=lambda x: (sum(ch.isalpha() for ch in x), len(x)))


def is_gibberish_product(line: str) -> bool:
    clean = line.strip()
    if len(clean) < 5:
        return True

    letters = [ch for ch in clean.lower() if ch.isalpha()]
    if len(letters) < 4:
        return True

    punct_ratio = sum((not ch.isalnum() and not ch.isspace()) for ch in clean) / max(len(clean), 1)
    if punct_ratio > 0.22:
        return True

    words = [w for w in re.split(r"\s+", clean) if w]
    # Одиночные латинские/мусорные слова часто были ложными: Ita.com, Dxpunen.
    if len(words) == 1 and len(clean) < 9:
        vowels = sum(ch in "аеёиоуыэюяaeiou" for ch in letters)
        if vowels / max(len(letters), 1) < 0.28:
            return True

    return False


def guess_additional_info(lines: list[str]) -> str:
    selected = []
    for line in lines:
        low = line.lower()
        if any(token in low for token in ["акция", "карта", "лент", "период", "до ", "выгода", "скид"]):
            selected.append(line)
    return " | ".join(selected[:4])


def guess_special_symbols(text: str) -> str:
    low = text.lower()
    if "скид" in low or "%" in low or "акци" in low:
        return "акция"
    if "карта" in low:
        return "карта"
    if "опт" in low:
        return "опт"
    return ""


def estimate_color(crop_bgr: np.ndarray) -> str:
    if crop_bgr.size == 0:
        return ""

    pixels = crop_bgr.reshape(-1, 3)
    mean_bgr = pixels.mean(axis=0)
    b, g, r = mean_bgr

    if r > 178 and g > 178 and b > 178:
        return "white"
    if r > g * 1.2 and r > b * 1.2:
        return "red"
    if g > r * 1.15 and g > b * 1.15:
        return "green"
    if b > r * 1.15 and b > g * 1.15:
        return "blue"
    if r > 150 and g > 130 and b < 115:
        return "yellow"
    return "mixed"


def is_meaningful_row(row: dict[str, str], allow_weak_product: bool = False) -> bool:
    strong_fields = [
        "price_default", "price_card", "price_discount", "barcode", "discount_amount",
        "id_sku", "print_datetime", "qr_code_barcode", "price1_qr", "price2_qr",
        "price3_qr", "price4_qr", "action_price_qr", "action_code_qr",
    ]
    if any(row.get(field) for field in strong_fields):
        return True

    product = row.get("product_name", "").strip()
    if not product:
        return False

    if allow_weak_product:
        return not is_gibberish_product(product)

    # Без цены/QR оставляем только достаточно похожее на настоящее название товара.
    words = [w for w in re.split(r"\s+", product) if w]
    return len(words) >= 2 and len(product) >= 12 and not is_gibberish_product(product)
