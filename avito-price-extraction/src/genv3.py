"""Генератор кандидатов v3: фрагменты прежнего генератора плюс форматы, которые он пропускал в train."""
import re
import avito_price_pipeline_semantic as P

_orig_gen = P.generate_message_spans
_orig_val = P.numeric_value

NUMX = r"(?:\d{1,7}(?:(?:[ \u00a0\u202f.,':_]| ?\. ?|, )(?:\d{3}|ООО|ооо))+|\d+(?:[.,]\d+)?)"
MULTX = (r"(?:тысяч[а-я]{0,2}|тыщ[а-я]?|тыс\.?|т\.?\s?р|тр|т|кк|к|k|миллион[а-я]{0,2}|мильон[а-я]{0,2}|"
         r"миль|млн|мил+|м|лям[а-я]{0,2}|лимон[а-я]{0,2}|штук[а-я]?)(?![а-яёa-z])")
CURX = r"(?:(?:рубл[а-я]{0,2}|руб|р|дирхам[а-я]{0,2}|тенге|сум)(?![а-яёa-z])|₽|\$|€)"
# цифры могут быть слитно написаны со словом перед ними («за15»)
CORE = re.compile(rf"(?<![\d])(?P<num>{NUMX})(?P<mult>[ \u00a0]?[.,]?[ \u00a0]?{MULTX})?"
                  rf"(?P<cur>[ \u00a0]*\.?[ \u00a0]*{CURX})?", re.I)
TAIL = re.compile(r"\s*(?:максимум|макс\b\.?|за квадрат|-ку|т\.?\s?₽|\+-|@)", re.I)
RNG = re.compile(rf"(?<![\d])\d+(?:[.,]\d+)?\s?[-–—/]\s?\d+(?:[.,]\d+)?(?:\s?{MULTX})?", re.I)
W = (r"(?:пол[ -]?(?:миллиона|ляма)|двестиписят|полтора|полторы|полтинник|сто|двести|тр[её]хсот|триста|четыреста|пятьсот|"
     r"шестьсот|семьсот|восемьсот|девятьсот|двадцать|тридцать|сорок|пятьдесят|пятьсят|писят|шестьдесят|семьдесят|"
     r"восемьдесят|девяносто|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|"
     r"восемнадцать|девятнадцать|десять|один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|пару|"
     r"единичку|тысяч[а-я]{0,2}|тыщ[а-я]?|тыс|т|миллион[а-я]{0,2}|мильон[а-я]{0,2}|лям[а-я]{0,2}|лямон|лимон)")
WRUN = re.compile(rf"(?<![а-яё]){W}(?:\s+{W})*(?:\s+(?:рубл[а-я]{{0,2}}|руб))?(?![а-яё])", re.I)

def generate(raw):
    masked = P.MASK_RE.sub(lambda m: "\x00" * len(m.group(0)), raw)
    spans = set(_orig_gen(raw))
    def add(a, b):
        piece = raw[a:b]
        lead = len(piece) - len(piece.lstrip()); piece = piece.strip()
        if piece and "\x00" not in masked[a:b]:
            spans.add((a + lead, a + lead + len(piece)))
    for m in CORE.finditer(masked):
        a = m.start()
        ends = {m.end("num")}
        if m.group("mult"): ends.add(m.end("mult"))
        if m.group("cur"): ends.add(m.end("cur"))
        for e in list(ends):
            add(a, e)
            if masked[e:e+1] == ".": add(a, e + 1)
            t = TAIL.match(masked, e)
            if t: add(a, t.end())
    for m in RNG.finditer(masked):
        add(m.start(), m.end())
    for m in WRUN.finditer(masked):
        if m.group(0).lower() != "т": add(m.start(), m.end())
    return sorted(spans, key=lambda x: (x[0], x[1] - x[0]))

def value(s):
    x = re.sub(r"(?i)ооо", "000", s.lower())
    m = re.match(rf"\s*({NUMX})\s?[.,]?\s?(т|м)(?![а-яё])(?!\.?\s?р)", x)
    if m:
        v = _orig_val(m.group(1))
        if v is not None:
            mult = 1e3 if m.group(2) == "т" else 1e6
            return v * mult if v < 10000 else v
    return _orig_val(x)

P.generate_message_spans = generate
P.numeric_value = value
