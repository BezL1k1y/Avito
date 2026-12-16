import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avito_price_pipeline_semantic import generate_message_spans, numeric_value


def texts(s):
    return {s[a:b] for a, b in generate_message_spans(s)}


def test_numeric_formats_and_exact_slices():
    s = "Могу за 1 800 000, 160к или 1500 руб."
    found = texts(s)
    assert "1 800 000" in found
    assert "160к" in found
    assert "1500 руб." in found or "1500 руб" in found


def test_reverse_multiplier():
    s = "Бюджет тысяч 5"
    assert "тысяч 5" in texts(s)


def test_range_and_punctuation_variants():
    found = texts("Могу предложить 200-300к. За 5 000 рублей.")
    assert "300к" in found
    assert "5 000 рублей" in found


def test_placeholders_and_unicode_escape_are_masked():
    s = r"<PERSON_NAME-#83> \\uD83E цена 5000"
    found = texts(s)
    assert "83" not in found
    assert "D83E" not in found
    assert "5000" in found


def test_word_amount():
    s = "Отдам за полтора миллиона или пятьсот"
    found = texts(s)
    assert any("полтора миллиона" in x for x in found)
    assert "пятьсот" in found
    assert "миллион двести" in texts("за миллион двести")
    assert "два с половиной" in texts("предложу два с половиной")
    assert "сто двадцать тысяч" in texts("бюджет сто двадцать тысяч")
    assert "два миллиона сто тысяч" in texts("два миллиона сто тысяч")
    assert "две тысячи пятьсот" in texts("две тысячи пятьсот")


def test_numeric_value():
    assert numeric_value("1 800 000") == 1800000
    assert numeric_value("160к") == 160000
    assert numeric_value("1.800") == 1800
    assert numeric_value("тысяч 5") == 5000
    assert numeric_value("косарь") == 1000
    assert numeric_value("сотка") == 100000
    assert numeric_value("полтора миллиона") == 1500000
    assert numeric_value("миллион двести") == 1200000
    assert numeric_value("1 миллион 200 тысяч") == 1200000
    assert numeric_value("два с половиной") == 2.5
    assert numeric_value("160кк") == 160000000
    assert numeric_value("полмиллиона") == 500000
    assert numeric_value("сто двадцать тысяч") == 120000
    assert numeric_value("два миллиона сто тысяч") == 2100000
    assert numeric_value("две тысячи пятьсот") == 2500
