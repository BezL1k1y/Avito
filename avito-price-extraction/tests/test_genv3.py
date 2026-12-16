import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import genv3


def texts(s):
    return {s[a:b] for a, b in genv3.generate(s)}


def test_bare_t_is_thousands():
    assert "120т" in texts("отдадите за 120т?")
    assert genv3.value("120т") == 120000


def test_price_glued_to_word():
    assert "420" in texts("За420 заберу")


def test_exact_slices_only():
    s = "Бюджет 1 500 000 руб, не больше"
    assert all(t in s for t in texts(s))
