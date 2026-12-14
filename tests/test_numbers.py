from datetime import date
from decimal import Decimal

from claimcall.numbers import (find_amounts, find_carcs, find_dates, find_ids, find_rarcs, longest_id, normalize,
                               normalize_id, words_to_digits)


def test_digit_words():
    assert words_to_digits("four four one two nine oh seven") == "4412907"
    assert words_to_digits("double five oh one four two") == "550142"
    assert words_to_digits("nineteen eighty four") == "1984"
    assert words_to_digits("Oh, okay.") == "Oh, okay."


def test_cardinal_money():
    assert find_amounts("four hundred twelve dollars and fifty cents")[0][1] == Decimal("412.50")
    assert find_amounts("we paid $1,250.00")[0][1] == Decimal("1250.00")
    assert find_amounts("five cents and 3 dollars and 5 cents")[-1][1] == Decimal("3.05")


def test_dates():
    want = date(2026, 10, 3)
    for s in ["October 3rd, 2026", "October third, twenty twenty six", "10/03/2026", "the 3rd of October, 2026",
              "2026-10-03"]:
        assert find_dates(s)[0][1] == want, s


def test_codes():
    assert find_carcs("denied with reason code C O one ninety-seven") == ["CO-197"]
    assert find_carcs("C.O. 16") == ["CO-16"]
    assert find_rarcs("remark code N as in Nancy one fifteen") == ["N115"]
    assert find_rarcs("remark code MA04") == ["MA04"]
    assert find_rarcs("claim N115 was received") == []   # RARCs only in a remark-code context


def test_ids_with_letters_and_fillers():
    t = "Your reference number for today's call is R as in Robert, 4 4 7 1 9 0 2. Anything else?"
    assert find_ids(t, [r"reference\s*number"]) == ["R4471902"]
    assert find_ids("the reference number is A, five, two, seven, five", [r"reference\s*number"]) == ["A5275"]
    assert longest_id("No, it's 4 4 1 2 9 0 1.") == "4412901"
    assert normalize_id("r-447 1902") == "R4471902"


def test_phonetic_only_when_example_matches():
    assert normalize("I like Pizza") == "I like Pizza"
    assert normalize("B as in Boy 7") == "B 7"
