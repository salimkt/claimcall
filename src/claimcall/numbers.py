"""Spoken-number normalisation for phone transcripts.

Phone ASR writes the same value many ways: "4412907", "4 4 1 2 9 0 7",
"four four one two nine oh seven", "forty-four twelve nine oh seven". Payer reps
spell letters ("R as in Robert") and read money and dates aloud. Everything the
agent extracts, and everything the grounding check verifies, goes through here.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

UNITS = {"zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9}
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
            "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
            "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30}
REPEAT = {"double": 2, "triple": 3}
ONES_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
_MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

_WORD = re.compile(r"[A-Za-z]+")
_SEP = re.compile(r"^[\s,\-]*$")


def _suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _is_num_word(w: str) -> bool:
    return w in UNITS or w in TEENS or w in TENS or w in SCALES or w in ORDINALS or w in REPEAT


def _convert_run(words: list[str]) -> str:
    """Convert a run of number words. Cardinal if it has a scale word, else digit sequence."""
    if any(w in SCALES for w in words):
        total, cur = 0, 0
        for w in words:
            if w in UNITS:
                cur += UNITS[w]
            elif w in TEENS:
                cur += TEENS[w]
            elif w in TENS:
                cur += TENS[w]
            elif w == "hundred":
                cur = max(cur, 1) * 100
            elif w in ("thousand", "million"):
                total += max(cur, 1) * SCALES[w]
                cur = 0
            elif w in ORDINALS:
                n = total + cur + ORDINALS[w]
                return f"{n}{_suffix(n)}"
        return str(total + cur)
    out, i = [], 0
    while i < len(words):
        w = words[i]
        nxt = words[i + 1] if i + 1 < len(words) else None
        if w in REPEAT and nxt in UNITS:
            out.append(str(UNITS[nxt]) * REPEAT[w])
            i += 2
            continue
        if w in TENS and nxt in UNITS and UNITS[nxt] > 0 and nxt not in ("o", "oh"):
            out.append(str(TENS[w] + UNITS[nxt]))
            i += 2
            continue
        if w in TENS and nxt in ORDINALS and ORDINALS[nxt] < 10:
            n = TENS[w] + ORDINALS[nxt]
            out.append(f"{n}{_suffix(n)}")
            i += 2
            continue
        if w in ORDINALS:
            n = ORDINALS[w]
            out.append(f"{n}{_suffix(n)}")
        elif w in TENS:
            out.append(str(TENS[w]))
        elif w in TEENS:
            out.append(str(TEENS[w]))
        elif w in UNITS:
            out.append(str(UNITS[w]))
        i += 1
    return "".join(out)


def words_to_digits(text: str) -> str:
    """Replace runs of spoken number words with digits, leaving everything else intact.

    >>> words_to_digits("check number four four one two nine oh seven")
    'check number 4412907'
    >>> words_to_digits("four hundred twelve dollars and fifty cents")
    '412 dollars and 50 cents'
    """
    toks = list(_WORD.finditer(text))
    out, last, i = [], 0, 0
    while i < len(toks):
        w = toks[i].group(0).lower()
        is_zero_word = w in ("o", "oh") and toks[i].group(0) != "O"
        if not _is_num_word(w) or (w in ("o", "oh") and not is_zero_word):
            i += 1
            continue
        if w in ("o", "oh"):  # "oh" is zero only next to other numbers
            prev_num = i > 0 and _is_num_word(toks[i - 1].group(0).lower()) and _SEP.match(text[toks[i - 1].end():toks[i].start()])
            next_num = (i + 1 < len(toks) and _is_num_word(toks[i + 1].group(0).lower())
                        and _SEP.match(text[toks[i].end():toks[i + 1].start()]))
            if not (prev_num or next_num):
                i += 1
                continue
        if w in REPEAT and not (i + 1 < len(toks) and toks[i + 1].group(0).lower() in UNITS):
            i += 1
            continue
        j = i
        run = [w]
        while j + 1 < len(toks):
            gap = text[toks[j].end():toks[j + 1].start()]
            nw = toks[j + 1].group(0).lower()
            if run[-1] in ORDINALS:
                break
            if nw == "and" and run[-1] in SCALES and j + 2 < len(toks) \
                    and toks[j + 2].group(0).lower() in (UNITS | TEENS | TENS) and _SEP.match(gap):
                j += 1
                continue
            if not _SEP.match(gap) or not _is_num_word(nw):
                break
            if nw == "o" and toks[j + 1].group(0) == "O":
                break
            run.append(nw)
            j += 1
        # strip a dangling "and" that may have been skipped
        out.append(text[last:toks[i].start()])
        out.append(_convert_run([r for r in run if r != "and"]))
        last = toks[j].end()
        i = j + 1
    out.append(text[last:])
    return "".join(out)


_PHONETIC = re.compile(r"\b([A-Za-z])\s*,?\s+(as in|like|for)\s+([A-Z][a-z]+)\b")


def normalize_phonetic(text: str) -> str:
    """'R as in Robert' -> 'R' (only when the example word starts with the letter)."""
    def sub(m: re.Match) -> str:
        if m.group(3)[0].upper() != m.group(1).upper():
            return m.group(0)
        return m.group(1).upper()
    return _PHONETIC.sub(sub, text)


def normalize(text: str) -> str:
    return words_to_digits(normalize_phonetic(text))


def id_stream(text: str) -> str:
    """All letters/digits of a normalised utterance, upper-cased, separators removed."""
    return re.sub(r"[^A-Z0-9]", "", normalize(text).upper())


def digits_of(text: str) -> str:
    return re.sub(r"\D", "", normalize(text))


_ID_TOKEN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_ID_FILLER = {"is", "it's", "its", "it", "s", "number", "the", "will", "be", "was", "that's", "thats",
              "that", "of", "your", "for", "this", "call", "i", "have", "it'll", "#", ":", "no", "num",
              "today", "todays", "call's"}


def _digits_follow(toks: list[str], j: int) -> bool:
    while j < len(toks) and toks[j] in (",", "-", "."):
        j += 1
    return j < len(toks) and bool(re.fullmatch(r"\d+", toks[j]))


def read_id_after(text: str, start: int, min_digits: int = 4) -> str | None:
    """Read an identifier (digits plus spelled capital letters) starting at char offset `start`."""
    toks = _ID_TOKEN.findall(text[start:])
    got: list[str] = []
    i = 0
    while i < len(toks) and not got and (toks[i] == "'" or toks[i].lower().strip("'") in _ID_FILLER):
        i += 1
    while i < len(toks):
        t = toks[i]
        if re.fullmatch(r"\d+", t):
            got.append(t)
        elif re.fullmatch(r"[A-Z]{1,3}\d+[A-Z0-9]*|\d+[A-Z]+[A-Z0-9]*", t):
            got.append(t)
        elif re.fullmatch(r"[A-Z]", t) and (t not in ("I", "A") or _digits_follow(toks, i + 1)):
            got.append(t)
        elif re.fullmatch(r"[A-Z]{2}", t) and i + 1 < len(toks) and re.fullmatch(r"\d+", toks[i + 1]):
            got.append(t)
        elif t in ("-", ",", ".") and got and i + 1 < len(toks) and re.fullmatch(r"[A-Z0-9]+", toks[i + 1]) \
                and not re.fullmatch(r"[A-Z][a-z]+", toks[i + 1]):
            pass
        elif t.lower() == "dash" and got:
            pass
        else:
            break
        i += 1
    val = "".join(got).upper()
    return val if sum(c.isdigit() for c in val) >= min_digits else None


def find_ids(text: str, keywords: list[str], min_digits: int = 4) -> list[str]:
    """Identifiers that follow any of `keywords` (regex fragments) in a normalised utterance."""
    norm = normalize(text)
    found = []
    for kw in keywords:
        for m in re.finditer(kw, norm, flags=re.I):
            v = read_id_after(norm, m.end(), min_digits)
            if v and v not in found:
                found.append(v)
    return found


def longest_id(text: str, min_digits: int = 4) -> str | None:
    """Longest digit/letter run in an utterance (for bare answers like "It's 4 4 1 2 9")."""
    norm = normalize(text)
    best = None
    for m in re.finditer(r"[A-Z0-9]", norm):
        if m.start() > 0 and re.match(r"[A-Za-z0-9]", norm[m.start() - 1]):
            continue
        v = read_id_after(norm, m.start(), min_digits)
        if v and (best is None or len(v) > len(best)):
            best = v
    return best


_MONEY_DOLLAR = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?")
_MONEY_WORDS = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?\s*dollars?(?:\s*(?:and\s*)?(\d{1,2})\s*cents?)?", re.I)


def find_amounts(text: str) -> list[tuple[int, Decimal]]:
    """(char offset, amount) for every money mention in a normalised utterance."""
    norm = normalize(text)
    out: list[tuple[int, Decimal]] = []
    taken: list[tuple[int, int]] = []
    for m in _MONEY_DOLLAR.finditer(norm):
        cents = (m.group(2) or "0").ljust(2, "0")
        out.append((m.start(), Decimal(m.group(1).replace(",", "")) + Decimal(cents) / 100))
        taken.append(m.span())
    for m in _MONEY_WORDS.finditer(norm):
        if any(a <= m.start() < b for a, b in taken):
            continue
        cents = (m.group(2) or "").ljust(2, "0") if m.group(2) else (m.group(3) or "0").zfill(2)
        out.append((m.start(), Decimal(m.group(1).replace(",", "")) + Decimal(cents) / 100))
    return sorted(((p, a.quantize(Decimal("0.01"))) for p, a in out), key=lambda x: x[0])


def parse_amount(value) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, (int, float, Decimal)):
        return Decimal(str(value)).quantize(Decimal("0.01"))
    s = str(value).strip()
    am = find_amounts(s)
    if am:
        return am[0][1].quantize(Decimal("0.01"))
    try:
        return Decimal(s.replace(",", "").replace("$", "")).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def _month(s: str) -> int:
    s = s.lower()[:3]
    return [m[:3] for m in MONTHS].index(s) + 1


_DATE_MDY_WORDS = re.compile(_MONTH_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.I)
_DATE_DMY_WORDS = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+of\s+" + _MONTH_RE + r",?\s+(\d{4})", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})\b")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def find_dates(text: str) -> list[tuple[int, date]]:
    norm = normalize(text)
    out = []
    for m in _DATE_MDY_WORDS.finditer(norm):
        out.append((m.start(), (int(m.group(3)), _month(m.group(1)), int(m.group(2)))))
    for m in _DATE_DMY_WORDS.finditer(norm):
        out.append((m.start(), (int(m.group(3)), _month(m.group(2)), int(m.group(1)))))
    for m in _DATE_ISO.finditer(norm):
        out.append((m.start(), (int(m.group(1)), int(m.group(2)), int(m.group(3)))))
    for m in _DATE_NUM.finditer(norm):
        out.append((m.start(), (int(m.group(3)), int(m.group(1)), int(m.group(2)))))
    res = []
    for pos, (y, mo, d) in sorted(out):
        try:
            res.append((pos, date(y, mo, d)))
        except ValueError:
            continue
    return res


def parse_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    ds = find_dates(str(value))
    return ds[0][1] if ds else None


_G = r"[.\-\s]{0,3}"
_CARC = re.compile(rf"\b(C{_G}O|P{_G}R|O{_G}A|P{_G}I|C{_G}R)\.?\s*[-–:]?\s*(\d{{1,3}})\b", re.I)
_CARC_BARE = re.compile(r"(?:reason|denial|adjustment|carc)\s+code\s*(?:is|of|was)?\s*(\d{1,3})\b", re.I)
_RARC = re.compile(r"\b(M\.?\s?A|M|N)\s*-?\s*(\d{1,3})\b")


def find_carcs(text: str) -> list[str]:
    norm = normalize(text)
    codes = []
    for m in _CARC.finditer(norm):
        grp = re.sub(r"[^A-Za-z]", "", m.group(1)).upper()
        codes.append(f"{grp}-{int(m.group(2))}")
    if not codes:
        for m in _CARC_BARE.finditer(norm):
            grp = "PR" if re.search(r"patient responsibility", norm, re.I) else "CO"
            codes.append(f"{grp}-{int(m.group(1))}")
    return list(dict.fromkeys(codes))


def find_rarcs(text: str) -> list[str]:
    norm = normalize(text)
    m0 = re.search(r"remark|rarc", norm, re.I)
    if not m0:
        return []
    codes = []
    for m in _RARC.finditer(norm[m0.start():]):
        grp = re.sub(r"[^A-Za-z]", "", m.group(1)).upper()
        num = str(int(m.group(2)))
        codes.append(f"{grp}{num.zfill(2) if grp == 'MA' else num}")
    return list(dict.fromkeys(codes))


def normalize_carc(code: str) -> str | None:
    c = find_carcs(code)
    return c[0] if c else None


def normalize_rarc(code: str) -> str | None:
    c = find_rarcs("remark " + code)
    return c[0] if c else None


def normalize_id(value) -> str | None:
    if value is None:
        return None
    v = re.sub(r"[^A-Z0-9]", "", normalize(str(value)).upper())
    return v or None


# ---- rendering (used by the simulator and the agent's own speech) -------------------------

def spaced_digits(s: str) -> str:
    return " ".join(s)


def digit_words(s: str, oh: bool = True) -> str:
    return " ".join(("oh" if (c == "0" and oh) else ONES_WORDS[int(c)]) if c.isdigit() else c for c in s)


def say_date(d: date) -> str:
    return f"{MONTHS[d.month - 1].capitalize()} {d.day}, {d.year}"


def say_money(a: Decimal) -> str:
    return f"${a:,.2f}"


def cardinal_words(n: int) -> str:
    if n < 10:
        return ONES_WORDS[n]
    if n < 20:
        return [k for k, v in TEENS.items() if v == n][0]
    if n < 100:
        t = [k for k, v in TENS.items() if v == n // 10 * 10][0]
        return t + ("" if n % 10 == 0 else "-" + ONES_WORDS[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES_WORDS[n // 100] + " hundred" + ("" if rest == 0 else " " + cardinal_words(rest))
    rest = n % 1000
    return cardinal_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + cardinal_words(rest))


def money_words(a: Decimal) -> str:
    dollars = int(a)
    cents = int((a - dollars) * 100)
    s = f"{cardinal_words(dollars)} dollars"
    return s + (f" and {cardinal_words(cents)} cents" if cents else "")


def date_words(d: date) -> str:
    ordinal = {v: k for k, v in ORDINALS.items()}
    day = ordinal.get(d.day) or (cardinal_words(d.day // 10 * 10) + "-" + ordinal[d.day % 10])
    yr = f"{cardinal_words(d.year // 100)} {cardinal_words(d.year % 100)}"
    return f"{MONTHS[d.month - 1].capitalize()} {day}, {yr}"
