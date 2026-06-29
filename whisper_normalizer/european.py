"""Text normalizer for 17 European languages (the European subset of languages
supported by Qwen3-ASR 1.7B).

Supported languages: de, fr, es, pt, it, ru, tr, nl, sv, da, fi, pl, cs, el, hu,
mk, ro. English has its own deeper normalizer in ``whisper_normalizer.english``.

The class aims for the same depth as :class:`EnglishTextNormalizer`:

    1.  lowercase
    2.  remove text inside brackets/parentheses
    3.  remove filler words (hm, äh, eh, ...)
    4.  strip whitespace before apostrophes and normalize curly apostrophes
    5.  expand language-specific contractions (``l'eau`` -> ``l eau``,
        ``gibt's`` -> ``gibt es``, ``c'est`` -> ``c est``)
    6.  expand language-specific title abbreviations (``hr.`` -> ``herr``,
        ``sr.`` -> ``senor``, ``др.`` -> ``доктор``)
    7.  remove commas between digits
    8.  remove periods not followed by a digit
    9.  strip symbols and diacritics (keeping ``.%$¢€£``)
    10. convert spelled-out numbers to digits when ``text_to_num`` supports
        the language (de, fr, es, pt, it, nl); other languages skip this step
    11. strip trailing currency/percent symbols not adjacent to digits
    12. collapse whitespace

Rule dictionaries live in ``whisper_normalizer/normalizers/qwen/{lang}.json``
so contributors can refine a single language without touching Python.
"""

# %% auto 0
__all__ = ["SUPPORTED_LANGUAGES", "TEXT2NUM_LANGUAGES", "EuropeanTextNormalizer"]

import json
import re
import unicodedata
from importlib.resources import files

from .basic import remove_symbols_and_diacritics


SUPPORTED_LANGUAGES = frozenset(
    {
        "de", "fr", "es", "pt", "it", "ru", "tr", "nl",
        "sv", "da", "no", "fi", "pl", "cs", "el", "hu", "mk", "ro",
    }
)

TEXT2NUM_LANGUAGES = frozenset(
    {"de", "fr", "es", "pt", "it", "nl"}
)


class EuropeanTextNormalizer:
    """Normalize text for any of the 17 supported European languages.

    Pass the two-letter language code on construction; raises ``ValueError``
    for unsupported codes.

    Example::

        >>> from whisper_normalizer.european import EuropeanTextNormalizer
        >>> EuropeanTextNormalizer("fr")("Vingt-cinq chats, c'est énorme!")
        '25 chats c est enorme'
    """

    def __init__(self, lang: str):
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Language {lang!r} is not supported. Supported: "
                f"{sorted(SUPPORTED_LANGUAGES)}"
            )
        self.lang = lang

        rules_path = files("whisper_normalizer").joinpath(
            f"normalizers/european/{lang}.json"
        )
        with open(rules_path, "r", encoding="utf-8") as fh:
            rules = json.load(fh)

        self.fillers = rules.get("fillers", [])
        self.contractions = rules.get("contractions", {})
        self.abbreviations = rules.get("abbreviations", {})

        self.ignore_pattern = (
            r"\b(?:" + "|".join(re.escape(w) for w in self.fillers) + r")\b"
            if self.fillers
            else None
        )

        # Build single-pass regexes for contractions/abbreviations so a
        # replacement can't retrigger a later rule (German ``usw`` ->
        # ``und so weiter`` then ``so`` -> ``siehe oben``). Longer patterns
        # come first so ``prof.ssa`` beats ``prof``.
        self._contractions_re, self._contractions_sub = self._build_regex(
            self.contractions
        )
        self._abbrev_re, self._abbrev_sub = self._build_regex(self.abbreviations)

        self._alpha2digit = None
        if lang in TEXT2NUM_LANGUAGES:
            try:
                from text_to_num import alpha2digit
                self._alpha2digit = alpha2digit
            except ImportError:
                pass

        # Per-language spelled-out number parser (for languages text2num
        # does not support). Data lives in the JSON "numbers" section.
        num_data = rules.get("numbers")
        if num_data:
            self._num_words = num_data.get("words", {})
            self._num_hundreds = num_data.get("hundreds", {})
            self._num_multipliers = num_data.get("multipliers", {})
            self._num_connectors = set(num_data.get("connectors", []))
            self._num_standalone = set(num_data.get("standalone_ones", []))
            self._has_num_parser = True
        else:
            self._has_num_parser = False

    @staticmethod
    def _build_regex(mapping: dict):
        if not mapping:
            return None, None
        items = sorted(mapping.items(), key=lambda kv: -len(kv[0]))
        groups = []
        replacements = {}
        for i, (pat, rep) in enumerate(items):
            name = f"_g{i}"
            groups.append(f"(?P<{name}>{pat})")
            replacements[name] = rep
        compiled = re.compile("|".join(groups))

        def sub(match):
            for name, rep in replacements.items():
                if match.group(name) is not None:
                    return rep
            return match.group(0)

        return compiled, sub

    def _parse_number_run(self, tokens, start):
        """Consume tokens[start:] as a spelled-out number; return (value, end).

        Returns ``(None, start)`` if tokens[start] doesn't start a number.
        """
        words = self._num_words
        hundreds = self._num_hundreds
        multipliers = self._num_multipliers
        connectors = self._num_connectors

        def is_num(tok):
            return tok in words or tok in hundreds or tok in multipliers

        if not is_num(tokens[start]):
            return None, start

        total = 0          # completed multiplier-group sums
        sub = 0            # tens+ones within current group
        hundred_value = 0  # hundreds within current group
        i = start
        last_was_connector = False
        consumed = 0

        while i < len(tokens):
            t = tokens[i]
            if t in words:
                v = words[t]
                # Accumulate only if the new token lives in a strictly lower
                # positional slot than what's in ``sub`` (e.g. tens 20-90 then
                # ones 1-9). Blocks "twenty thirty" and "tjugofem tjugofem".
                if sub:
                    if v < 10:
                        # Allow ones after a round tens/hundreds-less value:
                        # 20-90 ("twenty five" -> 25) or Turkish-style
                        # 10 + digit ("on sekiz" -> 18).
                        if not (10 <= sub <= 90 and sub % 10 == 0):
                            break
                    else:
                        break
                sub += v
                consumed += 1
                last_was_connector = False
            elif t in hundreds:
                hval = hundreds[t]
                if hval == 100:
                    hundred_value += (sub or 1) * 100
                    sub = 0
                else:
                    hundred_value += hval
                consumed += 1
                last_was_connector = False
            elif t in multipliers:
                mval = multipliers[t]
                subtotal = hundred_value + sub
                if subtotal == 0:
                    subtotal = 1
                total += subtotal * mval
                sub = 0
                hundred_value = 0
                consumed += 1
                last_was_connector = False
            elif (
                t in connectors
                and consumed
                and not last_was_connector
                and i + 1 < len(tokens)
                and is_num(tokens[i + 1])
            ):
                last_was_connector = True
            else:
                break
            i += 1

        if last_was_connector:
            # rewind the dangling connector
            i -= 1

        if consumed == 0:
            return None, start
        return total + hundred_value + sub, i

    def _convert_spelled_numbers(self, s: str) -> str:
        # Treat common punctuation as token separators so ``optsprezece,`` or
        # ``uno;`` still match dictionary entries. These characters are about
        # to be stripped by remove_symbols_and_diacritics anyway.
        s = re.sub(r"[,;:!?()«»„“”\"]", " ", s)
        tokens = s.split()
        if not tokens:
            return s
        out = []
        i = 0
        while i < len(tokens):
            value, j = self._parse_number_run(tokens, i)
            if value is not None and j > i:
                out.append(str(value))
                i = j
            else:
                out.append(tokens[i])
                i += 1
        return " ".join(out)

    def __call__(self, s: str) -> str:
        s = s.lower()
        # Python's str.lower() turns Turkish "İ" into "i" + U+0307 (combining
        # dot above). Strip the dangling combining dot so ``iki`` still
        # matches our dictionaries before diacritic stripping runs.
        s = s.replace("\u0307", "")

        # Drop invisible/format chars before any word matching so a stray
        # zero-width char can't break a contraction/filler/number match.
        # Cf = soft hyphen, ZWSP/ZWNJ/ZWJ, BOM, bidi marks -> remove (join);
        # Cc = control chars (incl. newlines/tabs) -> space, collapsed later.
        # NBSP (Zs) is handled downstream: NFKD maps it to a normal space.
        s = "".join(
            ""
            if unicodedata.category(c) == "Cf"
            else " " if unicodedata.category(c) == "Cc" else c
            for c in s
        )

        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)
        s = re.sub(r"\(([^)]+?)\)", "", s)

        if self.ignore_pattern:
            s = re.sub(self.ignore_pattern, "", s)

        s = s.replace("\u2019", "'").replace("\u02bc", "'")
        s = re.sub(r"\s+'", "'", s)

        if self._contractions_re is not None:
            s = self._contractions_re.sub(self._contractions_sub, s)
        if self._abbrev_re is not None:
            s = self._abbrev_re.sub(self._abbrev_sub, s)

        s = re.sub(r"(\d),(\d)", r"\1\2", s)
        s = re.sub(r"\.([^0-9]|$)", r" \1", s)

        # Convert spelled-out numbers BEFORE stripping diacritics so the
        # parser still sees properly-accented input (``pięćdziesiąt``,
        # ``ötvenöt``). Prefer text2num where available; otherwise use the
        # per-language JSON-driven parser.
        if self._alpha2digit is not None:
            try:
                s = self._alpha2digit(s, self.lang)
            except Exception:
                pass
        elif self._has_num_parser:
            s = self._convert_spelled_numbers(s)

        s = remove_symbols_and_diacritics(s, keep=".%$¢€£")

        s = re.sub(r"[.$¢€£]([^0-9])", r" \1", s)
        s = re.sub(r"([^0-9])%", r"\1 ", s)

        s = re.sub(r"\s+", " ", s).strip()
        return s
