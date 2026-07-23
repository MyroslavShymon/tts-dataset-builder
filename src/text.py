import re
from num2words import num2words

class TextNormalizer:
    _TECH_SYMBOLS = re.compile(r"[*#@_~^<>{}\[\]|\\]")
    _MULTISPACE = re.compile(r"\s{2,}")
    _NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

    def __init__(self, lang: str = "uk"):
        self.lang = lang

    def _num2words(self, match: re.Match) -> str:
        raw = match.group(0).replace(",", ".")
        try:
            return num2words(float(raw) if "." in raw else int(raw), lang=self.lang)
        except Exception:
            return raw

    def normalize(self, text: str) -> str:
        t = self._TECH_SYMBOLS.sub("", text)
        t = self._NUMBER.sub(self._num2words, t)
        return self._MULTISPACE.sub(" ", t).strip()
