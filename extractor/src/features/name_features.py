"""Package-name similarity features."""
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein

_QWERTY = {
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy",
    "y": "tghu", "u": "yhji", "i": "ujko", "o": "iklp", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc",
    "g": "ftyhbv", "h": "gyujnb", "j": "huikmn", "k": "jiolm",
    "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv",
    "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

_KEYS = (
    "name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
    "name_keyboard_typo", "name_contains_popular", "name_length",
    "name_digit_hyphen_ratio",
)


def _trigrams(value):
    return {value[i:i + 3] for i in range(max(0, len(value) - 2))}


def _jaccard(a, b):
    left, right = _trigrams(a), _trigrams(b)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _keyboard_substitution(name, candidate):
    if len(name) != len(candidate):
        return False
    differences = [(a, b) for a, b in zip(name.lower(), candidate.lower()) if a != b]
    return len(differences) == 1 and differences[0][1] in _QWERTY.get(differences[0][0], "")


def extract_name(package_name, popular_names) -> dict:
    if not popular_names:
        return dict.fromkeys(_KEYS)
    popular = list(popular_names)
    best = process.extractOne(package_name, popular, scorer=DamerauLevenshtein.distance, score_cutoff=None)
    candidate, distance = best[0], int(best[1])
    denom = max(len(package_name), len(candidate), 1)
    return {
        "name_min_levenshtein": distance,
        "name_norm_levenshtein": distance / denom,
        "name_jaccard_max": max(_jaccard(package_name, value) for value in popular),
        "name_keyboard_typo": distance == 1 and _keyboard_substitution(package_name, candidate),
        "name_contains_popular": any(value in package_name and value != package_name for value in popular),
        "name_length": len(package_name),
        "name_digit_hyphen_ratio": sum(c.isdigit() or c in "-_" for c in package_name) / max(len(package_name), 1),
    }
