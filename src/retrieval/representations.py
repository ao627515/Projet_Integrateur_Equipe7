"""Construction des représentations textuelles sans fuite d'information."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from nltk.stem.snowball import SnowballStemmer

from src.common.text import FRENCH_STOPWORDS, strip_french_accents, tokenize
from src.retrieval.base import QueryInput

_STEMMER = SnowballStemmer("french")

# Champs strictement issus du texte officiel du Code (aucune annotation QA)
ALLOWED_ARTICLE_FIELDS = frozenset({"numero", "titre", "chapitre", "section", "texte"})

# Champs interdits au moment de la prédiction (vérité terrain ou métadonnées d'évaluation)
FORBIDDEN_QA_FIELDS = frozenset(
    {
        "article_principal",
        "articles_complementaires",
        "roles_articles_complementaires",
        "points_cles",
        "nombres_cles",
        "variantes_acceptables",
        "conditions_exceptions",
        "erreurs_frequentes",
        "reponse_reference",
        "statut_champ",
        "renvoi_externe",
        "strate",
        "famille_id",
        "comportement_attendu",
        "statut_relecture_juriste",
    }
)

_UNITS: dict[str, int] = {
    "zero": 0,
    "deux": 2,
    "trois": 3,
    "quatre": 4,
    "cinq": 5,
    "six": 6,
    "sept": 7,
    "huit": 8,
    "neuf": 9,
    "dix": 10,
    "onze": 11,
    "douze": 12,
    "treize": 13,
    "quatorze": 14,
    "quinze": 15,
    "seize": 16,
}

_TENS: dict[str, int] = {
    "vingt": 20,
    "trente": 30,
    "quarante": 40,
    "cinquante": 50,
    "soixante": 60,
}

_COMPOUND_NUMBERS: dict[str, int] = {
    "dix sept": 17,
    "dix huit": 18,
    "dix neuf": 19,
    "soixante dix": 70,
    "soixante et onze": 71,
    "soixante douze": 72,
    "soixante treize": 73,
    "soixante quatorze": 74,
    "soixante quinze": 75,
    "soixante seize": 76,
    "soixante dix sept": 77,
    "soixante dix huit": 78,
    "soixante dix neuf": 79,
    "quatre vingts": 80,
    "quatre vingt": 80,
    "quatre vingt un": 81,
    "quatre vingt deux": 82,
    "quatre vingt trois": 83,
    "quatre vingt quatre": 84,
    "quatre vingt cinq": 85,
    "quatre vingt six": 86,
    "quatre vingt sept": 87,
    "quatre vingt huit": 88,
    "quatre vingt neuf": 89,
    "quatre vingt dix": 90,
    "quatre vingt onze": 91,
    "quatre vingt douze": 92,
    "quatre vingt treize": 93,
    "quatre vingt quatorze": 94,
    "quatre vingt quinze": 95,
    "quatre vingt seize": 96,
    "quatre vingt dix sept": 97,
    "quatre vingt dix huit": 98,
    "quatre vingt dix neuf": 99,
    "cent": 100,
    "deux cents": 200,
    "deux cent": 200,
    "trois cents": 300,
    "trois cent": 300,
    "mille": 1000,
}

for _ten_word, _ten_val in _TENS.items():
    _COMPOUND_NUMBERS[_ten_word] = _ten_val
    _COMPOUND_NUMBERS[f"{_ten_word} et un"] = _ten_val + 1
    _COMPOUND_NUMBERS[f"{_ten_word} et une"] = _ten_val + 1
    for _unit_word, _unit_val in _UNITS.items():
        if 2 <= _unit_val <= 9:
            _COMPOUND_NUMBERS[f"{_ten_word} {_unit_word}"] = _ten_val + _unit_val

_ALL_NUMBER_WORDS: dict[str, int] = {**_UNITS, **_COMPOUND_NUMBERS}
_NUMBER_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(k).replace(r"\ ", r"[-\s]+")
        for k in sorted(_ALL_NUMBER_WORDS.keys(), key=len, reverse=True)
    )
    + r")\b"
)


@dataclass(frozen=True, slots=True)
class RepresentationConfig:
    """Paramètres internes d'une représentation textuelle pour articles et requêtes."""

    include_metadata: bool = False
    remove_stop: bool = False
    use_stemming: bool = False
    normalize_numbers: bool = False
    min_token_len: int = 2


def _read_attr(obj: Any, key: str, default: str = "") -> str:
    if isinstance(obj, Mapping):
        val = obj.get(key, default)
    else:
        val = getattr(obj, key, default)
    return str(val).strip() if val is not None else default


def normalize_french_numbers(text: str) -> str:
    """Convertit les nombres écrits en toutes lettres (hors 'un/une' isolé) en chiffres."""
    normalized = strip_french_accents(text)

    def _replace(match: re.Match[str]) -> str:
        key = re.sub(r"[-\s]+", " ", match.group(1)).strip()
        val = _ALL_NUMBER_WORDS.get(key)
        return str(val) if val is not None else match.group(0)

    return _NUMBER_PATTERN.sub(_replace, normalized)


def stem_tokens(tokens: list[str]) -> list[str]:
    """Applique le SnowballStemmer français puis normalise les accents résiduels."""
    return [strip_french_accents(_STEMMER.stem(tok)) for tok in tokens]


def build_article_text(article: Any, include_metadata: bool = False) -> str:
    """Construit le texte source d'un article entier (sans découpage arbitraire)."""
    texte = _read_attr(article, "texte")
    if not include_metadata:
        return texte
    parts = [
        _read_attr(article, "titre"),
        _read_attr(article, "chapitre"),
        _read_attr(article, "section"),
        texte,
    ]
    return " ".join(p for p in parts if p)


def extract_question_text(item: Any) -> str:
    """Extrait uniquement l'énoncé brut de la question (garantit zéro fuite d'étiquettes)."""
    if isinstance(item, QueryInput):
        return item.text
    if hasattr(item, "to_query_input"):
        return item.to_query_input().text
    if isinstance(item, Mapping):
        if "question" not in item:
            raise KeyError("Champ 'question' manquant dans la fiche fournie.")
        return str(item["question"]).strip()
    if hasattr(item, "question"):
        return str(getattr(item, "question")).strip()
    raise TypeError(f"Type de question non supporté : {type(item).__name__}")


def preprocess_tokens(text: str, config: RepresentationConfig) -> list[str]:
    """Découpe et normalise un texte français selon la configuration fournie."""
    if not config.remove_stop and not config.use_stemming and not config.normalize_numbers:
        return tokenize(text, remove_stop=False, min_len=config.min_token_len)

    work = normalize_french_numbers(text) if config.normalize_numbers else strip_french_accents(text)
    raw_tokens = re.findall(r"[a-z0-9]+", work)
    if config.remove_stop:
        tokens = [
            tok
            for tok in raw_tokens
            if (tok.isdigit() or len(tok) >= config.min_token_len) and tok not in FRENCH_STOPWORDS
        ]
    else:
        tokens = [tok for tok in raw_tokens if tok.isdigit() or len(tok) >= config.min_token_len]

    if config.use_stemming:
        tokens = stem_tokens(tokens)
    return tokens


def preprocess_text(text: str, config: RepresentationConfig) -> str:
    """Retourne le texte prétraité sous forme de chaîne jointe pour vectorisation."""
    return " ".join(preprocess_tokens(text, config))


def get_variables_audit_table() -> list[dict[str, str]]:
    """Tableau d'audit anti-fuite documentant chaque variable et sa disponibilité."""
    return [
        {
            "variable": "texte_brut_article",
            "definition": "Contenu textuel officiel complet de chacun des 441 articles (indexation à l'article entier, <= 510 tokens).",
            "disponibilite": "Connue avant toute requête (texte promulgué le 25 mai 2026).",
        },
        {
            "variable": "metadonnees_structurelles",
            "definition": "Concaténation titre + chapitre + section devant texte pour contextualiser les intitulés juridiques.",
            "disponibilite": "Connue avant toute requête (structure officielle du Code).",
        },
        {
            "variable": "tokens_sans_stopwords",
            "definition": "Termes alphanumériques normalisés sans diacritiques ni mots vides français (nltk/spacy/liste locale).",
            "disponibilite": "Calculée à la volée sur l'article et sur la question brute uniquement.",
        },
        {
            "variable": "racines_snowball",
            "definition": "Racines lexicales obtenues par SnowballStemmer('french') pour rapprocher formes verbales et nominales.",
            "disponibilite": "Calculée à la volée sur l'article et sur la question brute uniquement.",
        },
        {
            "variable": "nombres_normalises",
            "definition": "Conversion déterministe des nombres en toutes lettres (deux..mille) vers chiffres (19,7 % des articles).",
            "disponibilite": "Calculée à la volée sur l'article et sur la question brute uniquement.",
        },
        {
            "variable": "ngrammes_mots_et_caracteres",
            "definition": "Vecteurs TF-IDF sur unigrammes/bigrammes de mots ou 3-5 grammes de caractères ajustés sur le corpus des 441 articles.",
            "disponibilite": "Index ajusté uniquement sur les 441 articles (aucun label QA utilisé).",
        },
        {
            "variable": "signaux_confiance_s1_delta12",
            "definition": "Score maximal s1 et marge s1 - s2 entre le 1er et le 2e article retourné pour décider du refus hors champ / doute.",
            "disponibilite": "Calculée uniquement à partir des scores retournés pour la question brute (seuils appris sur pli train).",
        },
    ]
