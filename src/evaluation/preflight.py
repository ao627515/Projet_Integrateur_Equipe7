"""Vérifications automatiques pré-test (empreintes SHA-256, garde-fou et anti-fuites)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict

from src.common.paths import (
    DEFAULT_TEST_PATH,
    DEFAULT_VALIDATION_PATH,
    assert_not_test_dataset,
)
from src.retrieval.representations import FORBIDDEN_QA_FIELDS
from src.retrieval.schemas import load_validation_questions_dto

EXPECTED_TEST_SHA256 = (
    "8eb33c71a1651a2f966826550712082030298c178e51cd1d548edfea304c28f2"
)


class PreflightReportDTO(BaseModel):
    """Compte-rendu vérifié des contrôles d'intégrité avant d'ouvrir test.json."""

    model_config = ConfigDict(frozen=True)

    validation_sha256: str
    test_sha256: str
    expected_test_sha256: str
    test_sha256_ok: bool
    guard_active: bool
    forbidden_fields_count: int
    validation_count: int
    duplicate_validation_ids: int
    duplicate_validation_texts: int
    all_checks_ok: bool


def compute_file_sha256(path: Path) -> str:
    """Calcule l'empreinte SHA-256 brute d'un fichier sans interpréter son contenu."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _count_duplicates(values: Sequence[str]) -> int:
    seen: set[str] = set()
    dups = 0
    for val in values:
        norm = val.strip().lower()
        if norm in seen:
            dups += 1
        else:
            seen.add(norm)
    return dups


def run_preflight_checks(
    validation_path: Path = DEFAULT_VALIDATION_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    *,
    expected_test_sha256: str = EXPECTED_TEST_SHA256,
) -> PreflightReportDTO:
    """Exécute les contrôles pré-test sans ouvrir ni décoder test.json."""
    validation_sha = compute_file_sha256(validation_path)
    test_sha = compute_file_sha256(test_path)
    test_sha_ok = test_sha == expected_test_sha256

    guard_active = False
    try:
        assert_not_test_dataset(test_path)
    except PermissionError:
        guard_active = True

    forbidden_count = len(FORBIDDEN_QA_FIELDS)
    val_items: Sequence[Any] = load_validation_questions_dto(validation_path)
    dup_ids = _count_duplicates([item.id for item in val_items])
    dup_texts = _count_duplicates([item.question for item in val_items])

    all_ok = (
        test_sha_ok
        and guard_active
        and forbidden_count > 0
        and len(val_items) > 0
        and dup_ids == 0
        and dup_texts == 0
    )

    return PreflightReportDTO(
        validation_sha256=validation_sha,
        test_sha256=test_sha,
        expected_test_sha256=expected_test_sha256,
        test_sha256_ok=test_sha_ok,
        guard_active=guard_active,
        forbidden_fields_count=forbidden_count,
        validation_count=len(val_items),
        duplicate_validation_ids=dup_ids,
        duplicate_validation_texts=dup_texts,
        all_checks_ok=all_ok,
    )


__all__ = [
    "EXPECTED_TEST_SHA256",
    "PreflightReportDTO",
    "compute_file_sha256",
    "run_preflight_checks",
]
