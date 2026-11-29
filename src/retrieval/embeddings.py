"""Abstraction d'encodage dense ONNX (GPU NVIDIA CUDA ou CPU avec bascule automatique)."""

from __future__ import annotations

import gc
import os
import site
import sys
import time
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from src.common.constants import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from src.common.paths import EMBEDDING_CACHE_DIR


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Contrat d'encodeur sémantique injectable et indépendant du matériel."""

    @property
    def model_name(self) -> str:
        """Identifiant du modèle de plongement sémantique."""
        ...

    @property
    def active_device(self) -> str:
        """Périphérique actif ('cuda', 'rocm', 'dml', 'coreml' ou 'cpu')."""
        ...

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode les passages du corpus en vecteurs L2 normalisés (float32)."""
        ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode les questions utilisateur en vecteurs L2 normalisés (float32)."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalise chaque vecteur ligne à norme L2 unitaire en float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32, copy=False)


_DLL_DIR_HANDLES: list[Any] = []


def prepare_gpu_runtime() -> None:
    """Enregistre les bibliothèques NVIDIA du venv/système (Windows & Linux/Colab) et précharge CUDA."""
    candidate_roots: list[Path] = [Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"]
    try:
        for sp in site.getsitepackages():
            candidate_roots.append(Path(sp) / "nvidia")
    except Exception:
        pass

    seen_dirs: set[str] = set()
    win_dirs: list[str] = []
    linux_dirs: list[str] = []
    for root in candidate_roots:
        if not root.exists():
            continue
        for bin_dir in root.glob("*/bin"):
            s = str(bin_dir)
            if s not in seen_dirs:
                seen_dirs.add(s)
                win_dirs.append(s)
        for lib_dir in root.glob("*/lib"):
            s = str(lib_dir)
            if s not in seen_dirs:
                seen_dirs.add(s)
                linux_dirs.append(s)

    if win_dirs:
        path_entries = os.environ.get("PATH", "")
        for bin_str in win_dirs:
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(bin_str))
                except OSError:
                    pass
            if bin_str not in path_entries:
                path_entries = f"{bin_str}{os.pathsep}{path_entries}" if path_entries else bin_str
        os.environ["PATH"] = path_entries

    if linux_dirs:
        ld_entries = os.environ.get("LD_LIBRARY_PATH", "")
        for lib_str in linux_dirs:
            if lib_str not in ld_entries:
                ld_entries = f"{lib_str}{os.pathsep}{ld_entries}" if ld_entries else lib_str
        os.environ["LD_LIBRARY_PATH"] = ld_entries

    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass


def detect_onnx_session_device(model_obj: Any, fallback_device: str) -> str:
    """Détecte le fournisseur matériel réellement actif sur une session ONNX FastEmbed."""
    inner = getattr(getattr(model_obj, "model", None), "model", None)
    get_prov = getattr(inner, "get_providers", None)
    if callable(get_prov):
        provs = set(get_prov())
        for provider_name, label in GPU_PROVIDER_PRIORITY:
            if provider_name in provs:
                return label
        return "cpu"
    return fallback_device


def load_fastembed_session(
    factory: Callable[..., Any],
    model_name: str,
    cache_dir: Path,
    providers: list[str],
    active_device: str,
    kind_label: str = "modèle",
    show_progress: bool = True,
) -> tuple[Any, list[str], str]:
    """Charge (et télécharge si besoin) une session ONNX FastEmbed avec journal de progression."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if show_progress:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if active_device == "cuda":
        prepare_gpu_runtime()

    if show_progress:
        print(
            f"[Chargement {kind_label}] {model_name} (device={active_device}, "
            f"cache={cache_dir.name}) : téléchargement automatique si absent...",
            file=sys.stderr,
            flush=True,
        )

    t0 = time.perf_counter()
    final_providers = list(providers)
    actual_device = active_device
    try:
        model_obj = factory(
            model_name=model_name,
            cache_dir=str(cache_dir),
            providers=final_providers,
        )
        actual_device = detect_onnx_session_device(model_obj, active_device)
    except Exception:
        if active_device == "cpu":
            raise
        final_providers = ["CPUExecutionProvider"]
        actual_device = "cpu"
        model_obj = factory(
            model_name=model_name,
            cache_dir=str(cache_dir),
            providers=final_providers,
        )

    if show_progress:
        elapsed = time.perf_counter() - t0
        print(
            f"[{kind_label.capitalize()} prêt] {model_name} actif sur {actual_device} ({elapsed:.1f} s)",
            file=sys.stderr,
            flush=True,
        )
    return model_obj, final_providers, actual_device


GPU_PROVIDER_PRIORITY: tuple[tuple[str, str], ...] = (
    ("CUDAExecutionProvider", "cuda"),
    ("ROCMExecutionProvider", "rocm"),
    ("DmlExecutionProvider", "dml"),
    ("CoreMLExecutionProvider", "coreml"),
)
_LABEL_TO_PROVIDER: dict[str, str] = {label: prov for prov, label in GPU_PROVIDER_PRIORITY}


def resolve_onnx_providers(
    device: str = DEFAULT_EMBEDDING_DEVICE,
    available_providers: Sequence[str] | None = None,
) -> tuple[list[str], str]:
    """Détermine la liste des fournisseurs ONNX et le périphérique actif (GPU multi-marques ou CPU)."""
    normalized = device.strip().lower()
    valid_devices = {"auto", "gpu", "cpu"} | set(_LABEL_TO_PROVIDER)
    if normalized not in valid_devices:
        expected = ", ".join(("auto", "gpu", *_LABEL_TO_PROVIDER.keys(), "cpu"))
        raise ValueError(f"Périphérique non supporté : {device!r} (attendu : {expected}).")

    if available_providers is None:
        try:
            import onnxruntime as ort

            avail = list(ort.get_available_providers())
        except Exception:
            avail = ["CPUExecutionProvider"]
    else:
        avail = list(available_providers)

    if normalized == "cpu":
        return ["CPUExecutionProvider"], "cpu"

    if normalized in _LABEL_TO_PROVIDER:
        provider_name = _LABEL_TO_PROVIDER[normalized]
        if provider_name in avail:
            return [provider_name, "CPUExecutionProvider"], normalized
        return ["CPUExecutionProvider"], "cpu"

    for provider_name, label in GPU_PROVIDER_PRIORITY:
        if provider_name in avail:
            return [provider_name, "CPUExecutionProvider"], label
    return ["CPUExecutionProvider"], "cpu"


class FastEmbedBackend:
    """Encodeur sémantique ONNX basé sur FastEmbed avec accélération GPU et repli CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        show_progress: bool = True,
    ) -> None:
        self._model_name = model_name
        self.requested_device = device
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.show_progress = show_progress
        self._providers, self._active_device = resolve_onnx_providers(device)
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """Retourne l'identifiant du modèle configuré."""
        return self._model_name

    @property
    def active_device(self) -> str:
        """Retourne le périphérique sélectionné ou actif ('cuda', 'rocm', 'dml', 'coreml' ou 'cpu')."""
        return self._active_device

    def _is_e5_family(self) -> bool:
        return "e5" in self._model_name.lower()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        from fastembed import TextEmbedding

        self._model, self._providers, self._active_device = load_fastembed_session(
            TextEmbedding,
            model_name=self._model_name,
            cache_dir=self.cache_dir,
            providers=self._providers,
            active_device=self._active_device,
            kind_label="modèle embeddings",
            show_progress=self.show_progress,
        )
        return self._model

    def _encode_raw(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        model = self._ensure_model()
        emb_iter = model.embed(payload, batch_size=self.batch_size)
        if self.show_progress and len(payload) > 1:
            try:
                from tqdm.auto import tqdm

                short_name = self._model_name.rsplit("/", 1)[-1]
                emb_iter = tqdm(
                    emb_iter,
                    total=len(payload),
                    desc=f"Encodage {short_name}",
                    unit="txt",
                    leave=False,
                )
            except Exception:
                pass
        matrix = np.vstack([np.asarray(vec, dtype=np.float32) for vec in emb_iter])
        return l2_normalize(matrix)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode les textes d'articles avec le préfixe adapté au modèle."""
        prefix = "passage: " if self._is_e5_family() else ""
        return self._encode_raw(texts, prefix=prefix)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode les questions utilisateur avec le préfixe adapté au modèle."""
        prefix = "query: " if self._is_e5_family() else ""
        return self._encode_raw(texts, prefix=prefix)

    def release(self) -> None:
        """Libère la session ONNX de la mémoire vidéo/système."""
        self._model = None
        gc.collect()


__all__ = [
    "EmbeddingBackend",
    "FastEmbedBackend",
    "GPU_PROVIDER_PRIORITY",
    "detect_onnx_session_device",
    "l2_normalize",
    "load_fastembed_session",
    "prepare_gpu_runtime",
    "resolve_onnx_providers",
]
