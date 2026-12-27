"""Локальная оценка токенов (tiktoken), динамический бюджет контекста и процент заполнения."""

import math
import threading
import time
from dataclasses import dataclass

import requests
import tiktoken

import config

_logger_encoding_error = False
_encoding = None
_encoding_lock = threading.Lock()

# Кэш размеров контекстных окон: {model_id: context_length}
_context_windows: dict[str, int] = {}
_context_windows_expires_at: float = 0.0
_context_lock = threading.Lock()


@dataclass(frozen=True)
class TokenBudget:
    context_window: int
    window_budget: int
    available_tokens: int


@dataclass(frozen=True)
class TokenUsage:
    estimated_tokens: int
    available_tokens: int
    percent: int
    status: str  # "ok" | "warn" | "over"


def _get_encoding():
    """Лениво загружает токенизатор tiktoken; при отсутствии сети возвращает None (эвристика)."""
    global _encoding, _logger_encoding_error
    if _encoding is not None or _logger_encoding_error:
        return _encoding
    with _encoding_lock:
        if _encoding is not None or _logger_encoding_error:
            return _encoding
        try:
            _encoding = tiktoken.get_encoding("o200k_base")
        except Exception:
            # Например, нет интернета для первичной загрузки BPE-словаря tiktoken
            _logger_encoding_error = True
    return _encoding


def count_tokens(text: str) -> int:
    """Приблизительное число токенов текста без учёта поправочного коэффициента."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        # disallowed_special=() — чтобы текст со строками вроде "<|endoftext|>" не вызывал ошибку
        return len(enc.encode(text, disallowed_special=()))
    # Запасной вариант без tiktoken: ~3 символа на токен
    return max(1, len(text) // 3)


def estimate_tokens(text: str) -> int:
    """Оценка токенов с поправкой на различие токенизаторов моделей."""
    if not text or not text.strip():
        return 0
    return math.ceil(count_tokens(text) * config.TOKEN_SAFETY_FACTOR)


def _load_context_windows() -> dict[str, int]:
    """Получает context_length всех моделей у OpenRouter (публичный эндпоинт, ключ не нужен)."""
    global _context_windows, _context_windows_expires_at
    now = time.monotonic()
    if _context_windows_expires_at > now:
        return _context_windows

    with _context_lock:
        if _context_windows_expires_at > time.monotonic():
            return _context_windows
        try:
            resp = requests.get(config.OPENROUTER_MODELS_URL, timeout=(3, 5))
            if resp.status_code == 200:
                payload = resp.json()
                mapping: dict[str, int] = {}
                for item in payload.get("data", []):
                    model_id = item.get("id")
                    ctx = item.get("context_length")
                    if isinstance(model_id, str) and isinstance(ctx, int) and ctx > 0:
                        mapping[model_id] = ctx
                _context_windows = mapping
                _context_windows_expires_at = time.monotonic() + config.CONTEXT_WINDOW_CACHE_TTL
            else:
                # Негативное кэширование на 60 сек, чтобы не тормозить каждый запрос
                _context_windows_expires_at = time.monotonic() + 60
        except Exception:
            _context_windows_expires_at = time.monotonic() + 60
        return _context_windows


def get_context_window(model: str) -> int:
    """Размер контекстного окна конкретной модели (с fallback на DEFAULT_CONTEXT_WINDOW)."""
    windows = _load_context_windows()
    ctx = windows.get(model)
    if isinstance(ctx, int) and ctx > 0:
        return ctx
    return config.DEFAULT_CONTEXT_WINDOW


def get_effective_context_window(models: list[str] | None = None) -> int:
    """Минимальное окно среди настроенных моделей — чтобы материал помещался даже в fallback-модель."""
    candidates = models if models else config.get_free_models()
    return min(get_context_window(m) for m in candidates)


def compute_budget(context_window: int | None = None) -> TokenBudget:
    """Рассчитывает доступный лимит токенов под текст пользователя с учётом всех запасов."""
    cw = context_window if context_window is not None else get_effective_context_window()
    window_budget = (
        cw
        - config.MAX_OUTPUT_TOKENS
        - config.PROMPT_RESERVE_TOKENS
        - config.SAFETY_MARGIN_TOKENS
    )
    # INPUT_TOKEN_LIMIT ограничивает лимит сверху, но не может превысить бюджет окна модели
    available_tokens = max(1, min(config.INPUT_TOKEN_LIMIT, window_budget))
    return TokenBudget(
        context_window=cw,
        window_budget=max(0, window_budget),
        available_tokens=available_tokens,
    )


def estimate_usage(text: str, budget: TokenBudget | None = None) -> TokenUsage:
    """Возвращает оценку токенов (для сервера), процент и статус для пользователя (без токенов)."""
    b = budget or compute_budget()
    estimated = estimate_tokens(text)
    percent = round(estimated / b.available_tokens * 100) if estimated > 0 else 0

    if percent > 100:
        status = "over"
    elif percent > config.WARN_PERCENT:
        status = "warn"
    else:
        status = "ok"

    return TokenUsage(
        estimated_tokens=estimated,
        available_tokens=b.available_tokens,
        percent=percent,
        status=status,
    )
