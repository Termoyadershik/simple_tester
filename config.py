"""Центральная конфигурация проекта.

Все лимиты меняются ТОЛЬКО на стороне backend (здесь или через серверный .env).
Frontend никогда не передаёт значения лимитов токенов.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --- OpenRouter ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_CONNECT_TIMEOUT = 10  # сек на установку соединения
OPENROUTER_READ_TIMEOUT = 90     # сек на ожидание ответа модели
CONTEXT_WINDOW_CACHE_TTL = 3600  # кэш размеров контекстных окон моделей (сек)

# Приоритетный список бесплатных моделей (можно переопределить переменной FREE_MODELS в .env).
# Модели перебираются по порядку при ошибках 429/5xx, таймаутах или невалидном JSON.
DEFAULT_FREE_MODELS = [
    "google/gemma-4-31b-it:free",
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "recursive/flint-v1.1:free",
    "openrouter/free",  # встроенный роутер OpenRouter по бесплатным моделям — запасной вариант
]
MAX_MODEL_ATTEMPTS = 5  # сколько разных моделей максимум пробуем за одну генерацию


def get_free_models() -> list[str]:
    """Возвращает список моделей из .env (FREE_MODELS) либо список по умолчанию."""
    raw = os.getenv("FREE_MODELS")
    if raw and raw.strip():
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            return models
    return list(DEFAULT_FREE_MODELS)


# --- Лимиты входных токенов и резервы контекста ---
# ГЛАВНАЯ ПЕРЕМЕННАЯ ОГРАНИЧЕНИЯ ВХОДНЫХ ТОКЕНОВ (меняется только в backend):
INPUT_TOKEN_LIMIT = _int_env("INPUT_TOKEN_LIMIT", 32000)

# Запасы, вычитаемые из контекстного окна модели:
MAX_OUTPUT_TOKENS = _int_env("MAX_OUTPUT_TOKENS", 8000)         # запас под ответ модели (max_tokens; 8000 защищает от обрезки JSON)
PROMPT_RESERVE_TOKENS = _int_env("PROMPT_RESERVE_TOKENS", 1500) # запас под системный промпт и шаблон
SAFETY_MARGIN_TOKENS = _int_env("SAFETY_MARGIN_TOKENS", 1500)   # системный запас (теги чата, погрешности)

TEMPERATURE = _float_env("TEMPERATURE", 0.3)                    # ниже температура — стабильнее структура JSON

# Дополнительные параметры OpenRouter (при HTTP 400/422 автоматически повторяем без них):
USE_JSON_OBJECT_FORMAT = _bool_env("USE_JSON_OBJECT_FORMAT", True)   # response_format={"type": "json_object"}
DISABLE_MODEL_REASONING = _bool_env("DISABLE_MODEL_REASONING", True) # reasoning={"enabled": False} — чтобы не тратить лимит на «размышления»

# Поправочный коэффициент к tiktoken (у бесплатных моделей свой токенизатор, особенно на кириллице):
TOKEN_SAFETY_FACTOR = _float_env("TOKEN_SAFETY_FACTOR", 1.15)

# Если размер окна модели не удалось получить у OpenRouter:
DEFAULT_CONTEXT_WINDOW = _int_env("DEFAULT_CONTEXT_WINDOW", 32768)

# Порог процента заполнения, выше которого статус становится "warn" (до 100% включительно):
WARN_PERCENT = 75


# --- Тест и PDF ---
NUM_QUESTIONS = _int_env("NUM_QUESTIONS", 10)            # целевое число вопросов
MIN_ACCEPTED_QUESTIONS = 5                               # меньше — попробуем следующую модель (лучшее сохраним)
MAX_PDF_MB = _int_env("MAX_PDF_MB", 15)                  # максимальный размер PDF в МБ
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024
MIN_PDF_TEXT_CHARS = 30                                  # меньше символов — считаем PDF сканом без текста

# Технический потолок размера одного текстового поля формы в байтах (по умолчанию Starlette даёт лишь 1 МБ,
# чего мало при увеличении INPUT_TOKEN_LIMIT на backend). Реальное ограничение всё равно задают токены.
MAX_FORM_TEXT_BYTES = _int_env("MAX_FORM_TEXT_BYTES", 32 * 1024 * 1024)
