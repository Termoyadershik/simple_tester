"""Клиент OpenRouter: выбор бесплатных моделей, fallback, устойчивый парсинг JSON."""

import json
import logging
import re

import requests
from pydantic import ValidationError

import config
from prompts import build_messages
from schemas import Question, Quiz

logger = logging.getLogger(__name__)

# Префиксы вариантов, которые модели иногда добавляют вопреки промпту: "А) ...", "B) ..."
_OPTION_PREFIX_RE = re.compile(r"^\s*(?:[A-Da-d]|[А-Да-д])\)\s+")


class LLMError(Exception):
    """Ошибка генерации через ИИ с понятным сообщением для пользователя."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_content_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Некоторые провайдеры возвращают content списком частей [{"type": "text", "text": ...}]
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(parts)
    return ""


def _decode_json_object(content: str):
    """Пытается вытащить JSON из ответа модели (чистый JSON, ```json ... ``` или текст вокруг)."""
    text = content.strip()
    if not text:
        raise ValueError("Модель вернула пустой ответ")

    candidates: list[str] = [text]

    # Блок внутри markdown-ограждений
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())

    # Подстрока от первого { до последнего }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    # Подстрока от первого [ до последнего ] (если модель вернула просто массив вопросов)
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc

    raise ValueError(f"Не удалось распарсить JSON из ответа модели: {last_error}")


def parse_quiz_content(content: str) -> Quiz:
    """Парсит ответ модели и валидирует вопросы, отбрасывая битые элементы."""
    data = _decode_json_object(content)

    if isinstance(data, list):
        data = {"title": "Тест по материалу", "questions": data}
    elif not isinstance(data, dict):
        raise ValueError("Ответ модели не является JSON-объектом")

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list):
        raise ValueError("В ответе модели нет массива questions")

    valid_questions: list[Question] = []
    seen_questions: set[str] = set()

    for item in raw_questions:
        if not isinstance(item, dict):
            continue
        normalized = dict(item)
        options = normalized.get("options")
        if isinstance(options, list):
            normalized["options"] = [
                _OPTION_PREFIX_RE.sub("", opt).strip() if isinstance(opt, str) else opt
                for opt in options
            ]
        try:
            question = Question.model_validate(normalized)
        except ValidationError:
            continue

        key = question.question.strip().lower()
        if key in seen_questions:
            continue
        seen_questions.add(key)
        valid_questions.append(question)

    if not valid_questions:
        raise ValueError("В ответе модели нет ни одного валидного вопроса")

    title_raw = data.get("title")
    title = title_raw.strip() if isinstance(title_raw, str) and title_raw.strip() else "Тест по материалу"

    return Quiz(
        title=title[:200],
        questions=valid_questions[: config.NUM_QUESTIONS],
    )


def _extract_quiz_from_response(payload: dict) -> Quiz:
    if isinstance(payload.get("error"), dict):
        # OpenRouter иногда возвращает HTTP 200 с объектом error внутри
        err_msg = payload["error"].get("message", "неизвестная ошибка провайдера")
        raise ValueError(f"Ошибка провайдера OpenRouter: {err_msg}")

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("В ответе OpenRouter нет choices")

    first = choices[0] or {}
    message = first.get("message") or {}
    content = _extract_content_text(message)
    finish_reason = first.get("finish_reason")
    if finish_reason == "length":
        logger.warning("Модель обрезала ответ по max_tokens (finish_reason=length)")

    return parse_quiz_content(content)


def generate_quiz(text: str) -> Quiz:
    """Генерирует тест, перебирая бесплатные модели OpenRouter при сбоях."""
    if not config.OPENROUTER_API_KEY:
        raise LLMError(
            "На сервере не задан OPENROUTER_API_KEY. Укажите ключ в файле .env и перезапустите сервер.",
            status_code=503,
        )

    models = config.get_free_models()[: config.MAX_MODEL_ATTEMPTS]
    if not models:
        raise LLMError("В конфигурации backend не задан список бесплатных моделей FREE_MODELS.", status_code=500)

    messages = build_messages(text)
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "simple-tester",
        "HTTP-Referer": "http://127.0.0.1:8000",
    }

    best_quiz: Quiz | None = None
    target_min = min(config.NUM_QUESTIONS, config.MIN_ACCEPTED_QUESTIONS)

    for model in models:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "temperature": 0.4,
        }
        logger.info("Запрос теста к модели %s", model)
        try:
            resp = requests.post(
                config.OPENROUTER_CHAT_URL,
                headers=headers,
                json=body,
                timeout=(config.OPENROUTER_CONNECT_TIMEOUT, config.OPENROUTER_READ_TIMEOUT),
            )
        except requests.RequestException as exc:
            logger.warning("Сетевая ошибка / таймаут модели %s: %s", model, exc)
            continue

        if resp.status_code != 200:
            snippet = resp.text[:400].replace("\n", " ")
            logger.warning("Модель %s вернула HTTP %s: %s", model, resp.status_code, snippet)
            if resp.status_code in (401, 403):
                raise LLMError(
                    "Ошибка авторизации OpenRouter. Проверьте правильность и активность ключа OPENROUTER_API_KEY на сервере.",
                    status_code=503,
                )
            # 400/404 (модель недоступна или устарела), 402, 429 (лимит free-запросов), 5xx — пробуем следующую
            continue

        try:
            payload = resp.json()
        except ValueError:
            logger.warning("Модель %s вернула не-JSON ответ HTTP", model)
            continue

        try:
            quiz = _extract_quiz_from_response(payload)
        except (ValueError, ValidationError) as exc:
            logger.warning("Невалидный тест от модели %s: %s", model, exc)
            continue

        if best_quiz is None or len(quiz.questions) > len(best_quiz.questions):
            best_quiz = quiz

        if len(quiz.questions) >= target_min:
            return quiz

        logger.info(
            "Модель %s вернула только %s вопросов — пробуем следующую модель для полноты теста",
            model,
            len(quiz.questions),
        )

    if best_quiz is not None:
        return best_quiz

    raise LLMError(
        "Бесплатные модели сейчас перегружены, достигнут лимит бесплатных запросов "
        "или модели не смогли сформировать корректный тест. Повторите попытку через пару минут.",
        status_code=503,
    )
