"""Клиент OpenRouter: выбор бесплатных моделей, fallback, проверка и исправление JSON."""

import json
import logging
import re
from typing import Any

import requests
from pydantic import ValidationError

try:
    from json_repair import repair_json as _json_repair
except ImportError:  # запасной вариант, если библиотека не установлена
    _json_repair = None

import config
from prompts import build_messages
from schemas import Question, Quiz

logger = logging.getLogger(__name__)

# Префиксы вариантов: "А) ...", "B. ...", "1) ..."
_OPTION_PREFIX_RE = re.compile(r"^\s*(?:(?:[A-Da-d]|[А-Да-д])\s*[).]|[1-4]\s*[).])\s+")
_LETTER_MAP = {
    "a": 0, "b": 1, "c": 2, "d": 3,
    "а": 0, "б": 1, "в": 2, "г": 3,
}

# Алиасы полей (сравниваем в compact-виде: нижний регистр, без пробелов и «_»)
_QUESTION_KEYS = ("question", "q", "questiontext", "text", "вопрос", "задание")
_OPTIONS_KEYS = ("options", "variants", "answers", "choices", "варианты", "вариантыответов")
_INDEX_KEYS = (
    "correctindex", "answerindex", "correctoptionindex", "index",
)
_ANSWER_KEYS = (
    "correctanswer", "answer", "correctoption", "rightanswer", "ответ", "правильныйответ",
)
_EXPLANATION_KEYS = ("explanation", "reason", "comment", "explanationtext", "пояснение", "почему")
_QUESTIONS_ARRAY_KEYS = ("questions", "items", "quizquestions", "вопросы")


class LLMError(Exception):
    """Ошибка генерации через ИИ с понятным сообщением для пользователя."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Извлечение текста и предварительная очистка ответа
# ---------------------------------------------------------------------------

def _extract_content_text(message: dict, choice: dict | None = None) -> str:
    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        # Некоторые провайдеры возвращают content списком частей [{"type": "text", "text": ...}]
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        text = "".join(parts)
    else:
        text = ""

    if not text.strip() and choice:
        legacy = choice.get("text")
        if isinstance(legacy, str):
            text = legacy

    return text


def _strip_non_json_wrappers(text: str) -> str:
    cleaned = text.replace("\ufeff", "").strip()
    # Убираем блоки размышлений <think>...</think>, которые некоторые провайдеры пишут в content
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    return cleaned


def _extract_balanced_blocks(text: str) -> list[str]:
    """Находит отдельные сбалансированные {...} или [...] блоки верхнего уровня (с учётом строк и экранирования)."""
    blocks: list[str] = []
    stack: list[str] = []
    start_idx: int | None = None
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"' and stack:
            in_string = True
            continue

        if ch in ("{", "["):
            if not stack:
                start_idx = i
            stack.append("}" if ch == "{" else "]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
                if not stack and start_idx is not None:
                    blocks.append(text[start_idx : i + 1])
                    start_idx = None

    return blocks


def _candidate_strings(text: str) -> list[str]:
    """Формирует список вариантов подстрок, где может находиться JSON (без дублей)."""
    candidates: list[str] = []

    # Все блоки ```...``` (модель могла написать текст между несколькими блоками)
    for m in re.finditer(r"```(?:json|JSON)?\s*(.*?)```", text, flags=re.DOTALL):
        block = m.group(1).strip()
        if block:
            candidates.append(block)

    # Отдельные сбалансированные JSON-объекты (если модель вернула два JSON подряд или фигурные скобки в тексте)
    candidates.extend(_extract_balanced_blocks(text))

    # От первого { до последнего } (целый JSON-объект или начало обрезанного)
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    # От первого [ до последнего ] (если вернули массив вопросов без обёртки)
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])

    candidates.append(text)

    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _fallback_balance_json(text: str) -> str:
    """Собственный страховочный ремонт JSON без внешних библиотек (на случай, если нет json-repair).

    Убирает висячие запятые, заменяет одинарные кавычки ключей/строк (базово),
    закрывает незакрытые строки и скобки в конце обрезанного ответа.
    """
    # Одинарные кавычки -> двойные (осторожный простой вариант, только если двойных мало)
    if text.count('"') < 4 and "'" in text:
        text = text.replace("'", '"')

    # Висячие запятые перед } или ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    stack: list[str] = []
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()

    result = text.rstrip()
    # Если обрезали посреди ключа/значения через двоеточие или запятую — аккуратно закрываем
    if in_string:
        result += '"'
    result = re.sub(r",\s*$", "", result)
    result = re.sub(r":\s*$", ': ""', result)
    result += "".join(reversed(stack))
    return result


# ---------------------------------------------------------------------------
# Нормализация полей и валидация вопросов
# ---------------------------------------------------------------------------

def _compact_key(key: Any) -> str:
    return str(key).strip().lower().replace("_", "").replace(" ", "").replace("-", "")


def _key_map(d: dict) -> dict[str, Any]:
    return {_compact_key(k): v for k, v in d.items() if isinstance(k, str)}


def _pick(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _clean_inline_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = value.strip().replace("**", "").replace("`", "")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s


def _clean_option(value: Any) -> str:
    s = _clean_inline_text(value)
    s = _OPTION_PREFIX_RE.sub("", s).strip()
    return s


def _norm_for_match(text: str) -> str:
    s = _clean_option(text).lower()
    for ch in ("«", "»", '"', "'", "."):
        s = s.replace(ch, " ")
    return re.sub(r"\s+", " ", s).strip()


def _parse_int_like(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
    return None


def _resolve_correct_index(item_map: dict[str, Any], options: list[str]) -> int | None:
    # 1. Явные числовые поля индекса
    raw_idx = _pick(item_map, _INDEX_KEYS)
    ci = _parse_int_like(raw_idx)
    if ci is not None:
        return ci

    # 2. Поля с ответом (текст варианта, буква A/А, индекс или dict)
    raw_ans = _pick(item_map, _ANSWER_KEYS)
    if raw_ans is None and raw_idx is not None:
        raw_ans = raw_idx

    if isinstance(raw_ans, dict):
        sub = _key_map(raw_ans)
        nested = _pick(sub, _INDEX_KEYS) or sub.get("text") or sub.get("option")
        return _resolve_correct_index({"correct_index": nested}, options)

    ci_num = _parse_int_like(raw_ans)
    if ci_num is not None:
        return ci_num

    if isinstance(raw_ans, str):
        s = raw_ans.strip()
        # Убираем типичные обёртки «Ответ: Б) ...»
        s = re.sub(r"^\s*(?:правильный\s+ответ|ответ|answer)\s*:\s*", "", s, flags=re.IGNORECASE)
        s = s.replace("**", "").strip()

        letter_m = re.fullmatch(r"(?:вариант\s*)?([A-DА-Г])(?:\s*[).])?", s.strip(), flags=re.IGNORECASE)
        if letter_m:
            ch = letter_m.group(1).lower()
            if ch in _LETTER_MAP:
                return _LETTER_MAP[ch]

        digits_m = re.fullmatch(r"(?:вариант\s*)?(\d+)", s, flags=re.IGNORECASE)
        if digits_m:
            return int(digits_m.group(1))

        # Сопоставление текста правильного ответа с вариантами
        target = _norm_for_match(s)
        if target:
            # Сначала точное совпадение
            for i, opt in enumerate(options):
                if _norm_for_match(opt) == target:
                    return i
            # Затем частичное (модель могла сократить вариант)
            for i, opt in enumerate(options):
                norm_opt = _norm_for_match(opt)
                if target and norm_opt and len(target) >= 3 and (target in norm_opt or norm_opt in target):
                    return i

    return None


def _make_fallback_explanation(correct_option: str, source_text: str) -> str:
    """Генерирует осмысленное пояснение локально, если модель его не дала (без вызова ИИ)."""
    opt_clean = correct_option.strip()[:150]
    if source_text:
        norm_opt = _norm_for_match(opt_clean)
        keywords = [w for w in re.findall(r"[a-zа-яё0-9]{5,}", norm_opt, flags=re.IGNORECASE)[:3]]
        sentences = re.split(r"(?<=[.!?])\s+", source_text.strip())
        for sent in sentences:
            s_clean = re.sub(r"\s+", " ", sent).strip()
            if not (20 <= len(s_clean) <= 300):
                continue
            sent_lower = s_clean.lower()
            if (norm_opt and len(norm_opt) >= 3 and norm_opt in sent_lower) or any(
                kw.lower() in sent_lower for kw in keywords
            ):
                return f"Согласно материалу: {s_clean}"

    return f"Правильный вариант — «{opt_clean}»: он соответствует содержанию материала."


def _extract_options_and_marked_index(item_map: dict[str, Any]) -> tuple[list[str], int | None]:
    raw_options = _pick(item_map, _OPTIONS_KEYS)
    marked_index: int | None = None
    options: list[str] = []

    if isinstance(raw_options, dict):
        # Формат {"А": "...", "Б": "..."} — dict сохраняет порядок ключей JSON
        raw_list = list(raw_options.values())
    elif isinstance(raw_options, list):
        raw_list = raw_options
    elif isinstance(raw_options, str):
        # Формат одной строкой с переносами: "А) ...\nБ) ...\nВ) ..."
        raw_list = [line for line in raw_options.splitlines() if line.strip()]
    else:
        return [], None

    for idx, opt in enumerate(raw_list):
        if isinstance(opt, dict):
            # Формат [{"text": "...", "is_correct": true}, ...]
            om = _key_map(opt)
            opt_text = om.get("text") or om.get("value") or om.get("option") or om.get("answer")
            flag = om.get("iscorrect", om.get("correct"))
            if isinstance(flag, str):
                flag = flag.strip().lower() in ("true", "1", "yes", "да")
            if flag is True and marked_index is None:
                marked_index = idx
            cleaned = _clean_option(opt_text)
        else:
            cleaned = _clean_option(opt)
        if cleaned:
            options.append(cleaned)

    return options, marked_index


def _normalize_question(item: Any, source_text: str, one_based_hint: bool = False) -> Question | None:
    if not isinstance(item, dict):
        return None

    item_map = _key_map(item)
    raw_question = _pick(item_map, _QUESTION_KEYS)
    question_text = _clean_inline_text(raw_question) if not isinstance(raw_question, (int, float)) else str(raw_question)
    question_text = re.sub(r"^\s*вопрос\s*\d+\s*:\s*", "", question_text, flags=re.IGNORECASE).strip()

    options, marked_index = _extract_options_and_marked_index(item_map)
    if len(options) < 3:
        return None

    ci = _resolve_correct_index(item_map, options)
    if ci is None and marked_index is not None:
        ci = marked_index

    if ci is None:
        return None

    # Поправка на индексацию с 1, если по массиву заметен явный паттерн 1..4
    if one_based_hint and 1 <= ci <= len(options):
        ci -= 1

    # Модель часто отдаёт индекс 4 для четырёх вариантов (1-based)
    if ci == 4 and len(options) == 4:
        ci = 3

    # Если вариантов больше 4 и индекс вне первых четырёх — пробуем подвинуть вариант на место индекса 3?
    # Не переставляем случайно: при >4 вариантах аккуратно обрезаем только если правильный в первых четырёх.
    if len(options) > 4:
        if ci >= 4:
            return None
        options = options[:4]

    if ci < 0 or ci >= len(options):
        return None

    raw_expl = _pick(item_map, _EXPLANATION_KEYS)
    explanation = _clean_inline_text(raw_expl) if isinstance(raw_expl, str) else ""
    if len(explanation) < 5:
        explanation = _make_fallback_explanation(options[ci], source_text)

    payload = {
        "question": question_text,
        "options": options,
        "correct_index": ci,
        "explanation": explanation,
    }
    try:
        return Question.model_validate(payload)
    except ValidationError:
        return None


def _extract_title_and_items(data: Any) -> tuple[str, list[Any]]:
    """Вытаскивает title и список вопросов из разных форм ответа модели."""
    if isinstance(data, list):
        return "Тест по материалу", data

    if not isinstance(data, dict):
        return "Тест по материалу", []

    # Одноуровневая или вложенная структура {"quiz": {"title": ..., "questions": [...]}}
    outer_map = _key_map(data)
    title = data.get("title") or data.get("name") or data.get("topic")

    items = _pick(outer_map, _QUESTIONS_ARRAY_KEYS)
    if isinstance(items, list):
        return (title if isinstance(title, str) else "Тест по материалу"), items

    # Проверяем вложенные словари (например, {"quiz": {...}} или {"test": {...}} или {"data": {...}})
    for key, value in data.items():
        if isinstance(value, dict) and key.lower() not in ("meta", "metadata", "usage"):
            sub_title, sub_items = _extract_title_and_items(value)
            if sub_items:
                inner_title = value.get("title") if isinstance(value.get("title"), str) else sub_title
                return (title if isinstance(title, str) and title.strip() else inner_title), sub_items

    # Если вернули один вопрос объектом, а не списком
    if _pick(outer_map, _QUESTION_KEYS) is not None:
        return (title if isinstance(title, str) else "Тест по материалу"), [data]

    return (title if isinstance(title, str) else "Тест по материалу"), []


def _detect_one_based_indices(items: list[Any]) -> bool:
    """Проверяет явный паттерн индексации с 1 (все индексы в 1..4, есть 4 и нет 0)."""
    indices: list[int] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        im = _key_map(item)
        raw = _pick(im, _INDEX_KEYS)
        if raw is None:
            # Явный текстовый ответ не участвует в проверке индексации
            continue
        v = _parse_int_like(raw)
        if v is not None:
            indices.append(v)
    if len(indices) < 2:
        return False
    return min(indices) >= 1 and max(indices) == 4 and 0 not in indices


def _build_quiz_from_data(data: Any, source_text: str) -> Quiz | None:
    raw_title, items = _extract_title_and_items(data)
    if not items:
        return None

    one_based = _detect_one_based_indices(items)
    valid: list[Question] = []
    seen: set[str] = set()

    for item in items:
        q = _normalize_question(item, source_text, one_based_hint=one_based)
        if q is None:
            continue
        key = re.sub(r"\s+", " ", q.question.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        valid.append(q)

    if not valid:
        return None

    title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else "Тест по материалу"
    try:
        return Quiz(title=title[:200], questions=valid[: config.NUM_QUESTIONS])
    except ValidationError:
        return None


def parse_quiz_content(content: str, source_text: str = "") -> Quiz:
    """Проверяет и при необходимости исправляет JSON от модели, извлекая все валидные вопросы.

    Стратегия:
      1. Пробуем кандидатов строгим json.loads (быстро и без потерь).
      2. Если строго не распарсилось или вопросов 0 — восстанавливаем через json-repair
         (чинит обрезанный JSON, одинарные кавычки, висячие запятые, неэкранированные кавычки).
      3. Если библиотеки json-repair нет — используем собственный балансировщик скобок.
    Среди вариантов выбирается тот, где больше валидных вопросов (при равенстве — строгий парсинг).
    """
    cleaned = _strip_non_json_wrappers(content)
    if not cleaned.strip():
        raise ValueError("Модель вернула пустой ответ (0 символов content)")

    candidates = _candidate_strings(cleaned)
    collected_questions: list[Question] = []
    seen_questions: set[str] = set()
    best_title: str | None = None
    best_title_rank = -1  # приоритет названия от кандидата с наибольшим числом вопросов
    used_repair = False
    raw_items_max = 0

    def absorb(quiz: Quiz | None, repaired: bool) -> None:
        nonlocal best_title, best_title_rank, used_repair
        if quiz is None or not quiz.questions:
            return
        if len(quiz.questions) > best_title_rank and quiz.title:
            best_title = quiz.title
            best_title_rank = len(quiz.questions)
        added = 0
        for q in quiz.questions:
            key = re.sub(r"\s+", " ", q.question.lower()).strip()
            if key not in seen_questions:
                seen_questions.add(key)
                collected_questions.append(q)
                added += 1
        if added and repaired:
            used_repair = True

    target_full = config.NUM_QUESTIONS

    for cand in candidates:
        # Проход А: строгий парсинг
        strict_hit = False
        try:
            data = json.loads(cand)
            _, items = _extract_title_and_items(data)
            raw_items_max = max(raw_items_max, len(items))
            quiz = _build_quiz_from_data(data, source_text)
            if quiz is not None:
                absorb(quiz, repaired=False)
                strict_hit = True
        except (json.JSONDecodeError, RecursionError, ValueError):
            pass

        # Быстрый выход: сразу получили полный тест строгим парсингом без всякого ремонта
        if strict_hit and not used_repair and len(collected_questions) >= target_full:
            logger.debug("JSON распарсен строго без исправлений: %s вопросов", len(collected_questions))
            return Quiz(
                title=(best_title or "Тест по материалу")[:200],
                questions=collected_questions[: config.NUM_QUESTIONS],
            )

        # Если этот кандидат — весь текст целиком и он не парсится строго, пробуем ремонт
        need_repair = (not strict_hit) or len(collected_questions) < target_full

        # Проход Б: ремонт через json-repair
        if need_repair and _json_repair is not None:
            try:
                repaired = _json_repair(cand, return_objects=True)
            except Exception as exc:
                logger.debug("json_repair не смог обработать кандидат: %s", exc)
                repaired = None

            if isinstance(repaired, (dict, list)):
                _, items = _extract_title_and_items(repaired)
                raw_items_max = max(raw_items_max, len(items))
                quiz = _build_quiz_from_data(repaired, source_text)
                absorb(quiz, repaired=True)

        # Проход В (страховка): свой ремонт, если у нас всё ещё совсем нет вопросов
        if len(collected_questions) == 0:
            try:
                fallback_data = json.loads(_fallback_balance_json(cand))
                _, items = _extract_title_and_items(fallback_data)
                raw_items_max = max(raw_items_max, len(items))
                quiz = _build_quiz_from_data(fallback_data, source_text)
                absorb(quiz, repaired=True)
            except (json.JSONDecodeError, RecursionError, ValueError):
                continue

    if collected_questions:
        if used_repair:
            logger.info(
                "JSON ответа требовал исправления/объединения — восстановлено валидных вопросов: %s",
                len(collected_questions[: config.NUM_QUESTIONS]),
            )
        try:
            return Quiz(
                title=(best_title or "Тест по материалу")[:200],
                questions=collected_questions[: config.NUM_QUESTIONS],
            )
        except ValidationError:
            pass

    preview = cleaned[:200].replace("\n", " ").replace("\r", " ")
    raise ValueError(
        f"Не удалось получить валидные вопросы (элементов в JSON обнаружено: {raw_items_max}). "
        f"Начало ответа: «{preview}»"
    )


# ---------------------------------------------------------------------------
# Запросы к OpenRouter с fallback моделей и защитой от несовместимых параметров
# ---------------------------------------------------------------------------

def _extract_quiz_from_response(payload: dict, source_text: str) -> Quiz:
    if isinstance(payload.get("error"), dict):
        err = payload["error"]
        raise ValueError(f"Ошибка провайдера OpenRouter (code={err.get('code')}): {err.get('message')}")

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("В ответе OpenRouter пустой массив choices")

    first = choices[0] or {}
    message = first.get("message") or {}
    content = _extract_content_text(message, first)
    finish_reason = first.get("finish_reason")
    usage = payload.get("usage")

    logger.info(
        "Ответ модели получен: finish_reason=%s, длина content=%s символов, usage=%s",
        finish_reason,
        len(content),
        usage,
    )

    if finish_reason == "length":
        logger.warning("Ответ модели обрезан по max_tokens (finish_reason=length) — попробуем восстановить JSON")

    return parse_quiz_content(content, source_text=source_text)


def _post_with_optional_params(url: str, headers: dict, body: dict) -> requests.Response:
    """Отправляет запрос; если провайдер отклоняет необязательные поля (HTTP 400/422) — повторяет без них."""
    resp = requests.post(
        url,
        headers=headers,
        json=body,
        timeout=(config.OPENROUTER_CONNECT_TIMEOUT, config.OPENROUTER_READ_TIMEOUT),
    )
    has_optional = "response_format" in body or "reasoning" in body
    if resp.status_code in (400, 422) and has_optional:
        minimal_body = {k: v for k, v in body.items() if k not in ("response_format", "reasoning")}
        logger.info(
            "Провайдер модели %s отклонил доп. параметры (HTTP %s: %s). Повторяем без response_format/reasoning",
            body.get("model"),
            resp.status_code,
            resp.text[:200].replace("\n", " "),
        )
        resp = requests.post(
            url,
            headers=headers,
            json=minimal_body,
            timeout=(config.OPENROUTER_CONNECT_TIMEOUT, config.OPENROUTER_READ_TIMEOUT),
        )
    return resp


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

    for idx, model in enumerate(models, start=1):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "temperature": config.TEMPERATURE,
        }
        if config.DISABLE_MODEL_REASONING:
            # Отключаем «размышления» у гибридных моделей, чтобы они не тратили max_tokens на скрытый текст
            body["reasoning"] = {"enabled": False}
        if config.USE_JSON_OBJECT_FORMAT:
            body["response_format"] = {"type": "json_object"}

        logger.info("Попытка %s/%s: запрос к модели %s", idx, len(models), model)
        try:
            resp = _post_with_optional_params(config.OPENROUTER_CHAT_URL, headers, body)
        except requests.RequestException as exc:
            logger.warning("Модель %s: сетевая ошибка или таймаут (%s). Пробуем следующую.", model, exc)
            continue

        if resp.status_code != 200:
            snippet = resp.text[:300].replace("\n", " ").replace("\r", " ")
            logger.warning("Модель %s вернула HTTP %s: %s", model, resp.status_code, snippet)
            if resp.status_code in (401, 403):
                raise LLMError(
                    "Ошибка авторизации OpenRouter. Проверьте правильность и активность ключа OPENROUTER_API_KEY на сервере.",
                    status_code=503,
                )
            continue

        try:
            payload = resp.json()
        except ValueError:
            logger.warning("Модель %s вернула не-JSON HTTP-ответ", model)
            continue

        # Получаем предварительно текст для диагностики пустых ответов
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content_check = _extract_content_text(msg, choices[0])
            if not content_check.strip():
                has_reasoning = bool(msg.get("reasoning"))
                logger.warning(
                    "Модель %s вернула ПУСТОЙ content (finish_reason=%s, есть reasoning=%s)%s. Пробуем следующую модель",
                    model,
                    choices[0].get("finish_reason"),
                    has_reasoning,
                    " — модель израсходовала токены на рассуждения" if has_reasoning else "",
                )
                continue

        try:
            quiz = _extract_quiz_from_response(payload, source_text=text)
        except (ValueError, ValidationError, RecursionError) as exc:
            logger.warning("Модель %s: ответ не принят (%s). Пробуем следующую модель.", model, exc)
            continue

        logger.info("Модель %s успешно дала %s валидных вопросов (title: «%s»)", model, len(quiz.questions), quiz.title)

        if best_quiz is None or len(quiz.questions) > len(best_quiz.questions):
            best_quiz = quiz

        if len(quiz.questions) >= target_min:
            return quiz

        logger.info(
            "У модели %s меньше целевого минимума вопросов (%s < %s) — проверим следующую модель",
            model,
            len(quiz.questions),
            target_min,
        )

    if best_quiz is not None:
        logger.info("Возвращаем лучший найденный вариант теста: %s вопросов", len(best_quiz.questions))
        return best_quiz

    raise LLMError(
        "Бесплатные модели сейчас перегружены, достигнут лимит бесплатных запросов "
        "или ни одна из моделей не смогла сформировать корректный JSON теста. "
        "Повторите попытку через пару минут или измените материал.",
        status_code=503,
    )
