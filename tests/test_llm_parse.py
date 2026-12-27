import json

import pytest

import config
from llm import LLMError, generate_quiz, parse_quiz_content


def _valid_question(text="Что такое фотосинтез?", correct=1):
    return {
        "question": text,
        "options": ["Процесс дыхания", "Процесс образования органики на свету", "Деление ядра", "Синтез белка"],
        "correct_index": correct,
        "explanation": "Фотосинтез — это образование органических веществ из углекислого газа и воды на свету.",
    }


def test_parse_clean_json():
    payload = {"title": "Биология", "questions": [_valid_question()]}
    quiz = parse_quiz_content(json.dumps(payload, ensure_ascii=False))
    assert quiz.title == "Биология"
    assert len(quiz.questions) == 1
    assert quiz.questions[0].correct_index == 1


def test_parse_markdown_fenced_json():
    payload = {"title": "Тема", "questions": [_valid_question()]}
    content = f"Вот ваш тест:\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```\nГотово!"
    quiz = parse_quiz_content(content)
    assert quiz.title == "Тема"
    assert len(quiz.questions) == 1


def test_parse_text_around_json_without_fences():
    payload = {"title": "Физика", "questions": [_valid_question("Какова единица силы?", 2)]}
    content = "Ответ модели: " + json.dumps(payload, ensure_ascii=False) + " Конец ответа."
    quiz = parse_quiz_content(content)
    assert quiz.title == "Физика"


def test_parse_bare_array_of_questions():
    content = json.dumps([_valid_question(), _valid_question("Второй вопрос?", 0)], ensure_ascii=False)
    quiz = parse_quiz_content(content)
    assert quiz.title == "Тест по материалу"
    assert len(quiz.questions) == 2


def test_filters_invalid_and_duplicate_questions():
    q_good = _valid_question("Хороший вопрос номер один?", 0)
    q_dup = _valid_question("Хороший вопрос номер один?", 2)  # дубль по тексту
    q_bad_idx = _valid_question("Вопрос с плохим индексом?", 7)
    q_bool_idx = {**_valid_question("Вопрос с bool индексом?", True), "correct_index": True}
    q_few_opts = {**_valid_question("Мало вариантов?"), "options": ["А", "Б"]}
    q_same_opts = {
        **_valid_question("Одинаковые варианты?"),
        "options": ["Один", "один", "Три", "Четыре"],
    }
    q_prefix_opts = _valid_question("Варианты с буквами?")
    q_prefix_opts["options"] = ["А) Первый", "Б) Второй", "В) Третий", "Г) Четвёртый"]
    q_prefix_opts["correct_index"] = 2

    payload = {
        "title": "Проверка фильтрации",
        "questions": [q_good, q_dup, q_bad_idx, q_bool_idx, q_few_opts, q_same_opts, "не словарь", q_prefix_opts],
    }
    quiz = parse_quiz_content(json.dumps(payload, ensure_ascii=False))
    texts = [q.question for q in quiz.questions]
    assert texts == ["Хороший вопрос номер один?", "Варианты с буквами?"]
    # Префиксы «А)» у вариантов очищаются
    assert quiz.questions[1].options[0] == "Первый"
    assert quiz.questions[1].correct_index == 2


def test_parse_raises_when_no_valid_questions():
    with pytest.raises(ValueError):
        parse_quiz_content('{"title": "Пусто", "questions": []}')
    with pytest.raises(ValueError):
        parse_quiz_content("Совсем не JSON и без скобок")
    with pytest.raises(ValueError):
        parse_quiz_content("")


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("Not JSON")
        return self._payload


def _api_ok_payload(questions_count=10, title="Тест"):
    quiz = {"title": title, "questions": [_valid_question(f"Вопрос номер {i}?", i % 4) for i in range(questions_count)]}
    return {"choices": [{"message": {"role": "assistant", "content": json.dumps(quiz, ensure_ascii=False)}}]}


def test_generate_quiz_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(LLMError) as exc_info:
        generate_quiz("Какой-то учебный текст для генерации теста.")
    assert "OPENROUTER_API_KEY" in str(exc_info.value)


def test_generate_quiz_fallback_on_429_and_bad_json(monkeypatch):
    monkeypatch.setenv(
        "FREE_MODELS",
        "model-a:free,model-b:free,model-c:free,model-d:free,model-e:free",
    )
    monkeypatch.setattr(config, "MAX_MODEL_ATTEMPTS", 5)

    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        model = json["model"]
        if model == "model-a:free":
            return FakeResponse(status_code=429, text="Rate limit exceeded")
        if model == "model-b:free":
            return FakeResponse(status_code=200, payload={"choices": [{"message": {"content": "не json"}}]})
        if model == "model-c:free":
            # HTTP 200, но ошибка провайдера в теле
            return FakeResponse(status_code=200, payload={"error": {"message": "Provider overloaded"}})
        return FakeResponse(status_code=200, payload=_api_ok_payload(10, title="От модели C/D"))

    monkeypatch.setattr("llm.requests.post", fake_post)
    quiz = generate_quiz("Учебный материал для теста.")
    assert quiz.title == "От модели C/D"
    assert calls == ["model-a:free", "model-b:free", "model-c:free", "model-d:free"]


def test_generate_quiz_auth_error_stops_immediately(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        return FakeResponse(status_code=401, text="Invalid API key")

    monkeypatch.setattr("llm.requests.post", fake_post)
    with pytest.raises(LLMError) as exc_info:
        generate_quiz("Учебный материал для теста.")
    assert "авторизац" in str(exc_info.value).lower()
    assert len(calls) == 1  # не перебираем остальные модели при неверном ключе


def test_generate_quiz_all_models_failed_raises_llm_error(monkeypatch):
    monkeypatch.setattr("llm.requests.post", lambda *a, **k: FakeResponse(status_code=503, text="Unavailable"))
    with pytest.raises(LLMError) as exc_info:
        generate_quiz("Учебный материал для теста.")
    assert "перегружены" in str(exc_info.value)
