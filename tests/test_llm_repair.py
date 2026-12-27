"""Тесты проверки, исправления и восстановления «битых» JSON-ответов от нейросети."""

import json
import json as json_std

import pytest

import config
from llm import LLMError, generate_quiz, parse_quiz_content


def _q(text="В каком органе происходит фотосинтез?", options=None, correct=1, expl=None):
    d = {
        "question": text,
        "options": options or ["Корень", "Лист", "Ствол", "Цветок"],
        "correct_index": correct,
    }
    if expl is not None:
        d["explanation"] = expl
    return d


def _valid_expl():
    return "Фотосинтез происходит в листьях растений, где находятся хлоропласты с хлорофиллом."


# --- 1. Синтаксические ошибки JSON ---

def test_repair_trailing_commas():
    content = """
    {
      "title": "Ботаника",
      "questions": [
        {
          "question": "В каком органе происходит фотосинтез?",
          "options": ["Корень", "Лист", "Ствол", "Цветок",],
          "correct_index": 1,
          "explanation": "Фотосинтез идёт в листьях благодаря хлоропластам.",
        },
      ],
    }
    """
    quiz = parse_quiz_content(content)
    assert quiz.title == "Ботаника"
    assert len(quiz.questions) == 1


def test_repair_single_quotes_python_style():
    content = "{'title': 'Тест', 'questions': [{'question': 'Что такое ATP?', 'options': ['Белок', 'Энергетическая молекула', 'Жир', 'Витамин'], 'correct_index': 1, 'explanation': 'ATP — универсальный источник энергии в клетке.'}]}"
    quiz = parse_quiz_content(content)
    assert len(quiz.questions) == 1
    assert quiz.questions[0].correct_index == 1


def test_repair_unescaped_quotes_and_newlines_inside_strings():
    content = (
        '{\n'
        '  "title": "Тест",\n'
        '  "questions": [\n'
        '    {\n'
        '      "question": "Кто написал роман "Война и мир"?",\n'
        '      "options": ["Пушкин", "Толстой", "Достоевский", "Чехов"],\n'
        '      "correct_index": 1,\n'
        '      "explanation": "Роман "Война и мир" написал Лев Толстой."\n'
        '    }\n'
        '  ]\n'
        '}'
    )
    quiz = parse_quiz_content(content)
    assert len(quiz.questions) == 1
    assert quiz.questions[0].correct_index == 1


def test_repair_truncated_json_salvages_completed_questions():
    questions = [
        _q(f"Вопрос номер {i} по биологии?", correct=i % 4, expl=_valid_expl())
        for i in range(10)
    ]
    full = json.dumps({"title": "Биология", "questions": questions}, ensure_ascii=False)
    # Обрезаем JSON посреди 8-го вопроса (как при finish_reason="length")
    cut_pos = full.find(f"Вопрос номер 7") + 15
    truncated = full[:cut_pos]

    quiz = parse_quiz_content(truncated)
    assert quiz.title == "Биология"
    assert len(quiz.questions) == 7  # первые 7 целых вопросов спасены!


def test_strip_think_tags_and_multiple_json_objects():
    first_bad = json.dumps({"foo": "bar", "note": "здесь нет вопросов"}, ensure_ascii=False)
    real = json.dumps({"title": "Хороший", "questions": [_q(expl=_valid_expl())]}, ensure_ascii=False)
    content = f"<think>Нужно решить задачу... пример {{не json}}</think>\n{first_bad}\nВот итог:\n{real}\nКомментарий после."
    quiz = parse_quiz_content(content)
    assert quiz.title == "Хороший"
    assert len(quiz.questions) == 1


def test_two_concatenated_quiz_objects_merges_and_dedupes():
    obj1 = json.dumps({"title": "Первый", "questions": [_q("Первый вопрос теста?", expl=_valid_expl())]}, ensure_ascii=False)
    obj2 = json.dumps({"title": "Второй", "questions": [
        _q("Первый вопрос теста?", expl=_valid_expl()),  # дубль из первого блока — не задвоится
        _q("Вопрос А про фотосинтез?", expl=_valid_expl()),
        _q("Вопрос Б про клетки?", expl=_valid_expl()),
        _q("Вопрос В про генетику?", expl=_valid_expl()),
    ]}, ensure_ascii=False)
    quiz = parse_quiz_content(obj1 + "\n\n" + obj2)
    assert len(quiz.questions) == 4  # 1 из первого блока + 3 новых из второго (дубль исключён)


# --- 2. Альтернативные имена полей и форматы ---

def test_options_as_dict_and_correct_answer_text():
    item = {
        "question": "Какая планета ближе всего к Солнцу?",
        "options": {"А": "Венера", "Б": "Меркурий", "В": "Марс", "Г": "Земля"},
        "correct_answer": "Меркурий",
    }
    quiz = parse_quiz_content(json.dumps({"title": "Космос", "questions": [item]}, ensure_ascii=False))
    assert quiz.questions[0].options == ["Венера", "Меркурий", "Марс", "Земля"]
    assert quiz.questions[0].correct_index == 1


def test_options_as_newline_string_and_letter_answer():
    item = {
        "question": "Какой газ преобладает в атмосфере Земли?",
        "options": "А) Кислород\nБ) Азот\nВ) Углекислый газ\nГ) Водород",
        "correct_answer": "Б",
    }
    quiz = parse_quiz_content(json.dumps({"questions": [item]}, ensure_ascii=False))
    assert len(quiz.questions[0].options) == 4
    assert quiz.questions[0].options[1] == "Азот"
    assert quiz.questions[0].correct_index == 1


def test_correct_answer_latin_letter_b():
    item = _q()
    del item["correct_index"]
    item["correct_answer"] = "B"
    item["explanation"] = _valid_expl()
    quiz = parse_quiz_content(json.dumps({"questions": [item]}, ensure_ascii=False))
    assert quiz.questions[0].correct_index == 1


def test_options_objects_with_is_correct_flag():
    item = {
        "question": "Какой прибор измеряет температуру?",
        "options": [
            {"text": "Барометр", "is_correct": False},
            {"text": "Термометр", "is_correct": True},
            {"text": "Амперметр", "is_correct": False},
            {"text": "Линейка", "is_correct": False},
        ],
        "explanation": _valid_expl(),
    }
    quiz = parse_quiz_content(json.dumps({"questions": [item]}, ensure_ascii=False))
    assert quiz.questions[0].options == ["Барометр", "Термометр", "Амперметр", "Линейка"]
    assert quiz.questions[0].correct_index == 1


def test_one_based_indices_are_shifted():
    items = [
        _q("Первый вопрос массива?", correct=1, expl=_valid_expl()),
        _q("Второй вопрос массива?", correct=2, expl=_valid_expl()),
        _q("Третий вопрос массива?", correct=3, expl=_valid_expl()),
        _q("Четвёртый вопрос массива?", correct=4, expl=_valid_expl()),  # индекс 4 выдаёт 1-based
    ]
    quiz = parse_quiz_content(json.dumps({"questions": items}, ensure_ascii=False))
    assert [q.correct_index for q in quiz.questions] == [0, 1, 2, 3]


def test_single_four_index_treated_as_last_option():
    item = _q(correct=4, expl=_valid_expl())
    quiz = parse_quiz_content(json.dumps({"questions": [item]}, ensure_ascii=False))
    assert quiz.questions[0].correct_index == 3


def test_missing_or_short_explanation_gets_fallback():
    items = [
        _q("Первый вопрос без пояснения?", correct=0, expl=None),
        _q("Второй вопрос с коротким пояснением?", correct=1, expl="Да"),
    ]
    quiz = parse_quiz_content(json.dumps({"questions": items}, ensure_ascii=False), source_text="")
    assert len(quiz.questions) == 2
    for q in quiz.questions:
        assert len(q.explanation) >= 5


def test_fallback_explanation_quotes_source_material():
    item = _q("В каком органе происходит фотосинтез?", options=["Корень", "Лист", "Ствол", "Цветок"], correct=1)
    source = "Растения поглощают воду корнями. Фотосинтез происходит в листьях растения. Корни закрепляют растение в почве."
    quiz = parse_quiz_content(json.dumps({"questions": [item]}, ensure_ascii=False), source_text=source)
    assert "листьях" in quiz.questions[0].explanation.lower()


def test_three_options_allowed_five_trimmed_and_markdown_stripped():
    q3 = _q("Вопрос с тремя вариантами?", options=["**Альфа**", "Бета", "Гамма"], correct=0, expl=_valid_expl())
    q5 = _q("Вопрос с пятью вариантами?", options=["Один", "Два", "Три", "Четыре", "Пять"], correct=2, expl=_valid_expl())
    quiz = parse_quiz_content(json.dumps({"questions": [q3, q5]}, ensure_ascii=False))
    assert len(quiz.questions) == 2
    assert quiz.questions[0].options == ["Альфа", "Бета", "Гамма"]
    assert len(quiz.questions[1].options) == 4
    assert quiz.questions[1].correct_index == 2


def test_nested_quiz_wrapper_and_snake_case_aliases():
    payload = {
        "quiz": {
            "title": "Вложенный тест",
            "questions": [
                {
                    "question_text": "Какой элемент имеет символ O?",
                    "variants": ["Водород", "Кислород", "Азот", "Углерод"],
                    "correct_option_index": 1,
                    "reason": "Символ O означает химический элемент кислород.",
                }
            ],
        }
    }
    quiz = parse_quiz_content(json.dumps(payload, ensure_ascii=False))
    assert quiz.title == "Вложенный тест"
    assert quiz.questions[0].options[1] == "Кислород"
    assert quiz.questions[0].correct_index == 1


def test_still_rejects_completely_unusable_answers():
    with pytest.raises(ValueError):
        parse_quiz_content('{"title": "Нет", "questions": [{"foo": 1}, {"question": "Нет вариантов?"}]}')
    with pytest.raises(ValueError):
        parse_quiz_content("Совершенно посторонний текст без структуры")


# --- 3. HTTP-взаимодействие: пустой content, параметры, откат при 400 ---

class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("Not JSON")
        return self._payload


def _wrap_content(content_str, finish_reason="stop", reasoning=None):
    msg = {"role": "assistant", "content": content_str}
    if reasoning:
        msg["reasoning"] = reasoning
    return {"choices": [{"finish_reason": finish_reason, "message": msg}], "usage": {"total_tokens": 1234}}


def test_http_400_optional_params_retries_same_model_without_them(monkeypatch):
    monkeypatch.setenv("FREE_MODELS", "only-model:free")
    monkeypatch.setattr(config, "USE_JSON_OBJECT_FORMAT", True)
    monkeypatch.setattr(config, "DISABLE_MODEL_REASONING", True)
    monkeypatch.setattr(config, "MAX_MODEL_ATTEMPTS", 3)

    sent_bodies = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_bodies.append(json)
        if "response_format" in json or "reasoning" in json:
            return FakeResponse(status_code=400, text="response_format is not supported by this provider")
        # Второй вызов к той же модели (без доп. параметров) — успешный, но с markdown-обёрткой
        quiz_json = json_dumps_quiz()
        return FakeResponse(200, _wrap_content(f"```json\n{quiz_json}\n```"))

    def json_dumps_quiz():
        return json.dumps({"title": "OK", "questions": [_q(expl=_valid_expl())]}, ensure_ascii=False)

    monkeypatch.setattr("llm.requests.post", fake_post)
    quiz = generate_quiz("Учебный материал про фотосинтез и листья растений.")

    assert quiz.title == "OK"
    assert len(sent_bodies) == 2  # оба вызова к одной и той же модели!
    assert "response_format" in sent_bodies[0] and "reasoning" in sent_bodies[0]
    assert "response_format" not in sent_bodies[1] and "reasoning" not in sent_bodies[1]


def test_empty_content_falls_back_to_next_model_and_truncated_repaired(monkeypatch):
    monkeypatch.setenv("FREE_MODELS", "model-reasoning:free,model-good:free")
    monkeypatch.setattr(config, "MAX_MODEL_ATTEMPTS", 3)

    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        if json["model"] == "model-reasoning:free":
            # Пустой content, т.к. всё ушло в reasoning
            return FakeResponse(200, _wrap_content("", finish_reason="length", reasoning="Думаю, думаю..."))
        # Вторая модель выдаёт 10 вопросов, ответ обрезан — восстанавливаем 7+
        qs = [_q(f"Качественный вопрос номер {i}?", correct=i % 4, expl=_valid_expl()) for i in range(10)]
        full = json_std.dumps({"title": "Восстановленный тест", "questions": qs}, ensure_ascii=False)
        cut = full[: full.find("Качественный вопрос номер 7") + 15]  # обрезан посреди 8-го вопроса
        return FakeResponse(200, _wrap_content(cut, finish_reason="length"))

    monkeypatch.setattr("llm.requests.post", fake_post)
    quiz = generate_quiz("Материал по биологии.")

    assert calls == ["model-reasoning:free", "model-good:free"]
    assert quiz.title == "Восстановленный тест"
    assert len(quiz.questions) == 7
