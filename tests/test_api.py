import json

import pytest
from fastapi.testclient import TestClient

import config
import tokens
from main import app
from tests.conftest import make_text_pdf

client = TestClient(app)


def _quiz_json(count=5):
    return {
        "title": "Тест по тексту",
        "questions": [
            {
                "question": f"Вопрос номер {i}?",
                "options": ["Первый вариант", "Второй вариант", "Третий вариант", "Четвёртый вариант"],
                "correct_index": i % 4,
                "explanation": "Пояснение, почему правильный вариант верный согласно тексту.",
            }
            for i in range(count)
        ],
    }


class FakeResponse:
    status_code = 200
    text = "OK"

    def json(self):
        return {"choices": [{"message": {"content": json.dumps(_quiz_json(), ensure_ascii=False)}}]}


def test_index_and_health():
    r = client.get("/")
    assert r.status_code == 200
    assert "AI-конструктор тестов" in r.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}


def test_estimate_text_returns_only_percent_no_tokens():
    long_text = ("Фотосинтез — это процесс преобразования световой энергии в химическую. " * 30).strip()
    r = client.post("/api/estimate", data={"text": long_text})
    assert r.status_code == 200
    data = r.json()

    # Проверяем, что пользователю НЕ отдаются количества токенов
    assert set(data.keys()) == {"usage_percent", "status", "total_pages", "page_start", "page_end"}
    assert isinstance(data["usage_percent"], int)
    assert data["usage_percent"] > 0
    assert data["status"] in ("ok", "warn", "over")
    assert data["total_pages"] is None


def test_estimate_empty_text_is_zero_percent():
    r = client.post("/api/estimate", data={"text": ""})
    assert r.status_code == 200
    data = r.json()
    assert data["usage_percent"] == 0
    assert data["status"] == "ok"


def test_estimate_large_cyrillic_text_over_default_1mb_multipart_limit():
    # Больше 1 МБ в UTF-8: раньше Starlette отклонял такое поле с английской ошибкой 1024KB
    huge_text = "Фотосинтез и клеточное дыхание растений. " * 60000
    assert len(huge_text.encode("utf-8")) > 1024 * 1024
    r = client.post("/api/estimate", data={"text": huge_text})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "over"
    assert data["usage_percent"] > 100

    r_gen = client.post("/api/generate", data={"text": huge_text})
    assert r_gen.status_code == 400
    assert "превышает" in r_gen.json()["detail"]


def test_estimate_pdf_with_page_range():
    page1 = "Photosynthesis converts light energy into chemical energy in plants. " * 60
    page2 = "Mitochondria generate ATP through cellular respiration in eukaryotic cells. " * 60
    pdf_bytes = make_text_pdf([page1, page2])

    r_all = client.post(
        "/api/estimate",
        files={"file": ("biology.pdf", pdf_bytes, "application/pdf")},
        data={"page_start": "", "page_end": ""},
    )
    assert r_all.status_code == 200
    d_all = r_all.json()
    assert d_all["total_pages"] == 2
    assert d_all["page_start"] == 1
    assert d_all["page_end"] == 2

    r_page1 = client.post(
        "/api/estimate",
        files={"file": ("biology.pdf", pdf_bytes, "application/pdf")},
        data={"page_start": "1", "page_end": "1"},
    )
    assert r_page1.status_code == 200
    d_one = r_page1.json()
    assert d_one["total_pages"] == 2
    assert d_one["page_start"] == 1
    assert d_one["page_end"] == 1
    assert d_one["usage_percent"] < d_all["usage_percent"]


def test_estimate_invalid_page_number_string_returns_400():
    pdf_bytes = make_text_pdf(["Some valid text on the page for a nice test quiz generation."])
    r = client.post(
        "/api/estimate",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"page_start": "abc", "page_end": "2"},
    )
    assert r.status_code == 400
    assert "целым числом" in r.json()["detail"]


def test_estimate_invalid_range_returns_400():
    pdf_bytes = make_text_pdf([
        "Page one text that is long enough to pass the minimum characters check easily.",
        "Page two text that is long enough to pass the minimum characters check easily.",
    ])
    r = client.post(
        "/api/estimate",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"page_start": "2", "page_end": "1"},
    )
    assert r.status_code == 400
    assert "1–2" in r.json()["detail"]


def test_generate_blocks_over_limit_without_calling_llm(monkeypatch):
    monkeypatch.setattr(tokens, "estimate_tokens", lambda _t: 10**9)
    r = client.post("/api/generate", data={"text": "Очень длинный материал, который превышает лимит."})
    assert r.status_code == 400
    assert "превышает" in r.json()["detail"]
    assert "%" in r.json()["detail"]
    # В сообщении нет сырых количеств токенов
    assert str(10**9) not in r.json()["detail"]


def test_generate_empty_text_returns_400():
    r = client.post("/api/generate", data={"text": "   "})
    assert r.status_code == 400


def test_generate_success_with_mocked_openrouter(monkeypatch):
    monkeypatch.setattr("llm.requests.post", lambda *args, **kwargs: FakeResponse())
    text = "Фотосинтез происходит в хлоропластах растительных клеток при участии хлорофилла. " * 10
    r = client.post("/api/generate", data={"text": text})
    assert r.status_code == 200
    data = r.json()
    assert data["title"] == "Тест по тексту"
    assert len(data["questions"]) == 5
    first = data["questions"][0]
    assert set(first.keys()) == {"question", "options", "correct_index", "explanation"}
    assert len(first["options"]) == 4
