import pytest

import config
from pdf_utils import PdfError, extract_pdf_text, normalize_text
from tests.conftest import make_blank_pdf, make_text_pdf

PAGE_1 = "Introduction to photosynthesis and plant cells in biology.\nSecond line of chapter one."
PAGE_2 = "Chloroplasts contain chlorophyll and capture light energy.\nMore details about thylakoids here."
PAGE_3 = "Mitochondria produce ATP through cellular respiration processes.\nExtra facts about enzymes."


def test_extract_all_pages_by_default():
    pdf = make_text_pdf([PAGE_1, PAGE_2, PAGE_3])
    result = extract_pdf_text(pdf, None, None)
    assert result.total_pages == 3
    assert result.page_start == 1
    assert result.page_end == 3
    assert "photosynthesis" in result.text
    assert "Chloroplasts" in result.text
    assert "Mitochondria" in result.text


def test_extract_selected_page_range_inclusive():
    pdf = make_text_pdf([PAGE_1, PAGE_2, PAGE_3])
    result = extract_pdf_text(pdf, 2, 2)
    assert result.page_start == 2
    assert result.page_end == 2
    assert "Chloroplasts" in result.text
    assert "photosynthesis" not in result.text
    assert "Mitochondria" not in result.text


def test_extract_partial_open_range():
    pdf = make_text_pdf([PAGE_1, PAGE_2, PAGE_3])
    result = extract_pdf_text(pdf, None, 2)
    assert result.page_start == 1
    assert result.page_end == 2
    assert "photosynthesis" in result.text
    assert "Mitochondria" not in result.text


@pytest.mark.parametrize(
    "start,end",
    [
        (0, 2),      # меньше 1
        (-1, 2),     # отрицательная страница
        (3, 2),      # начало больше конца
        (1, 99),     # выход за последнюю страницу
        (4, None),   # первая страница больше общего числа
    ],
)
def test_invalid_page_ranges_rejected(start, end):
    pdf = make_text_pdf([PAGE_1, PAGE_2, PAGE_3])
    with pytest.raises(PdfError) as exc_info:
        extract_pdf_text(pdf, start, end)
    assert "1–3" in str(exc_info.value)


def test_non_pdf_bytes_rejected():
    with pytest.raises(PdfError):
        extract_pdf_text(b"This is definitely not a PDF file at all", None, None)


def test_oversized_pdf_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_PDF_BYTES", 50)
    pdf = make_text_pdf([PAGE_1])
    with pytest.raises(PdfError) as exc_info:
        extract_pdf_text(pdf, None, None)
    assert "размер" in str(exc_info.value).lower()


def test_blank_scan_like_pdf_rejected():
    pdf = make_blank_pdf(num_pages=2)
    with pytest.raises(PdfError) as exc_info:
        extract_pdf_text(pdf, None, None)
    assert "текстов" in str(exc_info.value).lower()


def test_password_protected_pdf_rejected():
    pdf = make_blank_pdf(num_pages=1, password="secret123")
    with pytest.raises(PdfError) as exc_info:
        extract_pdf_text(pdf, None, None)
    assert "парол" in str(exc_info.value).lower()


def test_normalize_text_collapses_whitespace():
    raw = "Привет,\xa0мир!\r\n\r\n\r\n\r\n  Вторая\t\tстрока  "
    assert normalize_text(raw) == "Привет, мир!\n\nВторая строка"
