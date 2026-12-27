"""FastAPI-приложение: раздача фронтенда и API оценки объёма / генерации теста."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from llm import LLMError, generate_quiz
from pdf_utils import PdfError, extract_pdf_text, normalize_text
from tokens import estimate_usage

# Логи уровня INFO/WARNING наших модулей выводятся в терминал сервера
logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("urllib3").setLevel(logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Simple Tester — AI-конструктор тестов", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Потолок на размер текстового поля в multipart-форме (ограничение по токенам считается отдельно в tokens.py)
_FORM_LIMITS = {"max_part_size": config.MAX_FORM_TEXT_BYTES}


@app.exception_handler(StarletteHTTPException)
async def localized_http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Переводит технические ошибки парсинга форм Starlette на понятный русский язык."""
    detail = exc.detail
    if isinstance(detail, str) and (
        detail.startswith("Field exceeded maximum size")
        or detail.startswith("Too many fields")
        or detail.startswith("Too many files")
    ):
        exc = StarletteHTTPException(
            status_code=exc.status_code,
            detail=(
                "Слишком большой объём вставленного текста или данных формы. "
                "Сократите текст или выберите меньший диапазон страниц PDF."
            ),
            headers=exc.headers,
        )
    return await http_exception_handler(request, exc)


@dataclass(frozen=True)
class MaterialData:
    text: str
    total_pages: int | None
    page_start: int | None
    page_end: int | None


def _parse_page_arg(raw: str | None, label: str) -> int | None:
    if raw is None or not raw.strip():
        return None
    value = raw.strip()
    if not re.fullmatch(r"-?\d+", value):
        raise PdfError(f"{label} должно быть целым числом.")
    return int(value)


def resolve_material(
    text: str | None,
    file: UploadFile | None,
    page_start_raw: str | None,
    page_end_raw: str | None,
) -> MaterialData:
    """Общий разбор входных данных для /api/estimate и /api/generate."""
    p_start = _parse_page_arg(page_start_raw, "Номер первой страницы")
    p_end = _parse_page_arg(page_end_raw, "Номер последней страницы")

    has_file = file is not None and bool(file.filename)
    if has_file:
        filename = (file.filename or "").lower()
        if not filename.endswith(".pdf"):
            raise PdfError("Загрузите файл в формате PDF (расширение .pdf).")
        # Читаем не больше лимита + 1 байт, чтобы не загружать в память гигантские файлы
        data = file.file.read(config.MAX_PDF_BYTES + 1)
        result = extract_pdf_text(data, p_start, p_end)
        return MaterialData(
            text=result.text,
            total_pages=result.total_pages,
            page_start=result.page_start,
            page_end=result.page_end,
        )

    return MaterialData(
        text=normalize_text(text or ""),
        total_pages=None,
        page_start=None,
        page_end=None,
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/estimate", form_limits=_FORM_LIMITS)
def estimate(
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    page_start: str | None = Form(default=None),
    page_end: str | None = Form(default=None),
) -> dict:
    """Оценивает процент занятого объёма. Число токенов наружу НЕ отдаётся."""
    try:
        material = resolve_material(text, file, page_start, page_end)
    except PdfError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    usage = estimate_usage(material.text)
    return {
        "usage_percent": usage.percent,
        "status": usage.status,
        "total_pages": material.total_pages,
        "page_start": material.page_start,
        "page_end": material.page_end,
    }


@app.post("/api/generate", form_limits=_FORM_LIMITS)
def generate(
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    page_start: str | None = Form(default=None),
    page_end: str | None = Form(default=None),
) -> dict:
    """Проверяет лимит на сервере и генерирует тест через OpenRouter."""
    try:
        material = resolve_material(text, file, page_start, page_end)
    except PdfError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    if not material.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Введите текст или выберите PDF с текстовым слоем.",
        )

    usage = estimate_usage(material.text)
    if usage.status == "over":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Материал превышает допустимый объём (примерно {usage.percent}% от доступного лимита). "
                "Сократите текст или уменьшите диапазон страниц."
            ),
        )

    try:
        quiz = generate_quiz(material.text)
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return quiz.model_dump()
