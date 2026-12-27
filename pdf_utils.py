"""Обработка PDF исключительно средствами Python (без ИИ и внешних сервисов)."""

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

import config


class PdfError(Exception):
    """Ошибка чтения PDF или невалидного диапазона страниц (понятное сообщение для пользователя)."""

    status_code = 400


@dataclass(frozen=True)
class PdfExtractResult:
    text: str
    total_pages: int
    page_start: int
    page_end: int


def normalize_text(raw: str) -> str:
    """Лёгкая очистка текста: переводы строк, пробелы, мягкие переносы, пустые строки."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # мягкий перенос (shy)
    text = text.replace("\xa0", " ")   # неразрывный пробел
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(
    file_bytes: bytes,
    page_start: int | None = None,
    page_end: int | None = None,
) -> PdfExtractResult:
    """Извлекает текст из диапазона страниц PDF (нумерация с 1, включительно).

    Пустые page_start / page_end означают соответственно первую и последнюю страницу.
    """
    if not file_bytes:
        raise PdfError("Файл PDF пуст.")

    if len(file_bytes) > config.MAX_PDF_BYTES:
        raise PdfError(
            f"Размер PDF превышает {config.MAX_PDF_MB} МБ. "
            "Загрузите файл меньшего размера или вставьте нужный текст вручную."
        )

    if b"%PDF-" not in file_bytes[:1024]:
        raise PdfError("Загруженный файл не является PDF-документом.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PdfError("Не удалось прочитать PDF: файл повреждён или имеет неверный формат.") from exc

    if reader.is_encrypted:
        decrypted = False
        try:
            decrypted = bool(reader.decrypt(""))
        except Exception:
            decrypted = False
        if not decrypted:
            raise PdfError("PDF защищён паролем. Снимите защиту или вставьте текст вручную.")

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PdfError("Не удалось прочитать страницы PDF.") from exc

    if total_pages == 0:
        raise PdfError("PDF не содержит страниц.")

    start = 1 if page_start is None else page_start
    end = total_pages if page_end is None else page_end

    if start < 1 or end < 1 or start > total_pages or end > total_pages or start > end:
        raise PdfError(
            f"Некорректный диапазон страниц. Укажите страницы в пределах 1–{total_pages}, "
            "где «С страницы» не больше «По страницу»."
        )

    pages_text: list[str] = []
    for index in range(start - 1, end):
        try:
            raw = reader.pages[index].extract_text() or ""
        except Exception:
            # Одна проблемная страница не должна ронять весь документ
            raw = ""
        pages_text.append(raw)

    text = normalize_text("\n\n".join(pages_text))

    if len(text) < config.MIN_PDF_TEXT_CHARS:
        raise PdfError(
            "В выбранных страницах не найден текстовый слой. "
            "Похоже, PDF состоит из сканов (изображений) или выбрана пустая страница — "
            "попробуйте другой диапазон страниц или вставьте текст вручную."
        )

    return PdfExtractResult(
        text=text,
        total_pages=total_pages,
        page_start=start,
        page_end=end,
    )
