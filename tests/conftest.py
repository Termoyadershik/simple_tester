"""Общие фикстуры и генератор минимальных PDF для тестов (без внешних библиотек)."""

import io
import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter

# Гарантируем, что корень проекта доступен для импорта модулей
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import tokens  # noqa: E402


def make_text_pdf(pages_text: list[str]) -> bytes:
    """Создаёт валидный PDF с текстовыми страницами (один элемент списка = одна страница)."""
    num_pages = len(pages_text)
    objects: list[bytes] = []

    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(num_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")

    for i, text in enumerate(pages_text):
        page_obj_id = 4 + 2 * i
        content_obj_id = 5 + 2 * i

        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>"
        ).encode("ascii")

        ops = ["BT /F1 12 Tf 50 740 Td 16 TL"]
        for line_no, line in enumerate(text.split("\n")):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if line_no > 0:
                ops.append("T*")
            ops.append(f"({escaped}) Tj")
        ops.append("ET")
        stream = " ".join(ops).encode("latin-1", errors="replace")

        stream_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(stream_obj)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for obj_id, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{obj_id} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"

    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def make_blank_pdf(num_pages: int = 3, password: str | None = None) -> bytes:
    """Создаёт PDF из пустых страниц (имитация скана); опционально шифрует паролем."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    if password is not None:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def isolate_external_services(monkeypatch):
    """По умолчанию в тестах нет реальных HTTP-запросов наружу (их можно переопределить в тесте)."""
    monkeypatch.setattr(tokens, "get_effective_context_window", lambda models=None: 32768)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")

    def _forbidden_http(*args, **kwargs):
        raise AssertionError("Реальные HTTP-запросы во внешние сервисы в тестах запрещены")

    monkeypatch.setattr("llm.requests.post", _forbidden_http)
    monkeypatch.setattr("tokens.requests.get", _forbidden_http)
