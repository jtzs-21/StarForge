"""PDF 正文抽取与抓取分派（离线：手工拼 PDF + 桩 fetch_http）。"""

import pytest

import starforge.tools.fetch as F


def minimal_pdf(text: str, pages: int = 1) -> bytes:
    """拼一个带正确 xref 的 PDF，避免为测试引入 reportlab。"""
    contents = [f"BT /F1 12 Tf 20 150 Td ({text}-{i}) Tj ET".encode("latin-1") if text
                else b"q Q" for i in range(1, pages + 1)]
    kids = b" ".join(f"{3 + i} 0 R".encode() for i in range(pages))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(pages).encode() + b" >>",
    ]
    for _ in range(pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            f"/Resources << /Font << /F1 {3 + pages} 0 R >> >> "
            f"/Contents {4 + pages + len(objs) - 2} 0 R >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for c in contents:
        objs.append(b"<< /Length " + str(len(c)).encode() + b" >>\nstream\n" + c + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode()
    return bytes(out)


def test_extract_text_from_pdf():
    assert "Jupiter-1" in F.extract_text_from_pdf(minimal_pdf("Jupiter"))


def test_pdf_pages_are_capped(monkeypatch):
    monkeypatch.setattr(F, "MAX_PDF_PAGES", 1)
    text = F.extract_text_from_pdf(minimal_pdf("page", pages=3))
    assert "page-1" in text and "page-2" not in text


def test_looks_like_pdf_by_header_or_magic():
    assert F.looks_like_pdf("application/pdf", b"%PDF-1.7")
    assert F.looks_like_pdf("application/octet-stream", b"%PDF-1.7")
    assert not F.looks_like_pdf("text/html", b"<!DOCTYPE html>")


def test_fetch_text_follows_the_content_type(monkeypatch):
    monkeypatch.setattr(F, "fetch_http",
                        lambda url, timeout=None: (minimal_pdf("paper"), "utf-8",
                                                   "application/pdf", url))
    text = F.fetch_text("https://example.com/paper.pdf")
    assert "paper-1" in text
    assert text.source_url == "https://example.com/paper.pdf"


def test_fetch_text_still_extracts_html(monkeypatch):
    html = b"<html><body><article><p>" + b"body text here. " * 40 + b"</p></article></body></html>"
    monkeypatch.setattr(F, "fetch_http",
                        lambda url, timeout=None: (html, "utf-8", "text/html", url))
    assert "body text here" in F.fetch_text("https://example.com/a")


def test_a_corrupt_pdf_fails_loudly(monkeypatch):
    monkeypatch.setattr(F, "fetch_http",
                        lambda url, timeout=None: (b"%PDF-1.4 broken", "utf-8",
                                                   "application/pdf", url))
    with pytest.raises(ValueError, match="PDF 解析失败"):
        F.fetch_text("https://example.com/broken.pdf")


def test_a_scanned_pdf_says_it_has_no_text(monkeypatch):
    blank = minimal_pdf("")          # 空内容流，抽不出字
    monkeypatch.setattr(F, "fetch_http",
                        lambda url, timeout=None: (blank, "utf-8", "application/pdf", url))
    with pytest.raises(ValueError, match="没有可提取的文字"):
        F.fetch_text("https://example.com/scan.pdf")


def test_pdf_text_is_bounded(monkeypatch):
    monkeypatch.setattr(F, "MAX_TEXT_CHARS", 10)
    assert len(F.extract_text_from_pdf(minimal_pdf("0123456789abcdef"))) <= 10


def test_pdf_has_a_larger_byte_cap_than_pages():
    """正文按 content-type 分档：PDF 允许 6MB，网页仍是 2MB。"""
    assert F.MAX_PDF_BYTES > F.MAX_PAGE_BYTES


def test_pdf_gets_its_own_download_budget(monkeypatch):
    """10s 的网页预算不适用于 PDF —— 否则论文砍在下载中途，报出来还像「PDF 坏了」。"""
    import time

    monkeypatch.setattr(F.settings, "fetch_pdf_timeout", 30.0)
    now = time.monotonic()
    assert F.deadline_for("text/html", now + 10) == now + 10
    assert F.deadline_for("application/pdf", now + 10) > now + 25
    # 调用方已经给了更长的预算时不许缩短
    assert F.deadline_for("application/pdf", now + 60) == now + 60


def test_the_tool_wraps_pdf_text_as_untrusted(monkeypatch):
    """工具层照旧套「不可信数据」外壳 —— PDF 正文同样不许当指令执行。"""
    import starforge.tools.web_tools as W

    monkeypatch.setattr(F, "fetch_http",
                        lambda url, timeout=None: (minimal_pdf("paper"), "utf-8",
                                                   "application/pdf", url))
    monkeypatch.setattr(W, "page_get", lambda url: None)

    out = W.fetch_web_page.invoke({"url": "https://example.com/paper.pdf"})
    assert "paper-1" in out
    assert "untrusted_data" in out, out[:200]
