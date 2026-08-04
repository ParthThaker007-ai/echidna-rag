# tests/test_ingestion.py

from ingestion import extract_text_pages_from_bytes, SUPPORTED_EXTENSIONS


def test_txt_extraction_returns_single_page_with_no_page_number():
    content = b"Some sample document text about missiles and aircraft."
    pages = extract_text_pages_from_bytes("sample.txt", content)
    assert len(pages) == 1
    text, page_number = pages[0]
    assert "missiles" in text
    assert page_number is None


def test_unsupported_extension_raises():
    try:
        extract_text_pages_from_bytes("sample.docx", b"whatever")
        assert False, "expected ValueError for unsupported extension"
    except ValueError:
        pass


def test_supported_extensions_set_matches_expected():
    assert SUPPORTED_EXTENSIONS == {".txt", ".md", ".pdf"}
