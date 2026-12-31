from unittest.mock import MagicMock

import pytest
from langchain.schema import Document

from rag_chatbot.ingestion import loader as loader_mod


def test_load_documents_raises_for_missing_folder(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        loader_mod.load_documents(str(missing))


def test_load_documents_raises_for_file_path(tmp_path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        loader_mod.load_documents(str(file_path))


def test_load_documents_loads_txt_and_skips_unsupported(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Hello RAG chatbot.", encoding="utf-8")
    csv_file = tmp_path / "ignore.csv"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")

    docs = loader_mod.load_documents(str(tmp_path))

    assert len(docs) == 1
    assert docs[0].page_content == "Hello RAG chatbot."


def test_load_documents_continues_after_per_file_error(tmp_path, monkeypatch):
    bad_pdf = tmp_path / "a_bad.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    good_pdf = tmp_path / "b_good.pdf"
    good_pdf.write_bytes(b"fake pdf placeholder")

    def fake_pdf_loader(path):
        mock_loader = MagicMock()
        if path.endswith("a_bad.pdf"):
            mock_loader.load.side_effect = ValueError("corrupt PDF")
        else:
            mock_loader.load.return_value = [
                Document(page_content="Recovered content.", metadata={"source": path})
            ]
        return mock_loader

    monkeypatch.setattr(loader_mod, "PyPDFLoader", fake_pdf_loader)

    docs = loader_mod.load_documents(str(tmp_path))

    assert len(docs) == 1
    assert docs[0].page_content == "Recovered content."
