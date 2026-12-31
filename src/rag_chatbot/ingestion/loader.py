from pathlib import Path

import structlog
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader

log = structlog.get_logger(__name__)


def load_documents(data_folder: str = "data") -> list[Document]:
    p = Path(data_folder)
    if not p.exists():
        raise FileNotFoundError(f"The folder '{data_folder}' does not exist.")
    if not p.is_dir():
        raise NotADirectoryError(f"'{data_folder}' is not a directory.")

    files = sorted(f for f in p.iterdir() if f.is_file())
    log.info("loader.start", file_count=len(files))

    documents: list[Document] = []
    for item in files:
        if item.suffix.lower() != ".pdf":
            log.debug("loader.skip", file=item.name)
            continue
        try:
            loader = PyPDFLoader(str(item))
            documents.extend(loader.load())
        except Exception as exc:
            log.error("loader.error", file=item.name, error=str(exc))

    log.info("loader.done", total=len(documents))
    return documents
