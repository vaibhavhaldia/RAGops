import csv
import io
from zipfile import BadZipFile, ZipFile

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from lxml import etree
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.storage.phase2_files import InvalidDocument, StagedFile

MAX_TEXT = 2_000_000
MAX_PAGES = 500
MAX_CHUNKS = 4_000
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(file: StagedFile) -> str:
    with ZipFile(file.path) as archive:
        entry = archive.getinfo("word/document.xml")
        if entry.file_size > MAX_TEXT * 4:
            raise InvalidDocument("DOCX document XML is too large")
        parser = etree.XMLParser(
            resolve_entities=False, no_network=True, load_dtd=False
        )
        root = etree.fromstring(archive.read(entry), parser=parser)
        if root.tag != WORD_NS + "document":
            raise InvalidDocument("Invalid DOCX document")
        return "\n".join(
            "".join(paragraph.itertext(WORD_NS + "t"))
            for paragraph in root.iter(WORD_NS + "p")
        )


def _pages(file: StagedFile):
    if file.suffix == ".pdf":
        with file.path.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise InvalidDocument("Encrypted PDFs are unsupported")
            if len(reader.pages) > MAX_PAGES:
                raise InvalidDocument("PDF exceeds 500 pages")
            for page in reader.pages:
                yield page.extract_text() or ""
        return
    if file.suffix == ".docx":
        yield _docx_text(file)
        return

    content = file.path.read_text(encoding="utf-8-sig")
    if any(ord(char) < 32 and char not in "\t\r\n" for char in content):
        raise InvalidDocument("Text files must contain UTF-8 text")
    if file.suffix in {".html", ".htm"}:
        soup = BeautifulSoup(content, "lxml")
        for element in soup(["script", "style", "noscript", "template", "head"]):
            element.decompose()
        content = soup.get_text(" ", strip=True)
    elif file.suffix == ".csv":
        source = csv.reader(io.StringIO(content, newline=""), strict=True)
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        for row in source:
            writer.writerow(row)
        content = output.getvalue()
    yield content


def load_chunks(file: StagedFile) -> list[Document]:
    chunks = []
    total_chars = 0
    try:
        for page, content in enumerate(_pages(file), start=1):
            total_chars += len(content)
            if total_chars > MAX_TEXT:
                raise InvalidDocument("Extracted text exceeds the size limit")
            for index, chunk in enumerate(SPLITTER.split_text(content)):
                chunks.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": file.filename,
                            "page": page,
                            "chunk_index": index,
                        },
                    )
                )
                if len(chunks) > MAX_CHUNKS:
                    raise InvalidDocument("Document exceeds the chunk limit")
    except (
        UnicodeError,
        csv.Error,
        BadZipFile,
        KeyError,
        etree.XMLSyntaxError,
        PyPdfError,
        NotImplementedError,
        RecursionError,
    ) as exc:
        raise InvalidDocument("Could not read the document format") from exc
    if not chunks:
        raise InvalidDocument("Document has no extractable text")
    return chunks
