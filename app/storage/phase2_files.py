import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

MAX_BYTES = 10 * 1024 * 1024

ALLOWED = {".pdf", ".txt", ".csv", ".docx", ".html", ".htm", ".md"}


class InvalidDocument(ValueError):
    pass


@dataclass(frozen=True)
class StagedFile:
    path: Path
    filename: str
    digest: str
    size: int
    suffix: str


class LocalDocumentStorage:
    def __init__(self, root: Path):

        self.root = root.resolve()

        self.quarantine = self.root / "quarantine"

        self.quarantine.mkdir(parents=True, exist_ok=True)

    def stage(self, stream: BinaryIO, filename: str) -> StagedFile:

        # Use the filename only for display.
        name = Path(filename.replace("\\", "/")).name

        suffix = Path(name).suffix.lower()

        if suffix not in ALLOWED or len(name) > 255 or "\x00" in name:
            raise InvalidDocument("Unsupported filename or format")

        digest = hashlib.sha256()
        size = 0

        fd, raw_path = tempfile.mkstemp(dir=self.quarantine, suffix=suffix)

        path = Path(raw_path)

        try:
            with os.fdopen(fd, "wb") as out:
                while block := stream.read(64 * 1024):
                    size += len(block)

                    if size > MAX_BYTES:
                        raise InvalidDocument("Maximum file size is 10 MiB")

                    digest.update(block)
                    out.write(block)

            if not size:
                raise InvalidDocument("Empty document")

            return StagedFile(
                path=path,
                filename=name,
                digest=digest.hexdigest(),
                size=size,
                suffix=suffix,
            )

        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def publish(self, staged: StagedFile, document_id: str, version: int) -> Path:

        doc_id = str(UUID(document_id))

        if version < 1:
            raise ValueError("Invalid version")

        directory = self.root / "originals" / doc_id / f"v{version}"

        directory.mkdir(parents=True, exist_ok=True)

        destination = directory / ("original" + staged.suffix)

        if destination.exists():
            raise FileExistsError(destination)

        os.replace(staged.path, destination)

        return destination

    def remove_version(self, document_id: str, version: int) -> None:
        directory = self.root / "originals" / str(UUID(document_id)) / f"v{version}"
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            pass

    def remove_document(self, document_id: str) -> None:

        directory = self.root / "originals" / str(UUID(document_id))

        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            pass
