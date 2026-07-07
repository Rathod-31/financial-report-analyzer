"""
utils/hash_utils.py

PURPOSE:
    File hashing and incremental ingestion safety.
    Prevents duplicate indexing of unchanged files.
    Detects changed files and triggers re-indexing.

DESIGN:
    - SHA256 hash of full file content = stable file ID
    - Hash registry stored as JSON
    - On upload: check hash → skip if same → re-index if changed
    - On re-index: delete old chunks by file_hash before inserting new ones

USAGE:
    from utils.hash_utils import HashRegistry
    registry = HashRegistry()
    status = registry.check_file("path/to/report.pdf")
    # status = "new" | "unchanged" | "changed"
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime

from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
HASH_REGISTRY_PATH = Path(__file__).parent.parent / "storage" / "hash_registry.json"


# ---------------------------------------------------------------------------
# HASH UTILITIES
# ---------------------------------------------------------------------------

def compute_file_hash(file_path: str | Path) -> str:
    """
    Compute SHA256 hash of a file's full content.
    Stable across runs — same file = same hash always.

    Args:
        file_path: Path to the file

    Returns:
        Hex string SHA256 hash

    Raises:
        FileNotFoundError: If file does not exist
        IOError: If file cannot be read
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    sha256 = hashlib.sha256()

    try:
        with open(file_path, "rb") as f:
            # Read in chunks to handle large PDFs
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        file_hash = sha256.hexdigest()
        logger.info(
            "File hash computed",
            extra={
                "file": file_path.name,
                "hash_prefix": file_hash[:12],
                "size_kb": round(file_path.stat().st_size / 1024, 2),
            }
        )
        return file_hash

    except IOError as e:
        logger.error(f"Cannot read file for hashing: {file_path} — {e}")
        raise


def compute_text_hash(text: str) -> str:
    """
    Compute SHA256 hash of a text string.
    Used for stable chunk IDs.

    Args:
        text: Text content to hash

    Returns:
        First 16 chars of hex SHA256 (sufficient for chunk ID uniqueness)
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compute_chunk_id(text: str, page: int, source: str) -> str:
    """
    Generate stable chunk ID from content + position.
    Same content on same page from same file = same chunk ID.
    Ensures idempotent re-indexing.

    Args:
        text: Chunk text content
        page: Page number
        source: Source filename

    Returns:
        Stable chunk ID string
    """
    raw = f"{source}::page{page}::{text[:100]}"
    return compute_text_hash(raw)


# ---------------------------------------------------------------------------
# HASH REGISTRY
# ---------------------------------------------------------------------------

class HashRegistry:
    """
    Persistent registry of file hashes.
    Tracks which files have been indexed and their hash at index time.

    Storage format (JSON):
    {
        "filename.pdf": {
            "hash": "sha256hex...",
            "indexed_at": "2024-01-01T00:00:00",
            "chunk_count": 42,
            "status": "indexed"
        }
    }
    """

    def __init__(
        self,
        registry_path: Path = HASH_REGISTRY_PATH
    ):
        self.registry_path = Path(registry_path)
        self._registry: dict = {}
        self._load()

    def _load(self) -> None:
        """Load registry from disk. Create empty if not exists."""
        try:
            if self.registry_path.exists():
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    self._registry = json.load(f)
                logger.info(
                    "Hash registry loaded",
                    extra={
                        "path": str(self.registry_path),
                        "entries": len(self._registry),
                    }
                )
            else:
                self._registry = {}
                self._save()
                logger.info(
                    "Hash registry created (new)",
                    extra={"path": str(self.registry_path)}
                )
        except json.JSONDecodeError as e:
            logger.error(
                f"Hash registry corrupted — resetting: {e}",
                extra={"path": str(self.registry_path)}
            )
            self._registry = {}
            self._save()

    def _save(self) -> None:
        """Persist registry to disk."""
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump(self._registry, f, indent=2)
        except IOError as e:
            logger.error(f"Cannot save hash registry: {e}")

    def check_file(self, file_path: str | Path) -> dict:
        """
        Check if a file needs to be ingested.

        Returns dict with:
            status: "new" | "unchanged" | "changed"
            current_hash: SHA256 of current file
            previous_hash: SHA256 at last index time (None if new)
            filename: file name

        Logic:
            - If file never indexed → "new"
            - If file indexed and hash same → "unchanged" → SKIP
            - If file indexed but hash differs → "changed" → RE-INDEX
        """
        file_path = Path(file_path)
        filename = file_path.name

        try:
            current_hash = compute_file_hash(file_path)
        except (FileNotFoundError, IOError) as e:
            logger.error(f"Cannot hash file: {file_path} — {e}")
            return {
                "status": "error",
                "error": str(e),
                "filename": filename,
                "current_hash": None,
                "previous_hash": None,
            }

        if filename not in self._registry:
            logger.info(
                "File status: NEW — will be indexed",
                extra={"file": filename, "hash_prefix": current_hash[:12]}
            )
            return {
                "status": "new",
                "filename": filename,
                "current_hash": current_hash,
                "previous_hash": None,
            }

        previous_hash = self._registry[filename]["hash"]

        if current_hash == previous_hash:
            logger.info(
                "File status: UNCHANGED — skipping ingestion",
                extra={"file": filename, "hash_prefix": current_hash[:12]}
            )
            return {
                "status": "unchanged",
                "filename": filename,
                "current_hash": current_hash,
                "previous_hash": previous_hash,
            }

        else:
            logger.warning(
                "File status: CHANGED — will re-index",
                extra={
                    "file": filename,
                    "old_hash": previous_hash[:12],
                    "new_hash": current_hash[:12],
                }
            )
            return {
                "status": "changed",
                "filename": filename,
                "current_hash": current_hash,
                "previous_hash": previous_hash,
            }

    def mark_indexed(
        self,
        file_path: str | Path,
        file_hash: str,
        chunk_count: int = 0
    ) -> None:
        """
        Mark a file as successfully indexed.
        Call this AFTER successful ingestion + indexing.

        Args:
            file_path: Path to the file
            file_hash: SHA256 hash of the file
            chunk_count: Number of chunks indexed
        """
        filename = Path(file_path).name
        self._registry[filename] = {
            "hash": file_hash,
            "indexed_at": datetime.utcnow().isoformat(),
            "chunk_count": chunk_count,
            "status": "indexed",
            "file_path": str(file_path),
        }
        self._save()
        logger.info(
            "File marked as indexed in registry",
            extra={
                "file": filename,
                "hash_prefix": file_hash[:12],
                "chunk_count": chunk_count,
            }
        )

    def mark_failed(
        self,
        file_path: str | Path,
        reason: str
    ) -> None:
        """
        Mark a file as failed ingestion.

        Args:
            file_path: Path to the file
            reason: Failure reason
        """
        filename = Path(file_path).name
        entry = self._registry.get(filename, {})
        entry.update({
            "status": "failed",
            "failed_at": datetime.utcnow().isoformat(),
            "failure_reason": reason,
        })
        self._registry[filename] = entry
        self._save()
        logger.error(
            "File marked as FAILED in registry",
            extra={"file": filename, "reason": reason}
        )

    def remove_file(self, filename: str) -> None:
        """
        Remove a file from registry (e.g., when user deletes a document).

        Args:
            filename: Just the filename, not full path
        """
        if filename in self._registry:
            del self._registry[filename]
            self._save()
            logger.info(
                "File removed from registry",
                extra={"file": filename}
            )
        else:
            logger.warning(
                "File not found in registry for removal",
                extra={"file": filename}
            )

    def get_all_indexed_files(self) -> list[dict]:
        """
        Return list of all successfully indexed files.

        Returns:
            List of dicts with file info
        """
        return [
            {"filename": k, **v}
            for k, v in self._registry.items()
            if v.get("status") == "indexed"
        ]

    def get_file_info(self, filename: str) -> Optional[dict]:
        """
        Get registry entry for a specific file.

        Args:
            filename: Just the filename

        Returns:
            Registry entry dict or None
        """
        return self._registry.get(filename)

    def is_indexed(self, file_path: str | Path) -> bool:
        """
        Quick check: is this file already indexed?

        Args:
            file_path: Path to file

        Returns:
            True if file is indexed and unchanged
        """
        result = self.check_file(file_path)
        return result["status"] == "unchanged"

    def summary(self) -> dict:
        """Return summary stats of registry."""
        total = len(self._registry)
        indexed = sum(
            1 for v in self._registry.values()
            if v.get("status") == "indexed"
        )
        failed = sum(
            1 for v in self._registry.values()
            if v.get("status") == "failed"
        )
        return {
            "total_files": total,
            "indexed": indexed,
            "failed": failed,
            "registry_path": str(self.registry_path),
        }

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"HashRegistry(total={s['total_files']}, "
            f"indexed={s['indexed']}, failed={s['failed']})"
        )
    
