import ctypes
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Iterable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import PurePosixPath

import cv2
import numpy as np
import send2trash
from PIL import Image

INDEX_SCHEMA_VERSION = "1"
INDEX_DB_FILENAME = "index.sqlite"
DISMISSED_PAIRS_FILENAME = "dismissed_pairs.sqlite"
# schema_meta keys of one-time invalidations, set once they have run for an index.
FRAME_SAMPLING_KEY = "frame_sampling"
STILL_DECODING_KEY = "still_decoding"

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".jfif",
    ".png",
    ".gif",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
]
VIDEO_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".webm"]
ALL_EXTENSIONS = IMAGE_EXTENSIONS + VIDEO_EXTENSIONS
ORIENTATION_TAG = 0x0112
# Sampled frames at least this similar to an already kept frame are not stored.
FRAME_DISTINCT_THRESHOLD = 0.95

_INITIALIZED_INDEX_DBS: set[str] = set()
_INITIALIZED_DISMISSED_DBS: set[str] = set()


@dataclass(frozen=True)
class MediaRecord:
    media_id: str
    path: str
    path_key: str
    folder_id: str
    folder_path: str
    folder_key: str
    relative_path: str
    media_type: str
    mtime: float
    size: int

    def to_metadata(self) -> dict:
        return {
            "media_id": self.media_id,
            "folder_id": self.folder_id,
        }


@dataclass(frozen=True)
class CompactResult:
    before_bytes: int
    after_bytes: int
    live_records: int
    dropped_orphans: int

    @property
    def saved_bytes(self) -> int:
        return max(0, self.before_bytes - self.after_bytes)


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _is_chroma_segment_dir(parent_dir: str, entry: str) -> bool:
    full = os.path.join(parent_dir, entry)
    if not os.path.isdir(full) or entry.startswith(".") or entry == "thumbnails":
        return False
    if os.path.exists(os.path.join(full, "header.bin")) or os.path.exists(
        os.path.join(full, "data_level0.bin")
    ):
        return True
    try:
        uuid.UUID(entry)
        return True
    except ValueError:
        return False


def _chroma_artifacts(db_path: str) -> list[str]:
    """Filenames and HNSW segment dir names owned by ChromaDB inside `db_path`."""
    if not os.path.isdir(db_path):
        return []
    sqlite_names = {"chroma.sqlite3", "chroma.sqlite3-wal", "chroma.sqlite3-shm"}
    artifacts = []
    for entry in sorted(os.listdir(db_path)):
        full = os.path.join(db_path, entry)
        if (
            entry in sqlite_names
            and os.path.isfile(full)
            or _is_chroma_segment_dir(db_path, entry)
        ):
            artifacts.append(entry)
    return artifacts


def db_size_bytes(db_path: str) -> int:
    """Total disk usage of ChromaDB and `index.sqlite` in `db_path` (excludes thumbnails)."""
    if not db_path or not os.path.isdir(db_path):
        return 0
    total = 0
    for name in _chroma_artifacts(db_path):
        full = os.path.join(db_path, name)
        if os.path.isfile(full):
            with suppress(OSError):
                total += os.path.getsize(full)
        elif os.path.isdir(full):
            for root, _, files in os.walk(full):
                for fname in files:
                    with suppress(OSError):
                        total += os.path.getsize(os.path.join(root, fname))
    for name in (
        INDEX_DB_FILENAME,
        f"{INDEX_DB_FILENAME}-wal",
        f"{INDEX_DB_FILENAME}-shm",
    ):
        full = os.path.join(db_path, name)
        if os.path.isfile(full):
            with suppress(OSError):
                total += os.path.getsize(full)
    return total


def _vacuum_sqlite(sqlite_path: str) -> None:
    if not os.path.isfile(sqlite_path):
        return
    conn = sqlite3.connect(sqlite_path, timeout=30.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
    finally:
        conn.close()


def compact_db(
    db_path: str,
    client=None,
    progress_callback=None,
    batch_size: int = 2000,
):
    """Rebuilds ChromaDB from stored embeddings, strips legacy fields, and vacuums SQLite.

    Closes `client` before swapping files (required on Windows to release HNSW handles)
    and returns `(new_client, CompactResult)`.
    """
    import chromadb

    db_dir = canonical_path(db_path)
    tmp_dir = os.path.join(db_dir, ".compact_tmp")
    backup_dir = os.path.join(db_dir, ".compact_backup")

    if os.path.exists(backup_dir) and not os.path.exists(
        os.path.join(db_dir, "chroma.sqlite3")
    ):
        raise RuntimeError(
            f"Previous compaction backup found at '{backup_dir}' without chroma.sqlite3; "
            "restore it manually before compacting again."
        )
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)

    start_time = time.perf_counter()
    print(f"Compacting database: {db_dir}")
    before_bytes = db_size_bytes(db_dir)
    store = IndexStore(db_dir)

    owns_client = client is None
    src_client = chromadb.PersistentClient(path=db_dir) if owns_client else client
    dst_client = None
    live_records = 0
    dropped_orphans = 0

    try:
        col_src = src_client.get_or_create_collection(
            name="images", metadata={"hnsw:space": "cosine"}
        )
        migrate_legacy_db(db_dir, col_src)
        store.reassign_nested_media()
        folder_by_media = store.folder_id_map()
        collection_meta = dict(col_src.metadata or {"hnsw:space": "cosine"})

        os.makedirs(tmp_dir, exist_ok=True)
        dst_client = chromadb.PersistentClient(path=tmp_dir)
        col_dst = dst_client.create_collection(name="images", metadata=collection_meta)

        total = col_src.count()
        processed = 0
        for offset in range(0, total, batch_size):
            batch = col_src.get(
                limit=batch_size,
                offset=offset,
                include=["embeddings"],
            )
            ids = batch.get("ids") or []
            embeddings = batch.get("embeddings")
            if not ids or embeddings is None:
                break

            keep_ids: list[str] = []
            keep_indices: list[int] = []
            keep_metas: list[dict] = []
            for idx, chroma_id in enumerate(ids):
                media_id, _ = parse_chroma_id(chroma_id)
                folder_id = folder_by_media.get(media_id)
                if folder_id is None:
                    dropped_orphans += 1
                    continue
                keep_ids.append(chroma_id)
                keep_indices.append(idx)
                keep_metas.append({"media_id": media_id, "folder_id": folder_id})

            if keep_ids:
                emb_array = np.asarray(embeddings, dtype=np.float32)[keep_indices]
                col_dst.add(
                    ids=keep_ids,
                    embeddings=emb_array,
                    metadatas=keep_metas,
                )
                live_records += len(keep_ids)

            processed += len(ids)
            if progress_callback:
                progress_callback(processed, total)

        dst_client.close()
        dst_client = None
        _vacuum_sqlite(os.path.join(tmp_dir, "chroma.sqlite3"))
    except Exception:
        if dst_client is not None:
            with suppress(Exception):
                dst_client.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if owns_client:
            with suppress(Exception):
                src_client.close()
        raise

    src_client.close()

    moved_old: list[str] = []
    moved_new: list[str] = []
    os.makedirs(backup_dir, exist_ok=True)
    try:
        for name in _chroma_artifacts(db_dir):
            shutil.move(os.path.join(db_dir, name), os.path.join(backup_dir, name))
            moved_old.append(name)
        for name in _chroma_artifacts(tmp_dir):
            shutil.move(os.path.join(tmp_dir, name), os.path.join(db_dir, name))
            moved_new.append(name)
    except Exception:
        for name in reversed(moved_new):
            src = os.path.join(db_dir, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(tmp_dir, name))
        for name in reversed(moved_old):
            src = os.path.join(backup_dir, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(db_dir, name))
        with suppress(OSError):
            os.rmdir(backup_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    shutil.rmtree(backup_dir, ignore_errors=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    store.vacuum()

    after_bytes = db_size_bytes(db_dir)
    result = CompactResult(
        before_bytes=before_bytes,
        after_bytes=after_bytes,
        live_records=live_records,
        dropped_orphans=dropped_orphans,
    )
    elapsed = time.perf_counter() - start_time
    orphans_note = f", dropped {dropped_orphans:,} orphans" if dropped_orphans else ""
    print(
        f"Compacted {live_records:,} records in {elapsed:.2f}s: "
        f"{format_bytes(before_bytes)} -> {format_bytes(after_bytes)} "
        f"(saved {format_bytes(result.saved_bytes)}){orphans_note}"
    )
    new_client = chromadb.PersistentClient(path=db_dir)
    return new_client, result


def canonical_path(path: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(path)))


def path_key(path: str) -> str:
    return os.path.normcase(canonical_path(path))


def stable_id(path_or_key: str) -> str:
    return hashlib.sha256(path_or_key.encode("utf-8")).hexdigest()


def folder_id_for_path(folder_path: str) -> str:
    return stable_id(path_key(folder_path))


def media_id_for_path(media_path: str) -> str:
    return stable_id(path_key(media_path))


def parse_chroma_id(chroma_id: str) -> tuple[str, int]:
    """Splits a Chroma record ID (`media_id` or `media_id:frame`) into `(media_id, frame)`."""
    media_id, sep, frame_str = chroma_id.rpartition(":")
    if sep and frame_str.isdigit():
        return media_id, int(frame_str)
    return chroma_id, 0


def is_media_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in ALL_EXTENSIONS


def media_type_for_path(path: str) -> str:
    return "video" if os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS else "image"


def is_path_under_folder(path: str, folder_path: str) -> bool:
    try:
        child_key = path_key(path)
        parent_key = path_key(folder_path)
        return os.path.commonpath([child_key, parent_key]) == parent_key
    except ValueError:
        return False


def relative_caption(path: str, folder_path: str) -> str:
    if not is_path_under_folder(path, folder_path):
        return canonical_path(path)
    folder_abs = canonical_path(folder_path)
    folder_name = os.path.basename(folder_abs.rstrip(os.sep)) or folder_abs
    try:
        child_path = os.path.relpath(canonical_path(path), folder_abs)
        return os.path.join(folder_name, child_path)
    except ValueError:
        return canonical_path(path)


def scan_media_paths(folder_path: str) -> list[str]:
    root_folder = canonical_path(folder_path)
    media_paths = []
    for root, _, files in os.walk(root_folder):
        for file_name in files:
            file_path = os.path.join(root, file_name)
            if is_media_file(file_path):
                media_paths.append(canonical_path(file_path))
    media_paths.sort(key=path_key)
    return media_paths


def build_media_record(media_path: str, folder_path: str) -> MediaRecord:
    media_abs = canonical_path(media_path)
    folder_abs = canonical_path(folder_path)
    media_key = path_key(media_abs)
    folder_key = path_key(folder_abs)
    try:
        stat_result = os.stat(media_abs)
        mtime = stat_result.st_mtime
        size = stat_result.st_size
    except OSError:
        mtime = 0.0
        size = 0
    return MediaRecord(
        media_id=stable_id(media_key),
        path=media_abs,
        path_key=media_key,
        folder_id=stable_id(folder_key),
        folder_path=folder_abs,
        folder_key=folder_key,
        relative_path=relative_caption(media_abs, folder_abs),
        media_type=media_type_for_path(media_abs),
        mtime=mtime,
        size=size,
    )


def build_media_records(folder_path: str) -> list[MediaRecord]:
    return [
        build_media_record(path, folder_path) for path in scan_media_paths(folder_path)
    ]


def distinct_frame_indices(
    embeddings: np.ndarray, threshold: float = FRAME_DISTINCT_THRESHOLD
) -> list[int]:
    """Indices of frames, in order, that differ from every earlier kept frame."""
    kept: list[int] = []
    for index, embedding in enumerate(embeddings):
        if all(float(embedding @ embeddings[k]) < threshold for k in kept):
            kept.append(index)
    return kept


def _decodes_differently(path: str) -> bool:
    """Whether EXIF orientation or multi-frame handling changes how `path` decodes.

    Reads headers only: PNG getexif() would decode the whole image to find eXIf.
    """
    if os.path.splitext(path)[1].lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        return False
    try:
        with Image.open(path) as img:
            exif = Image.Exif()
            if img.info.get("exif"):
                exif.load(img.info["exif"])
            return exif.get(ORIENTATION_TAG, 1) != 1 or getattr(
                img, "is_animated", False
            )
    except Exception:
        # Unreadable files fail at embedding instead; this must not abort the sync.
        return False


def batched(items: list, batch_size: int) -> Iterable[list]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def open_images_collection(client, max_soft_tokens: int | None = None):
    """The 'images' collection, created if missing.

    Raises ValueError if it was built at another image detail: those embeddings have the
    same size, so mixing them would fail silently.
    """
    metadata = {"hnsw:space": "cosine"}
    if max_soft_tokens:
        metadata["max_soft_tokens"] = max_soft_tokens
    # Chroma keeps an existing collection's metadata, so this records the first value.
    collection = client.get_or_create_collection(name="images", metadata=metadata)
    built_with = (collection.metadata or {}).get("max_soft_tokens")
    if built_with and built_with != max_soft_tokens:
        raise ValueError(
            f"This index was built with max_soft_tokens={built_with}, not {max_soft_tokens}."
        )
    return collection


def delete_media_embeddings(collection, media_ids: list[str]) -> None:
    """Deletes every Chroma record (all frames) belonging to the given media."""
    for batch in batched(list(media_ids), 500):
        collection.delete(where={"media_id": {"$in": batch}})


def update_media_folder_metadata(collection, records: list[MediaRecord]) -> None:
    """Updates folder_id metadata on existing Chroma records (all frames) after reassignment."""
    if not records:
        return
    records_by_id = {record.media_id: record for record in records}
    for batch in batched(list(records_by_id.keys()), 500):
        existing = collection.get(
            where={"media_id": {"$in": batch}},
            include=[],
        )
        ids = existing.get("ids") or []
        update_ids, update_metadatas = [], []
        for chroma_id in ids:
            media_id, _ = parse_chroma_id(chroma_id)
            record = records_by_id.get(media_id)
            if record is None:
                continue
            update_ids.append(chroma_id)
            update_metadatas.append(record.to_metadata())
        if update_ids:
            collection.update(ids=update_ids, metadatas=update_metadatas)


def kept_frame_rows(
    records: list[MediaRecord],
    embeddings: np.ndarray,
    frame_paths: list[str],
    frame_threshold: float = FRAME_DISTINCT_THRESHOLD,
) -> dict[str, list[int]]:
    """Embedding rows of each record's distinct frames, keyed by media_id.

    `frame_paths` names the source file of each row; records without rows are left out.
    """
    rows_by_key: dict[str, list[int]] = {}
    for row, path in enumerate(frame_paths):
        rows_by_key.setdefault(path_key(path), []).append(row)
    kept = {}
    for record in records:
        rows = rows_by_key.get(record.path_key)
        if rows:
            frame_embeddings = embeddings[rows].astype(np.float32)
            kept[record.media_id] = [
                rows[i]
                for i in distinct_frame_indices(frame_embeddings, frame_threshold)
            ]
    return kept


def write_media_embeddings(
    collection,
    records: list[MediaRecord],
    embeddings: np.ndarray,
    frame_paths: list[str],
    frame_threshold: float = FRAME_DISTINCT_THRESHOLD,
    kept_by_id: dict[str, list[int]] | None = None,
) -> list[MediaRecord]:
    """Replaces each media file's Chroma records with its distinct frames.

    `frame_paths` names the source file of each embedding row. A file with one
    kept frame is stored under its media_id; several frames get `media_id:k`.
    Returns the records that had at least one embedding.
    """
    if kept_by_id is None:
        kept_by_id = kept_frame_rows(records, embeddings, frame_paths, frame_threshold)
    written = [record for record in records if record.media_id in kept_by_id]
    if not written:
        return []

    delete_media_embeddings(collection, [record.media_id for record in written])
    ids, kept_rows, metadatas = [], [], []
    for record in written:
        kept = kept_by_id[record.media_id]
        meta = record.to_metadata()
        for frame, row in enumerate(kept):
            ids.append(
                record.media_id if len(kept) == 1 else f"{record.media_id}:{frame}"
            )
            kept_rows.append(row)
            metadatas.append(meta)
    collection.add(
        ids=ids,
        embeddings=embeddings[kept_rows],
        metadatas=metadatas,
    )
    return written


class IndexStore:
    def __init__(self, db_path: str):
        self.db_path = canonical_path(db_path)
        self.sqlite_path = os.path.join(self.db_path, INDEX_DB_FILENAME)
        if self.sqlite_path not in _INITIALIZED_INDEX_DBS or not os.path.exists(
            self.sqlite_path
        ):
            os.makedirs(self.db_path, exist_ok=True)
            self.ensure_schema()
            _INITIALIZED_INDEX_DBS.add(self.sqlite_path)

    def _open_connection(self):
        conn = sqlite3.connect(self.sqlite_path, timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def connect(self):
        conn = self._open_connection()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def ensure_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS folders (
                    folder_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    path_key TEXT NOT NULL UNIQUE,
                    added_at REAL NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS media (
                    media_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    path_key TEXT NOT NULL UNIQUE,
                    folder_id TEXT NOT NULL,
                    folder_path TEXT NOT NULL,
                    folder_key TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    size INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(folder_id) REFERENCES folders(folder_id)
                )
                """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_media_folder ON media(folder_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_media_path_key ON media(path_key)"
            )

    def schema_version(self) -> str | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            return row["value"] if row else None

    def mark_schema_current(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO schema_meta(key, value)
                VALUES ('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (INDEX_SCHEMA_VERSION,),
            )

    def upsert_folder(self, folder_path: str) -> str:
        folder_abs = canonical_path(folder_path)
        folder_key = path_key(folder_abs)
        folder_id = stable_id(folder_key)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO folders(folder_id, path, path_key, added_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(path_key) DO UPDATE SET path = excluded.path
                """,
                (folder_id, folder_abs, folder_key, time.time()),
            )
        return folder_id

    def list_folders(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT path FROM folders ORDER BY path").fetchall()
            return [row["path"] for row in rows]

    def folder_item_counts(self) -> tuple[list[tuple[str, int]], int]:
        """Returns ([(folder, items under it)], distinct items in the index)."""
        with self.connect() as conn:
            folders = conn.execute(
                "SELECT path, path_key FROM folders ORDER BY path"
            ).fetchall()
            counts = []
            for row in folders:
                # Count by path prefix so nested indexed folders include files owned by a parent.
                prefix = row["path_key"].rstrip(os.sep) + os.sep
                count = conn.execute(
                    "SELECT COUNT(*) FROM media WHERE substr(path_key, 1, ?) = ?",
                    (len(prefix), prefix),
                ).fetchone()[0]
                counts.append((row["path"], count))
            total = conn.execute("SELECT COUNT(*) FROM media").fetchone()[0]
        return counts, total

    def get_folder_id(self, folder_path: str) -> str | None:
        key = path_key(folder_path)
        with self.connect() as conn:
            row = conn.execute(
                "SELECT folder_id FROM folders WHERE path_key = ?", (key,)
            ).fetchone()
            return row["folder_id"] if row else None

    def find_folder_for_path(self, media_path: str) -> str | None:
        folders = self.list_folders()
        matching = [
            folder for folder in folders if is_path_under_folder(media_path, folder)
        ]
        if not matching:
            return None
        matching.sort(key=lambda item: len(path_key(item)), reverse=True)
        return matching[0]

    def folder_ids_under(self, folder_path: str) -> list[str]:
        """Folder IDs of every indexed folder equal to or nested under `folder_path`."""
        return [
            folder_id_for_path(folder)
            for folder in self.list_folders()
            if is_path_under_folder(folder, folder_path)
        ]

    def reassign_nested_media(self) -> list[MediaRecord]:
        """Assigns each media row to its most specific enclosing indexed folder."""
        now = time.time()
        reassigned: list[MediaRecord] = []
        with self.connect() as conn:
            folder_rows = conn.execute(
                "SELECT folder_id, path, path_key FROM folders"
            ).fetchall()
            if len(folder_rows) < 2:
                return []
            ordered = sorted(
                folder_rows, key=lambda row: len(row["path_key"]), reverse=True
            )
            folder_keys = [row["path_key"] for row in ordered]
            updates = []
            for idx, frow in enumerate(ordered):
                fkey = frow["path_key"]
                # Only nested folders (those with a shorter ancestor folder) can claim rows.
                has_ancestor = any(
                    is_path_under_folder(fkey, other)
                    for other in folder_keys[idx + 1 :]
                )
                if not has_ancestor:
                    continue
                prefix = fkey.rstrip(os.sep) + os.sep
                rows = conn.execute(
                    """
                    SELECT * FROM media
                    WHERE substr(path_key, 1, ?) = ?
                      AND length(folder_key) < ?
                    """,
                    (len(prefix), prefix, len(fkey)),
                ).fetchall()
                for row in rows:
                    updated = MediaRecord(
                        media_id=row["media_id"],
                        path=row["path"],
                        path_key=row["path_key"],
                        folder_id=frow["folder_id"],
                        folder_path=frow["path"],
                        folder_key=fkey,
                        relative_path=relative_caption(row["path"], frow["path"]),
                        media_type=row["media_type"],
                        mtime=row["mtime"],
                        size=row["size"],
                    )
                    reassigned.append(updated)
                    updates.append(
                        (
                            updated.folder_id,
                            updated.folder_path,
                            updated.folder_key,
                            updated.relative_path,
                            now,
                            updated.media_id,
                        )
                    )
            if updates:
                conn.executemany(
                    """
                    UPDATE media
                    SET folder_id = ?, folder_path = ?, folder_key = ?,
                        relative_path = ?, updated_at = ?
                    WHERE media_id = ?
                    """,
                    updates,
                )
        return reassigned

    def upsert_media_records(self, records: list[MediaRecord]) -> None:
        if not records:
            return
        now = time.time()
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO media(
                    media_id, path, path_key, folder_id, folder_path, folder_key,
                    relative_path, media_type, mtime, size, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET
                    path = excluded.path,
                    path_key = excluded.path_key,
                    folder_id = excluded.folder_id,
                    folder_path = excluded.folder_path,
                    folder_key = excluded.folder_key,
                    relative_path = excluded.relative_path,
                    media_type = excluded.media_type,
                    mtime = excluded.mtime,
                    size = excluded.size,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        record.media_id,
                        record.path,
                        record.path_key,
                        record.folder_id,
                        record.folder_path,
                        record.folder_key,
                        record.relative_path,
                        record.media_type,
                        record.mtime,
                        record.size,
                        now,
                    )
                    for record in records
                ],
            )

    def get_media_by_folder(self, folder_path: str) -> list[MediaRecord]:
        folder_id = folder_id_for_path(folder_path)
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media WHERE folder_id = ? ORDER BY path", (folder_id,)
            ).fetchall()
            return [record_from_row(row) for row in rows]

    def get_media_by_ids(self, media_ids: list[str]) -> dict[str, MediaRecord]:
        if not media_ids:
            return {}
        result = {}
        with self.connect() as conn:
            for batch in batched(media_ids, 500):
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT * FROM media WHERE media_id IN ({placeholders})", batch
                ).fetchall()
                result.update({row["media_id"]: record_from_row(row) for row in rows})
        return result

    def get_media_by_paths(self, paths: list[str]) -> dict[str, MediaRecord]:
        if not paths:
            return {}
        keys = [path_key(path) for path in paths]
        result = {}
        with self.connect() as conn:
            for batch in batched(keys, 500):
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT * FROM media WHERE path_key IN ({placeholders})", batch
                ).fetchall()
                result.update({row["path_key"]: record_from_row(row) for row in rows})
        return result

    def records_needing_embedding(
        self, records: list[MediaRecord]
    ) -> list[MediaRecord]:
        existing = self.get_media_by_ids([record.media_id for record in records])
        needing = []
        for record in records:
            old = existing.get(record.media_id)
            if old is None or old.mtime != record.mtime or old.size != record.size:
                needing.append(record)
        return needing

    def _invalidate_once(self, key: str, is_stale) -> int:
        """Marks media whose path satisfies is_stale for re-embedding, once per index.

        Returns how many media were marked; 0 once `key` has run for this index.
        """
        with self.connect() as conn:
            done = conn.execute(
                "SELECT 1 FROM schema_meta WHERE key = ?", (key,)
            ).fetchone()
            if done:
                return 0
            rows = conn.execute("SELECT media_id, path FROM media").fetchall()
            stale = [(row["media_id"],) for row in rows if is_stale(row["path"])]
            # records_needing_embedding re-embeds any record whose mtime differs.
            conn.executemany("UPDATE media SET mtime = -1 WHERE media_id = ?", stale)
            conn.execute("INSERT INTO schema_meta(key, value) VALUES (?, '1')", (key,))
        return len(stale)

    def invalidate_animated_media(self) -> int:
        """Videos/GIFs/WebPs that 1.6 embedded from their first frame only."""
        animated = set(VIDEO_EXTENSIONS) | {".gif", ".webp"}
        return self._invalidate_once(
            FRAME_SAMPLING_KEY,
            lambda path: os.path.splitext(path)[1].lower() in animated,
        )

    def invalidate_redecoded_stills(self) -> int:
        """Images whose decoding changed since 1.6: EXIF-rotated, MPO and APNG files."""
        return self._invalidate_once(STILL_DECODING_KEY, _decodes_differently)

    def delete_media_ids(self, media_ids: list[str]) -> None:
        if not media_ids:
            return
        with self.connect() as conn:
            for batch in batched(media_ids, 500):
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"DELETE FROM media WHERE media_id IN ({placeholders})", batch
                )

    def delete_folder(
        self, folder_path: str
    ) -> tuple[bool, list[str], list[MediaRecord]]:
        folder_id = folder_id_for_path(folder_path)
        now = time.time()
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media WHERE folder_id = ?", (folder_id,)
            ).fetchall()
            folder_row = conn.execute(
                "SELECT folder_id FROM folders WHERE folder_id = ?", (folder_id,)
            ).fetchone()
            conn.execute("DELETE FROM folders WHERE folder_id = ?", (folder_id,))

            remaining_folders = [
                row["path"]
                for row in conn.execute("SELECT path FROM folders").fetchall()
            ]
            remaining_folders.sort(key=lambda item: len(path_key(item)), reverse=True)

            deleted_ids: list[str] = []
            reassigned: list[MediaRecord] = []
            for row in rows:
                new_folder = next(
                    (
                        folder
                        for folder in remaining_folders
                        if is_path_under_folder(row["path"], folder)
                    ),
                    None,
                )
                if new_folder is not None:
                    new_folder_abs = canonical_path(new_folder)
                    new_folder_key = path_key(new_folder_abs)
                    new_folder_id = stable_id(new_folder_key)
                    updated = MediaRecord(
                        media_id=row["media_id"],
                        path=row["path"],
                        path_key=row["path_key"],
                        folder_id=new_folder_id,
                        folder_path=new_folder_abs,
                        folder_key=new_folder_key,
                        relative_path=relative_caption(row["path"], new_folder_abs),
                        media_type=row["media_type"],
                        mtime=row["mtime"],
                        size=row["size"],
                    )
                    reassigned.append(updated)
                else:
                    deleted_ids.append(row["media_id"])

            if reassigned:
                conn.executemany(
                    """
                    UPDATE media
                    SET folder_id = ?, folder_path = ?, folder_key = ?,
                        relative_path = ?, updated_at = ?
                    WHERE media_id = ?
                    """,
                    [
                        (
                            rec.folder_id,
                            rec.folder_path,
                            rec.folder_key,
                            rec.relative_path,
                            now,
                            rec.media_id,
                        )
                        for rec in reassigned
                    ],
                )
            for batch in batched(deleted_ids, 500):
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"DELETE FROM media WHERE media_id IN ({placeholders})", batch
                )
        return bool(folder_row or rows), deleted_ids, reassigned

    def folder_id_map(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT media_id, folder_id FROM media").fetchall()
            return {row["media_id"]: row["folder_id"] for row in rows}

    def vacuum(self) -> None:
        _vacuum_sqlite(self.sqlite_path)

    def sample_media(
        self, limit: int, folder_path: str | None = None
    ) -> list[MediaRecord]:
        if limit <= 0:
            return []
        params: list = []
        where_clause = ""
        if folder_path and folder_path != "All":
            # By path, so files owned by an enclosing indexed folder are included.
            prefix = path_key(folder_path).rstrip(os.sep) + os.sep
            where_clause = "WHERE substr(path_key, 1, ?) = ?"
            params += [len(prefix), prefix]
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM media {where_clause} ORDER BY RANDOM() LIMIT ?",
                params + [limit],
            ).fetchall()
            return [record_from_row(row) for row in rows]


def _file_stamp(path: str) -> str:
    """Size and mtime, so a dismissal lapses once either file changes."""
    try:
        stat_result = os.stat(path)
    except OSError:
        return ""
    return f"{stat_result.st_size}:{stat_result.st_mtime_ns}"


class DismissedPairs:
    """Pairs marked as not duplicates, shared by the indexes of every model."""

    def __init__(self, db_root: str):
        self.sqlite_path = os.path.join(
            canonical_path(db_root), DISMISSED_PAIRS_FILENAME
        )
        if self.sqlite_path not in _INITIALIZED_DISMISSED_DBS or not os.path.exists(
            self.sqlite_path
        ):
            os.makedirs(db_root, exist_ok=True)
            with self.connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dismissed_pairs (
                        key_a TEXT NOT NULL,
                        key_b TEXT NOT NULL,
                        stamp_a TEXT NOT NULL,
                        stamp_b TEXT NOT NULL,
                        dismissed_at REAL NOT NULL,
                        PRIMARY KEY (key_a, key_b)
                    )
                    """)
            _INITIALIZED_DISMISSED_DBS.add(self.sqlite_path)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.sqlite_path, timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _ordered(path_a: str, path_b: str) -> tuple[str, str]:
        return (
            (path_a, path_b)
            if path_key(path_a) <= path_key(path_b)
            else (path_b, path_a)
        )

    def dismiss(self, path_a: str, path_b: str) -> None:
        first, second = self._ordered(path_a, path_b)
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO dismissed_pairs VALUES (?, ?, ?, ?, ?)",
                (
                    path_key(first),
                    path_key(second),
                    _file_stamp(first),
                    _file_stamp(second),
                    time.time(),
                ),
            )

    def restore(self, path_a: str, path_b: str) -> None:
        first, second = self._ordered(path_a, path_b)
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM dismissed_pairs WHERE key_a = ? AND key_b = ?",
                (path_key(first), path_key(second)),
            )

    def is_dismissed(self, path_a: str, path_b: str) -> bool:
        first, second = self._ordered(path_a, path_b)
        with self.connect() as conn:
            row = conn.execute(
                "SELECT stamp_a, stamp_b FROM dismissed_pairs WHERE key_a = ? AND key_b = ?",
                (path_key(first), path_key(second)),
            ).fetchone()
        if row is None:
            return False
        return (row[0], row[1]) == (_file_stamp(first), _file_stamp(second))

    def undismissed(self, pairs: list) -> list:
        """The (score, path_a, path_b) pairs that are not currently dismissed."""
        with self.connect() as conn:
            stamps = {
                (key_a, key_b): (stamp_a, stamp_b)
                for key_a, key_b, stamp_a, stamp_b in conn.execute(
                    "SELECT key_a, key_b, stamp_a, stamp_b FROM dismissed_pairs"
                )
            }
        kept = []
        for pair in pairs:
            first, second = self._ordered(pair[1], pair[2])
            stored = stamps.get((path_key(first), path_key(second)))
            if stored is None or stored != (_file_stamp(first), _file_stamp(second)):
                kept.append(pair)
        return kept


def record_from_row(row: sqlite3.Row) -> MediaRecord:
    path = row["path"]
    folder_path = row["folder_path"]
    return MediaRecord(
        media_id=row["media_id"],
        path=path,
        path_key=row["path_key"],
        folder_id=row["folder_id"],
        folder_path=folder_path,
        folder_key=row["folder_key"],
        relative_path=relative_caption(path, folder_path),
        media_type=row["media_type"],
        mtime=row["mtime"],
        size=row["size"],
    )


def read_legacy_indexed_folders(db_path: str) -> list[str]:
    indexed_folders_file = os.path.join(db_path, "indexed_folders.txt")
    if not os.path.exists(indexed_folders_file):
        return []
    with open(indexed_folders_file, "r") as handle:
        return [line.strip() for line in handle if line.strip()]


def write_indexed_folders_mirror(db_path: str, folders: list[str]) -> None:
    os.makedirs(db_path, exist_ok=True)
    indexed_folders_file = os.path.join(db_path, "indexed_folders.txt")
    with open(indexed_folders_file, "w") as handle:
        handle.write("\n".join(folders))


def query_filter_for_folder(
    folder_path: str | None, store: IndexStore | None = None
) -> dict:
    """Chroma query kwargs limiting results to media under `folder_path`."""
    if not folder_path or folder_path == "All":
        return {}
    folder_ids = store.folder_ids_under(folder_path) if store is not None else []
    if not folder_ids:
        folder_ids = [folder_id_for_path(folder_path)]
    if len(folder_ids) == 1:
        return {"where": {"folder_id": folder_ids[0]}}
    return {"where": {"folder_id": {"$in": folder_ids}}}


def migrate_legacy_db(db_path: str, collection, batch_size: int = 500) -> int:
    store = IndexStore(db_path)
    if store.schema_version() == INDEX_SCHEMA_VERSION:
        return 0

    legacy_folders = [
        canonical_path(folder) for folder in read_legacy_indexed_folders(db_path)
    ]
    for folder in legacy_folders:
        store.upsert_folder(folder)

    migrated = 0
    ids_to_delete = []
    total = 0
    try:
        total = collection.count()
    except Exception as e:
        print(f"Warning: could not count Chroma records during migration: {e}")

    offset = 0
    while offset < total:
        try:
            result = collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "embeddings", "metadatas"],
            )
        except Exception as e:
            print(f"Warning: could not fetch legacy Chroma batch at {offset}: {e}")
            break

        ids = result.get("ids") or []
        documents = result.get("documents") or []
        embeddings = result.get("embeddings")
        if embeddings is None:
            embeddings = []
        metadatas = result.get("metadatas") or []
        records = []
        new_ids = []
        new_embeddings = []
        new_metadatas = []
        legacy_ids = []

        for index, chroma_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else None
            document = documents[index] if index < len(documents) else None
            current_path = (metadata or {}).get("path") or document or chroma_id
            folder = store.find_folder_for_path(current_path)
            if not folder:
                continue
            record = build_media_record(current_path, folder)
            records.append(record)
            if chroma_id == record.media_id:
                continue
            embedding = embeddings[index] if index < len(embeddings) else None
            if embedding is None:
                continue
            new_ids.append(record.media_id)
            new_embeddings.append(embedding)
            new_metadatas.append(record.to_metadata())
            legacy_ids.append(chroma_id)

        if records:
            store.upsert_media_records(records)
        if new_ids:
            collection.upsert(
                ids=new_ids,
                embeddings=new_embeddings,
                metadatas=new_metadatas,
            )
            ids_to_delete.extend(legacy_ids)
            migrated += len(new_ids)
        offset += batch_size

    for batch in batched(ids_to_delete, batch_size):
        try:
            collection.delete(ids=batch)
        except Exception as e:
            print(f"Warning: could not delete legacy Chroma IDs: {e}")

    folders = store.list_folders()
    write_indexed_folders_mirror(db_path, folders)
    store.mark_schema_current()
    if migrated:
        print(f"Migrated {migrated} Chroma records to stable media IDs.")
    return migrated


def get_media_file_info(
    file_path: str,
    base_folders: list[str] | str | None = None,
) -> dict:
    """Retrieve metadata for a media file including dimensions and formatted size."""
    canonical = canonical_path(file_path)

    caption = canonical
    if base_folders:
        folder_list = (
            [base_folders] if isinstance(base_folders, str) else list(base_folders)
        )
        folder_list.sort(key=len, reverse=True)
        for folder in folder_list:
            if is_path_under_folder(canonical, folder):
                caption = relative_caption(canonical, folder)
                break
    else:
        caption = os.path.basename(canonical)

    if not os.path.exists(canonical):
        return {
            "path": canonical,
            "exists": False,
            "caption": caption,
            "size": 0,
            "size_str": "0 B",
            "dimensions": None,
            "dim_str": "Unknown",
            "mtime": 0,
            "mtime_str": "Unknown",
        }

    try:
        stat = os.stat(canonical)
        size = stat.st_size
        mtime = stat.st_mtime
    except OSError:
        size = 0
        mtime = 0

    size_str = format_bytes(size)

    try:
        mtime_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))
    except (OSError, OverflowError, ValueError):
        mtime_str = "Unknown"

    dimensions = None
    dim_str = "Unknown"
    with suppress(Exception):
        if media_type_for_path(canonical) == "video":
            cap = cv2.VideoCapture(canonical)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        else:
            with Image.open(canonical) as img:
                w, h = img.size
                if img.format == "TIFF":
                    orientation = img.getexif().get(ORIENTATION_TAG, 1)
                elif img.info.get("exif"):
                    exif = Image.Exif()
                    exif.load(img.info["exif"])
                    orientation = exif.get(ORIENTATION_TAG, 1)
                else:
                    orientation = 1
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
        if w and h:
            dimensions = (w, h)
            dim_str = f"{w} × {h}"

    return {
        "path": canonical,
        "exists": True,
        "caption": caption,
        "size": size,
        "size_str": size_str,
        "dimensions": dimensions,
        "dim_str": dim_str,
        "mtime": mtime,
        "mtime_str": mtime_str,
    }


def _reveal_windows(path: str) -> bool:
    # The shell API behind `explorer /select`: unlike that command (which ignored the
    # selection when launched from here), it selects reliably and reuses an open window.
    ole32, shell32 = ctypes.windll.ole32, ctypes.windll.shell32
    shell32.ILCreateFromPathW.restype = ctypes.c_void_p
    shell32.ILCreateFromPathW.argtypes = [ctypes.c_wchar_p]
    shell32.SHOpenFolderAndSelectItems.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    shell32.ILFree.argtypes = [ctypes.c_void_p]
    # Gradio runs handlers on worker threads, which need their own COM init.
    com_initialized = ole32.CoInitializeEx(None, 2) >= 0  # COINIT_APARTMENTTHREADED
    try:
        pidl = shell32.ILCreateFromPathW(path)
        if not pidl:
            return False
        try:
            return shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0) == 0
        finally:
            shell32.ILFree(pidl)
    finally:
        if com_initialized:
            ole32.CoUninitialize()


def reveal_command(path: str, platform: str = sys.platform) -> list[str]:
    """Command that opens the macOS/Linux file manager with `path` selected."""
    if platform == "darwin":
        return ["open", "-R", path]
    # freedesktop FileManager1 (Nautilus, Dolphin, Nemo, Caja, ...).
    return [
        "dbus-send",
        "--session",
        "--print-reply",
        "--reply-timeout=10000",
        "--dest=org.freedesktop.FileManager1",
        "--type=method_call",
        "/org/freedesktop/FileManager1",
        "org.freedesktop.FileManager1.ShowItems",
        f"array:string:{PurePosixPath(path).as_uri()}",
        "string:",
    ]


def reveal_in_file_manager(path: str) -> bool:
    """Opens the OS file manager with `path` selected; returns False if it could not."""
    target = canonical_path(path)
    if not os.path.isfile(target):
        return False
    # Via a local so type checkers analyse every platform's branch, not just the host's.
    platform = sys.platform
    if platform == "win32":
        return _reveal_windows(target)
    command = reveal_command(target)
    if platform == "darwin":
        try:
            subprocess.Popen(command)
            return True
        except OSError:
            return False
    try:
        result = subprocess.run(command, capture_output=True, timeout=15, check=False)
        # NoReply: a cold-started file manager missed the reply timeout but still
        # handles the call, so opening the folder too would show two windows.
        if result.returncode == 0 or b"NoReply" in result.stderr:
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    # No FileManager1 service: open the containing folder without selecting the file.
    try:
        opener = subprocess.Popen(["xdg-open", os.path.dirname(target)])
        return opener.wait(timeout=5) == 0
    except subprocess.TimeoutExpired:
        # Some openers stay in the foreground while the file manager runs.
        return True
    except OSError:
        return False


def trash_and_delete_indexed_media(
    file_path: str,
    db_path: str | None = None,
    collection=None,
) -> bool:
    """Move a media file to the OS Recycle Bin / Trash and remove its record from SQLite and ChromaDB."""
    target_path = canonical_path(file_path)
    file_existed = os.path.exists(target_path)

    if file_existed:
        try:
            send2trash.send2trash(target_path)
        except Exception as e:
            print(f"Error moving '{target_path}' to Recycle Bin: {e}")
            return False

    mid = media_id_for_path(target_path)
    if db_path:
        try:
            store = IndexStore(db_path)
            store.delete_media_ids([mid])
        except Exception as e:
            print(f"Error removing media {mid} from IndexStore: {e}")

    if collection is not None:
        try:
            delete_media_embeddings(collection, [mid])
        except Exception as e:
            print(f"Error removing media {mid} from ChromaDB: {e}")

    return True
