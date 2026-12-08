import os
import sqlite3
import uuid

import chromadb
import numpy as np

from build_db import db_delete_folder
from index_store import (
    IndexStore,
    build_media_record,
    folder_id_for_path,
    is_media_file,
    write_media_embeddings,
)


def test_folder_item_counts_include_nested_files_once_in_total(tmp_path):
    store = IndexStore(str(tmp_path / "db"))
    a, ab, c = (os.path.join(str(tmp_path), *p) for p in (["a"], ["a", "b"], ["c"]))
    for folder in (a, ab, c):
        store.upsert_folder(folder)
    store.upsert_media_records(
        [
            build_media_record(os.path.join(a, "x.jpg"), a),
            build_media_record(os.path.join(ab, "y.jpg"), a),  # owned by outer folder
            build_media_record(os.path.join(c, "z.jpg"), c),
            build_media_record(os.path.join(str(tmp_path), "ab.jpg"), a),  # prefix trap
        ]
    )

    counts, total = store.folder_item_counts()

    assert dict(counts) == {a: 2, ab: 1, c: 1}
    assert total == 4


def test_delete_parent_folder_reassigns_nested_folder_media(tmp_path):
    db_path = str(tmp_path / "db")
    store = IndexStore(db_path)
    store.mark_schema_current()
    parent = os.path.join(str(tmp_path), "photos")
    child = os.path.join(parent, "vacation")
    os.makedirs(child)
    outer_img = os.path.join(parent, "outer.jpg")
    inner_img = os.path.join(child, "inner.jpg")
    for p in (outer_img, inner_img):
        open(p, "wb").close()

    store.upsert_folder(parent)
    store.upsert_folder(child)
    records = [
        build_media_record(outer_img, parent),
        build_media_record(inner_img, parent),
    ]
    store.upsert_media_records(records)

    collection = chromadb.EphemeralClient().create_collection(
        f"t-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )
    write_media_embeddings(
        collection,
        records,
        np.eye(2, 4, dtype=np.float32),
        [outer_img, inner_img],
    )

    assert db_delete_folder(parent, db_path, collection) is True
    assert store.list_folders() == [child]
    remaining = store.get_media_by_folder(child)
    assert [r.path for r in remaining] == [inner_img]
    assert remaining[0].folder_path == child

    chroma_rows = collection.get(include=["metadatas"])
    assert len(chroma_rows["ids"]) == 1
    assert chroma_rows["metadatas"][0] == {
        "media_id": records[1].media_id,
        "folder_id": folder_id_for_path(child),
    }


def test_delete_child_folder_reassigns_media_to_parent(tmp_path):
    db_path = str(tmp_path / "db")
    store = IndexStore(db_path)
    store.mark_schema_current()
    parent = os.path.join(str(tmp_path), "photos")
    child = os.path.join(parent, "vacation")
    os.makedirs(child)
    inner_img = os.path.join(child, "inner.jpg")
    open(inner_img, "wb").close()

    store.upsert_folder(child)
    store.upsert_folder(parent)
    record = build_media_record(inner_img, child)
    store.upsert_media_records([record])

    collection = chromadb.EphemeralClient().create_collection(
        f"t-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )
    write_media_embeddings(
        collection, [record], np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), [inner_img]
    )

    assert db_delete_folder(child, db_path, collection) is True
    assert store.list_folders() == [parent]
    remaining = store.get_media_by_folder(parent)
    assert [r.path for r in remaining] == [inner_img]
    assert collection.count() == 1
    assert collection.get(include=["metadatas"])["metadatas"][0] == {
        "media_id": record.media_id,
        "folder_id": folder_id_for_path(parent),
    }


def test_sqlite_uses_wal_and_supports_jfif_tiff(tmp_path):
    store = IndexStore(str(tmp_path / "db"))
    with sqlite3.connect(store.sqlite_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    for ext in (".jfif", ".tif", ".tiff"):
        assert is_media_file(f"photo{ext}")
