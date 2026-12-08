import os

import chromadb
import numpy as np
import pytest

import index_store
from index_store import (
    CompactResult,
    IndexStore,
    build_media_record,
    compact_db,
    db_size_bytes,
    delete_media_embeddings,
    folder_id_for_path,
    open_images_collection,
    query_filter_for_folder,
    write_media_embeddings,
)


def _touch_records(folder, count, prefix="img"):
    records = []
    for i in range(count):
        p = str(folder / f"{prefix}_{i:04d}.jpg")
        open(p, "wb").close()
        records.append(build_media_record(p, str(folder)))
    return records


def test_compact_reclaims_tombstones_strips_legacy_fields_and_preserves_metadata(
    tmp_path,
):
    folder = tmp_path / "photos"
    sub = folder / "trips"
    sub.mkdir(parents=True)
    db_path = str(tmp_path / "db")

    store = IndexStore(db_path)
    store.mark_schema_current()
    store.upsert_folder(str(folder))
    store.upsert_folder(str(sub))

    # Create 250 files (large enough to make HNSW data_level0.bin noticeably shrink)
    # plus 2 kept files (one in parent, one in nested child initially owned by parent).
    rng = np.random.default_rng(42)
    bulk = _touch_records(folder, 250, "bulk")
    kept_parent = build_media_record(str(folder / "keep.jpg"), str(folder))
    open(kept_parent.path, "wb").close()
    kept_child = build_media_record(str(sub / "trip.jpg"), str(folder))
    open(kept_child.path, "wb").close()

    all_records = [*bulk, kept_parent, kept_child]
    store.upsert_media_records(all_records)

    dim = 128
    embs = rng.normal(size=(len(all_records), dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    client = chromadb.PersistentClient(path=db_path)
    col = open_images_collection(client, max_soft_tokens=140)
    # Write using legacy-style bloated metadata + documents to verify compaction strips them.
    col.add(
        ids=[r.media_id for r in all_records],
        embeddings=embs,
        documents=[r.path for r in all_records],
        metadatas=[
            {
                "media_id": r.media_id,
                "folder_id": r.folder_id,
                "path": r.path,
                "folder_path": r.folder_path,
                "relative_path": r.relative_path,
                "schema_version": "1",
                "frame": 0,
            }
            for r in all_records
        ],
    )
    # Add an orphan record in Chroma that doesn't exist in index.sqlite.
    col.add(
        ids=["orphan_id"],
        embeddings=[embs[0]],
        documents=["/gone/orphan.jpg"],
        metadatas=[{"media_id": "orphan_id", "folder_id": "dead"}],
    )

    # Delete the 250 bulk records to create HNSW tombstones and SQLite slack.
    delete_media_embeddings(col, [r.media_id for r in bulk])
    store.delete_media_ids([r.media_id for r in bulk])

    # Keep a non-Chroma file in db_path to verify compaction leaves it untouched.
    thumb_dir = tmp_path / "db" / "thumbnails"
    thumb_dir.mkdir()
    thumb = thumb_dir / "keep.jpg"
    thumb.write_bytes(b"thumb")

    progress_events = []
    new_client, result = compact_db(
        db_path,
        client=client,
        progress_callback=lambda done, total: progress_events.append((done, total)),
        batch_size=1,
    )
    try:
        assert isinstance(result, CompactResult)
        assert result.live_records == 2
        assert result.dropped_orphans == 1
        assert result.after_bytes < result.before_bytes
        assert result.saved_bytes == result.before_bytes - result.after_bytes
        assert progress_events[-1] == (3, 3)

        # Thumbnail untouched, no leftover staging/backup dirs.
        assert thumb.read_bytes() == b"thumb"
        assert not os.path.exists(os.path.join(db_path, ".compact_tmp"))
        assert not os.path.exists(os.path.join(db_path, ".compact_backup"))

        # Collection metadata preserved, documents stripped, folder_id normalized.
        new_col = open_images_collection(new_client, max_soft_tokens=140)
        assert new_col.count() == 2
        got = new_col.get(include=["documents", "metadatas", "embeddings"])
        assert all(doc is None for doc in got["documents"])
        meta_by_id = dict(zip(got["ids"], got["metadatas"]))
        assert meta_by_id[kept_parent.media_id] == {
            "media_id": kept_parent.media_id,
            "folder_id": folder_id_for_path(str(folder)),
        }
        assert meta_by_id[kept_child.media_id] == {
            "media_id": kept_child.media_id,
            "folder_id": folder_id_for_path(str(sub)),
        }

        # Folder filtering and vector search both work on compacted DB.
        q_sub = new_col.query(
            query_embeddings=[embs[-1]],
            n_results=5,
            **query_filter_for_folder(str(sub), store),
        )
        assert q_sub["ids"][0] == [kept_child.media_id]
        q_all = new_col.query(
            query_embeddings=[embs[-2]],
            n_results=1,
            **query_filter_for_folder(str(folder), store),
        )
        assert q_all["ids"][0] == [kept_parent.media_id]
    finally:
        new_client.close()


def test_compact_handles_empty_collection(tmp_path):
    db_path = str(tmp_path / "db")
    IndexStore(db_path).mark_schema_current()
    client = chromadb.PersistentClient(path=db_path)
    open_images_collection(client, max_soft_tokens=70)

    new_client, result = compact_db(db_path, client=client)
    try:
        assert result.live_records == 0
        assert result.dropped_orphans == 0
        col = open_images_collection(new_client, max_soft_tokens=70)
        assert col.count() == 0
        assert db_size_bytes(db_path) == result.after_bytes
    finally:
        new_client.close()


def test_compact_rolls_back_on_swap_failure(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    db_path = str(tmp_path / "db")
    store = IndexStore(db_path)
    store.mark_schema_current()
    store.upsert_folder(str(folder))
    rec = build_media_record(str(folder / "a.jpg"), str(folder))
    open(rec.path, "wb").close()
    store.upsert_media_records([rec])

    client = chromadb.PersistentClient(path=db_path)
    col = open_images_collection(client)
    write_media_embeddings(
        col, [rec], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), [rec.path]
    )

    real_move = index_store.shutil.move
    move_calls = 0

    def fail_on_restore_into_db(src, dst):
        nonlocal move_calls
        move_calls += 1
        # Fail while moving staged files into db_path (after backup moves completed).
        if ".compact_tmp" in str(src):
            raise OSError("simulated swap failure")
        return real_move(src, dst)

    monkeypatch.setattr(index_store.shutil, "move", fail_on_restore_into_db)

    with pytest.raises(OSError, match="simulated swap failure"):
        compact_db(db_path, client=client)

    # Original DB must still be intact and readable.
    monkeypatch.undo()
    reopened = chromadb.PersistentClient(path=db_path)
    try:
        assert reopened.get_collection("images").count() == 1
        assert not os.path.exists(os.path.join(db_path, ".compact_backup"))
    finally:
        reopened.close()
