import threading
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

import build_db
from index_store import IndexStore, build_media_record, media_id_for_path


def test_update_reports_progress_and_counts(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    (lib / "sub").mkdir(parents=True)
    kept, new = str(lib / "kept.jpg"), str(lib / "sub" / "new.jpg")
    for path in (kept, new):
        Image.new("RGB", (8, 8)).save(path)

    db = str(tmp_path / "db")
    store = IndexStore(db)
    store.mark_schema_current()
    store.upsert_folder(str(lib))
    store.upsert_folder(str(lib / "sub"))  # nested: new.jpg is in both folders
    store.upsert_media_records(
        [
            build_media_record(kept, str(lib)),
            build_media_record(str(lib / "gone.jpg"), str(lib)),
        ]
    )

    monkeypatch.setattr(
        build_db, "prepare_image_batch", lambda paths, _: (paths, paths)
    )
    monkeypatch.setattr(
        build_db, "embed_prepared_batch", lambda paths, *_, **__: np.eye(len(paths), 4)
    )
    collection = MagicMock()
    events = []

    added, removed, skipped, cancelled = build_db.db_update_indexed_folders(
        db,
        collection,
        MagicMock(),
        None,
        "cpu",
        8,
        progress_callback=lambda status, **kw: events.append((status, kw)),
    )

    assert (added, removed, skipped, cancelled) == (1, 1, 0, False)
    collection.add.assert_called_once()
    assert collection.add.call_args.kwargs["ids"] == [media_id_for_path(new)]
    assert (
        "start_processing",
        {
            "folders_being_processed": [str(lib), str(lib / "sub")],
            "total_images_to_process": 1,
        },
    ) in events
    assert "batch_processed" in [status for status, _ in events]


def test_add_deduplicates_overlapping_folders_and_tracks_skipped(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    (lib / "sub").mkdir(parents=True)
    good = str(lib / "sub" / "good.jpg")
    bad = str(lib / "bad.jpg")
    Image.new("RGB", (8, 8)).save(good)
    Image.new("RGB", (8, 8)).save(bad)

    db = str(tmp_path / "db")
    IndexStore(db).mark_schema_current()

    monkeypatch.setattr(
        build_db,
        "prepare_image_batch",
        lambda paths, _: (
            [p for p in paths if p == good],
            [p for p in paths if p == good],
        ),
    )
    monkeypatch.setattr(
        build_db, "embed_prepared_batch", lambda paths, *_, **__: np.eye(len(paths), 4)
    )
    collection = MagicMock()

    added, skipped, cancelled = build_db.db_add_folders(
        [str(lib), str(lib / "sub")],
        db,
        collection,
        MagicMock(),
        None,
        "cpu",
        8,
    )

    assert (added, skipped, cancelled) == (1, 1, False)
    collection.add.assert_called_once()


def test_add_stops_between_batches_when_cancelled(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    lib.mkdir()
    for i in range(4):
        Image.new("RGB", (8, 8)).save(lib / f"img_{i}.jpg")

    db = str(tmp_path / "db")
    IndexStore(db).mark_schema_current()
    cancel_event = threading.Event()
    batches_embedded = 0

    monkeypatch.setattr(
        build_db, "prepare_image_batch", lambda paths, _: (paths, paths)
    )

    def fake_embed(paths, *_, **__):
        nonlocal batches_embedded
        batches_embedded += 1
        cancel_event.set()
        return np.eye(len(paths), 4)

    monkeypatch.setattr(build_db, "embed_prepared_batch", fake_embed)
    collection = MagicMock()

    added, skipped, cancelled = build_db.db_add_folders(
        [str(lib)],
        db,
        collection,
        MagicMock(),
        None,
        "cpu",
        2,
        cancel_event=cancel_event,
    )

    assert (added, skipped, cancelled) == (2, 0, True)
    assert batches_embedded == 1


def test_add_nested_subfolder_reassigns_folder_id_in_store_and_chroma(
    tmp_path, monkeypatch
):
    import uuid

    import chromadb

    from index_store import folder_id_for_path

    parent = tmp_path / "photos"
    child = parent / "trips"
    child.mkdir(parents=True)
    outer = str(parent / "a.jpg")
    inner = str(child / "b.jpg")
    for p in (outer, inner):
        Image.new("RGB", (8, 8)).save(p)

    db = str(tmp_path / "db")
    store = IndexStore(db)
    store.mark_schema_current()

    monkeypatch.setattr(
        build_db, "prepare_image_batch", lambda paths, _: (paths, paths)
    )
    monkeypatch.setattr(
        build_db, "embed_prepared_batch", lambda paths, *_, **__: np.eye(len(paths), 4)
    )
    collection = chromadb.EphemeralClient().create_collection(
        f"t-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )

    build_db.db_add_folders([str(parent)], db, collection, MagicMock(), None, "cpu", 8)
    # Adding the nested child should not re-embed b.jpg, but should reassign its folder_id.
    added, _, _ = build_db.db_add_folders(
        [str(child)], db, collection, MagicMock(), None, "cpu", 8
    )
    assert added == 0
    assert [r.path for r in store.get_media_by_folder(str(child))] == [inner]
    assert [r.path for r in store.get_media_by_folder(str(parent))] == [outer]
    got = collection.get(ids=[media_id_for_path(inner)], include=["metadatas"])
    assert got["metadatas"][0]["folder_id"] == folder_id_for_path(str(child))


def test_cli_compact_runs_without_model_path(tmp_path, monkeypatch):
    import chromadb

    from index_store import open_images_collection

    db = str(tmp_path / "db")
    IndexStore(db).mark_schema_current()
    client = chromadb.PersistentClient(path=db)
    open_images_collection(client)
    client.close()

    load_called = False

    def fail_load(*_a, **_kw):
        nonlocal load_called
        load_called = True
        raise AssertionError("model should not be loaded for --compact")

    monkeypatch.setattr(build_db, "load_model_and_processor", fail_load)

    build_db.main(["--db_path", db, "--compact"])
    assert load_called is False
