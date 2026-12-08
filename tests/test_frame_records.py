import os
import uuid

import chromadb
import numpy as np
import pytest
from PIL import Image

from index_store import (
    IndexStore,
    build_media_record,
    open_images_collection,
    parse_chroma_id,
    trash_and_delete_indexed_media,
    write_media_embeddings,
)


@pytest.fixture
def collection():
    # Ephemeral clients share state in-process, so give each test its own collection.
    return chromadb.EphemeralClient().create_collection(
        f"t-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )


def touch(path):
    open(path, "wb").close()
    return path


def basis(*axes, dim=4):
    return np.eye(dim, dtype=np.float32)[list(axes)]


def stored(collection, record):
    got = collection.get(
        where={"media_id": record.media_id}, include=["metadatas", "documents"]
    )
    assert all(doc is None for doc in got["documents"])
    assert all(
        meta == {"media_id": record.media_id, "folder_id": record.folder_id}
        for meta in got["metadatas"]
    )
    return sorted((cid, parse_chroma_id(cid)[1]) for cid in got["ids"])


def test_video_frames_become_separate_records(tmp_path, collection):
    video = touch(str(tmp_path / "v.mp4"))
    record = build_media_record(video, str(tmp_path))
    # Frames 0 and 1 are near-identical, so only 3 distinct frames are kept.
    emb = basis(0, 0, 1, 2)
    write_media_embeddings(collection, [record], emb, [video] * 4)
    mid = record.media_id
    assert stored(collection, record) == [
        (f"{mid}:0", 0),
        (f"{mid}:1", 1),
        (f"{mid}:2", 2),
    ]


def test_frame_threshold_sets_which_frames_count_as_one_scene(tmp_path, collection):
    video = touch(str(tmp_path / "v.mp4"))
    record = build_media_record(video, str(tmp_path))
    # Cosine 0.94: distinct at the default threshold, the same scene at 0.935.
    emb = np.array([[1.0, 0.0, 0.0, 0.0], [0.94, (1 - 0.94**2) ** 0.5, 0.0, 0.0]])
    write_media_embeddings(collection, [record], emb, [video] * 2)
    assert len(stored(collection, record)) == 2
    write_media_embeddings(
        collection, [record], emb, [video] * 2, frame_threshold=0.935
    )
    assert stored(collection, record) == [(record.media_id, 0)]


def test_rewrite_with_fewer_frames_leaves_no_stale_records(tmp_path, collection):
    video = touch(str(tmp_path / "v.mp4"))
    record = build_media_record(video, str(tmp_path))
    write_media_embeddings(collection, [record], basis(0, 1, 2), [video] * 3)
    write_media_embeddings(collection, [record], basis(3), [video])
    assert stored(collection, record) == [(record.media_id, 0)]


def test_still_image_keeps_media_id_as_record_id(tmp_path, collection):
    image = touch(str(tmp_path / "a.png"))
    record = build_media_record(image, str(tmp_path))
    written = write_media_embeddings(collection, [record], basis(1), [image])
    assert written == [record]
    assert stored(collection, record) == [(record.media_id, 0)]


def test_trash_removes_every_frame_record(tmp_path, collection):
    video = touch(str(tmp_path / "v.mp4"))
    record = build_media_record(video, str(tmp_path))
    write_media_embeddings(collection, [record], basis(0, 1, 2), [video] * 3)
    db = str(tmp_path / "db")
    assert trash_and_delete_indexed_media(video, db, collection)
    assert stored(collection, record) == []
    assert not os.path.exists(video)


def test_invalidate_animated_media_runs_once(tmp_path):
    store = IndexStore(str(tmp_path / "db"))
    paths = [touch(str(tmp_path / n)) for n in ("v.mp4", "a.gif", "b.webp", "c.png")]
    store.upsert_media_records([build_media_record(p, str(tmp_path)) for p in paths])

    assert store.invalidate_animated_media() == 3
    mtimes = {
        os.path.basename(r.path): r.mtime
        for r in store.get_media_by_paths(paths).values()
    }
    assert mtimes["v.mp4"] == mtimes["a.gif"] == mtimes["b.webp"] == -1
    assert mtimes["c.png"] != -1
    assert store.invalidate_animated_media() == 0


def test_invalidate_redecoded_stills_marks_rotated_and_multi_image_files(tmp_path):
    store = IndexStore(str(tmp_path / "db"))
    exif = Image.Exif()
    exif[0x0112] = 6
    red, blue = Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")
    red.save(tmp_path / "rotated.jpg", exif=exif)
    red.save(tmp_path / "plain.jpg")
    red.save(tmp_path / "mpo.jpg", "MPO", save_all=True, append_images=[blue])
    red.save(tmp_path / "anim.png", save_all=True, append_images=[blue])
    red.save(tmp_path / "plain.png")
    paths = [str(p) for p in tmp_path.iterdir() if p.is_file()]
    paths.append(touch(str(tmp_path / "v.mp4")))
    store.upsert_media_records([build_media_record(p, str(tmp_path)) for p in paths])

    assert store.invalidate_redecoded_stills() == 3
    stale = {
        os.path.basename(r.path)
        for r in store.get_media_by_paths(paths).values()
        if r.mtime == -1
    }
    assert stale == {"rotated.jpg", "mpo.jpg", "anim.png"}
    assert store.invalidate_redecoded_stills() == 0


def test_index_refuses_an_image_detail_it_was_not_built_with(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    try:
        open_images_collection(client, 140)
        assert open_images_collection(client, 140).metadata["max_soft_tokens"] == 140
        with pytest.raises(ValueError, match="max_soft_tokens=140"):
            open_images_collection(client, 280)
        with pytest.raises(ValueError):
            open_images_collection(client, None)
    finally:
        client.close()
