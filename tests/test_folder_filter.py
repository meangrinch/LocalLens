import os

import chromadb
import numpy as np
import pytest

from index_store import (
    IndexStore,
    build_media_record,
    parse_chroma_id,
    query_filter_for_folder,
    update_media_folder_metadata,
    write_media_embeddings,
)


@pytest.fixture
def nested(tmp_path):
    root = str(tmp_path)
    a, ab = os.path.join(root, "a"), os.path.join(root, "a", "b")
    records = [
        build_media_record(os.path.join(a, "x.jpg"), a),
        build_media_record(
            os.path.join(ab, "y.jpg"), a
        ),  # initially owned by outer folder
        build_media_record(os.path.join(root, "ab", "z.jpg"), os.path.join(root, "ab")),
    ]
    return root, a, ab, records


def test_search_filter_uses_folder_id_and_includes_nested_folders(nested):
    root, a, ab, records = nested
    db_path = os.path.join(root, "db")
    store = IndexStore(db_path)
    store.upsert_folder(a)
    store.upsert_folder(ab)
    store.upsert_folder(os.path.join(root, "ab"))
    store.upsert_media_records(records)

    client = chromadb.PersistentClient(path=db_path)
    try:
        collection = client.create_collection(
            "images", metadata={"hnsw:space": "cosine"}
        )
        write_media_embeddings(
            collection,
            records,
            np.eye(len(records), 4, dtype=np.float32),
            [r.path for r in records],
        )

        # Reassigning nested media gives y.jpg to the more specific folder ab.
        reassigned = store.reassign_nested_media()
        assert [os.path.basename(r.path) for r in reassigned] == ["y.jpg"]
        assert reassigned[0].folder_path == ab
        update_media_folder_metadata(collection, reassigned)

        # Chroma stores no documents and only media_id + folder_id metadata.
        stored = collection.get(include=["documents", "metadatas"])
        assert all(doc is None for doc in stored["documents"])
        assert all(
            set(meta.keys()) == {"media_id", "folder_id"}
            for meta in stored["metadatas"]
        )

        by_id = {r.media_id: os.path.basename(r.path) for r in records}

        def names(folder):
            result = collection.query(
                query_embeddings=np.ones(4, dtype=np.float32),
                n_results=10,
                include=["embeddings"],
                **query_filter_for_folder(folder, store),
            )
            return sorted(by_id[parse_chroma_id(cid)[0]] for cid in result["ids"][0])

        assert names(ab) == ["y.jpg"]
        assert names(a) == ["x.jpg", "y.jpg"]
        if os.name == "nt":  # paths are case-insensitive, as in path_key
            assert names(ab.upper()) == ["y.jpg"]
        assert query_filter_for_folder("All", store) == {}
    finally:
        client.close()


def test_sample_media_includes_nested_files_owned_by_parent(nested):
    root, a, ab, records = nested
    store = IndexStore(os.path.join(root, "db"))
    store.upsert_media_records(records)

    assert [os.path.basename(r.path) for r in store.sample_media(10, ab)] == ["y.jpg"]
    assert sorted(os.path.basename(r.path) for r in store.sample_media(10, a)) == [
        "x.jpg",
        "y.jpg",
    ]


def test_parse_chroma_id_handles_single_and_multi_frame():
    assert parse_chroma_id("abc123") == ("abc123", 0)
    assert parse_chroma_id("abc123:0") == ("abc123", 0)
    assert parse_chroma_id("abc123:4") == ("abc123", 4)
