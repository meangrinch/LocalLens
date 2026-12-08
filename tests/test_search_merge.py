from types import SimpleNamespace

import pytest
import torch

import search as search_mod
from search import query_files, search


def test_image_search_returns_each_video_once(tmp_path, monkeypatch):
    monkeypatch.setattr(search_mod, "device", "cpu")
    video, image = str(tmp_path / "v.mp4"), str(tmp_path / "a.jpg")
    for path in (video, image):
        open(path, "wb").close()

    # Two frames of one video plus an image; legacy-style metadata without `frame`.
    collection = SimpleNamespace(
        query=lambda **_: {
            "ids": [["v:0", "v:1", "a"]],
            "documents": [[video, video, image]],
            "embeddings": [[[1.0, 0.0], [0.9, 0.436], [0.8, 0.6]]],
            "metadatas": [[{"media_id": "v"}, {"media_id": "v"}, {"media_id": "a"}]],
        }
    )
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="siglip"),
        get_image_features=lambda **_: SimpleNamespace(
            pooler_output=torch.tensor([[1.0, 0.0]])
        ),
    )
    processor = lambda **_: SimpleNamespace(to=lambda _device: {})

    results, status = search(
        "",
        object(),
        50,
        0.0,
        0.5,
        0.5,
        model,
        processor,
        1.0,
        0.0,
        SimpleNamespace(get_collection=lambda _: collection),
        str(tmp_path),
        False,
    )

    assert [path for path, _ in results] == [video, image]
    assert "2 results" in status


def test_search_fetches_requested_number_of_files_not_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(search_mod, "device", "cpu")
    video, a, b = (str(tmp_path / n) for n in ("v.mp4", "a.jpg", "b.jpg"))
    for path in (video, a, b):
        open(path, "wb").close()
    records = [
        ("v:0", video, [1.0, 0.0]),
        ("v:1", video, [0.99, 0.14]),
        ("v:2", video, [0.98, 0.2]),
        ("a", a, [0.9, 0.436]),
        ("b", b, [0.8, 0.6]),
    ]
    requested_n = []

    def query(n_results, **_):
        requested_n.append(n_results)
        ids, docs, embs = zip(*records[:n_results])
        return {
            "ids": [list(ids)],
            "documents": [list(docs)],
            "embeddings": [list(embs)],
            "metadatas": [[{} for _ in ids]],
        }

    model = SimpleNamespace(
        config=SimpleNamespace(model_type="siglip"),
        get_image_features=lambda **_: SimpleNamespace(
            pooler_output=torch.tensor([[1.0, 0.0]])
        ),
    )
    processor = lambda **_: SimpleNamespace(to=lambda _device: {})
    client = SimpleNamespace(get_collection=lambda _: SimpleNamespace(query=query))

    results, _ = search(
        "",
        object(),
        2,
        0.0,
        0.5,
        0.5,
        model,
        processor,
        1.0,
        0.0,
        client,
        str(tmp_path),
        False,
    )

    assert [path for path, _ in results] == [video, a]
    # First pass asks for n_files=2; expands to 2 * N_FRAMES only because duplicates filled the page.
    assert requested_n == [2, 16]


def test_query_files_does_not_overfetch_when_first_page_has_distinct_files():
    requested_n = []

    def query(n_results, **_):
        requested_n.append(n_results)
        return {
            "ids": [["a", "b"]],
            "documents": [["a.jpg", "b.jpg"]],
            "embeddings": [[[1.0, 0.0], [0.8, 0.6]]],
            "metadatas": [[{}, {}]],
        }

    res = query_files(SimpleNamespace(query=query), 2)
    assert requested_n == [2]
    assert res["documents"] == [["a.jpg", "b.jpg"]]


def test_text_search_uses_gte_sorts_descending_and_reports_threshold_hint(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(search_mod, "device", "cpu")
    exact, higher, far = (
        str(tmp_path / n) for n in ("exact.jpg", "higher.jpg", "far.jpg")
    )
    for path in (exact, higher, far):
        open(path, "wb").close()
    # Returned out of order by Chroma to confirm descending sort by recomputed score.
    collection = SimpleNamespace(
        query=lambda **_: {
            "ids": [["exact", "higher", "far"]],
            "documents": [[exact, higher, far]],
            "embeddings": [[[0.8, 0.6], [1.0, 0.0], [0.6, 0.8]]],
            "metadatas": [[{}, {}, {}]],
        }
    )
    monkeypatch.setattr(
        search_mod, "text_features", lambda *_: torch.tensor([[1.0, 0.0]])
    )

    results, status = search(
        "cat",
        None,
        50,
        0.8,
        0.5,
        0.5,
        object(),
        object(),
        None,
        None,
        SimpleNamespace(get_collection=lambda _: collection),
        str(tmp_path),
        False,
    )

    assert [path for path, _ in results] == [higher, exact]
    assert "2 results" in status

    empty, empty_status = search(
        "cat",
        None,
        50,
        1.5,
        0.5,
        0.5,
        object(),
        object(),
        None,
        None,
        SimpleNamespace(get_collection=lambda _: collection),
        str(tmp_path),
        False,
    )
    assert empty == []
    assert "Text Search Threshold" in empty_status


def test_combined_search_weights_image_higher_than_text(tmp_path, monkeypatch):
    monkeypatch.setattr(search_mod, "device", "cpu")
    img_match, txt_match = str(tmp_path / "img.jpg"), str(tmp_path / "txt.jpg")
    for path in (img_match, txt_match):
        open(path, "wb").close()

    # Text query = [1, 0], Image query = [0, 1].
    # img_match aligns with image query (img=1.0, txt=0.0).
    # txt_match aligns with text query (img=0.0, txt=1.0).
    collection = SimpleNamespace(
        query=lambda **_: {
            "ids": [["img", "txt"]],
            "documents": [[img_match, txt_match]],
            "embeddings": [[[0.0, 1.0], [1.0, 0.0]]],
            "metadatas": [[{}, {}]],
        }
    )
    monkeypatch.setattr(
        search_mod, "text_features", lambda *_: torch.tensor([[1.0, 0.0]])
    )
    monkeypatch.setattr(
        search_mod, "image_features", lambda *_: torch.tensor([[0.0, 1.0]])
    )
    processor = lambda **_: SimpleNamespace(to=lambda _device: {})

    # Default image weight (0.65): img_match scores 0.65, txt_match scores 0.35.
    results, _ = search(
        "cat",
        object(),
        50,
        0.0,
        0.5,
        0.5,
        object(),
        processor,
        None,
        None,
        SimpleNamespace(get_collection=lambda _: collection),
        str(tmp_path),
        False,
        show_scores=True,
    )
    assert [path for path, _ in results] == [img_match]
    assert results[0][1].endswith("0.650")

    # Lowering image weight to 0.25 flips preference to txt_match (0.75 vs 0.25).
    results_txt, _ = search(
        "cat",
        object(),
        50,
        0.0,
        0.5,
        0.5,
        object(),
        processor,
        None,
        None,
        SimpleNamespace(get_collection=lambda _: collection),
        str(tmp_path),
        False,
        show_scores=True,
        combined_image_weight=0.25,
    )
    assert [path for path, _ in results_txt] == [txt_match]
    assert results_txt[0][1].endswith("0.750")
    assert search_mod.DEFAULT_COMBINED_IMAGE_WEIGHT == pytest.approx(0.65)
