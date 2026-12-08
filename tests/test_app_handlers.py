import os
from unittest.mock import MagicMock

from PIL import Image

import app


def test_normalize_folder_input_strips_windows_quotes():
    assert app.normalize_folder_input('  "C:\\Users\\me\\Photos"  ') == (
        "C:\\Users\\me\\Photos"
    )
    assert app.normalize_folder_input("'/tmp/photos'") == "/tmp/photos"
    assert app.normalize_folder_input(None) == ""


def test_add_folder_guards_unloaded_components_and_clears_textbox_on_success(
    tmp_path, monkeypatch
):
    folder = tmp_path / "pics"
    folder.mkdir()
    db_path = str(tmp_path / "db")

    # Unloaded client should warn gracefully rather than raising AttributeError.
    folders, textbox = app.handle_add_folder_button_click(
        f'"{folder}"',
        "google/embeddinggemma-2",
        db_path,
        None,
        None,
        None,
        16,
    )
    assert folders == []
    assert textbox == f'"{folder}"'

    # Successful add strips quotes and clears textbox.
    called_with = []

    def fake_add(folders_to_process, **_kwargs):
        called_with.extend(folders_to_process)
        return 3, 1, False

    monkeypatch.setattr(app, "db_add_folders", fake_add)
    monkeypatch.setattr(app, "read_indexed_folders", lambda _db: [str(folder)])
    client = MagicMock()
    folders_ok, textbox_ok = app.handle_add_folder_button_click(
        f'"{folder}"',
        "google/embeddinggemma-2",
        db_path,
        object(),
        object(),
        client,
        16,
    )
    assert called_with == [str(folder)]
    assert folders_ok == [str(folder)]
    assert textbox_ok == ""


def test_trash_search_result_removes_item_from_gallery_and_disk(tmp_path):
    img = str(tmp_path / "shot.png")
    keep = str(tmp_path / "keep.png")
    Image.new("RGB", (8, 8)).save(img)
    Image.new("RGB", (8, 8)).save(keep)

    gallery = [(img, "shot.png"), (keep, "keep.png")]
    updated, updated_state, status, selected, actions = app.handle_trash_search_result(
        img, gallery, str(tmp_path / "db"), None
    )
    assert not os.path.exists(img)
    assert updated == [(keep, "keep.png")]
    assert updated_state == [(keep, "keep.png")]
    assert selected is None
    assert actions.visible is False
    assert "1 result" in status.value


def test_load_similar_query_image_returns_rgb_pil_image(tmp_path):
    img_path = str(tmp_path / "sample.png")
    Image.new("RGB", (16, 12), "green").save(img_path)

    query_text, pil_img = app.load_similar_query_image(img_path)
    assert query_text == ""
    assert isinstance(pil_img, Image.Image)
    assert pil_img.size == (16, 12)


def test_failed_model_load_does_not_bake_stale_soft_tokens_into_db_path(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("offline")

    monkeypatch.setattr(app, "load_model_and_processor", boom)
    monkeypatch.setattr(app, "track_model_download", lambda _p: None)
    gen = app.load_and_switch_model_db(
        "google/siglip2-base-patch16-224", soft_tokens=140
    )
    next(gen)
    result = next(gen)
    new_db_path = result[1]
    assert not new_db_path.endswith("_140")


def test_compact_db_handler_guards_unloaded_and_replaces_client(tmp_path, monkeypatch):
    from index_store import CompactResult

    # Unloaded DB path returns the existing client untouched.
    sentinel = object()
    assert app.handle_compact_db_button_click(None, sentinel) is sentinel

    # Loaded DB delegates to compact_db and returns the fresh client.
    old_client = MagicMock()
    new_client = MagicMock()
    seen = {}

    def fake_compact(db_path, client=None, progress_callback=None):
        seen["db_path"] = db_path
        seen["client"] = client
        if progress_callback:
            progress_callback(10, 10)
        return new_client, CompactResult(
            before_bytes=10 * 1024 * 1024,
            after_bytes=4 * 1024 * 1024,
            live_records=10,
            dropped_orphans=0,
        )

    monkeypatch.setattr(app, "compact_db", fake_compact)
    returned = app.handle_compact_db_button_click(str(tmp_path), old_client)
    assert returned is new_client
    assert seen == {"db_path": str(tmp_path), "client": old_client}
