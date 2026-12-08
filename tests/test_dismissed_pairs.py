import duplicate_ui
from index_store import DismissedPairs


def make_pair(tmp_path):
    a, b = str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")
    for path in (a, b):
        with open(path, "wb") as handle:
            handle.write(b"x")
    return a, b


def test_dismissed_pair_is_hidden_in_either_order_until_restored(tmp_path):
    a, b = make_pair(tmp_path)
    store = DismissedPairs(str(tmp_path / "db"))
    pairs = [(0.99, a, b)]

    store.dismiss(b, a)
    assert store.is_dismissed(a, b)
    assert store.undismissed(pairs) == []

    store.restore(a, b)
    assert store.undismissed(pairs) == pairs


def test_is_dismissed_uses_direct_lookup_without_full_scan(tmp_path, monkeypatch):
    a, b = make_pair(tmp_path)
    store = DismissedPairs(str(tmp_path / "db"))
    store.dismiss(a, b)
    monkeypatch.setattr(
        store,
        "undismissed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not scan")),
    )
    assert store.is_dismissed(a, b) is True
    assert store.is_dismissed(b, a) is True
    assert store.is_dismissed(a, str(tmp_path / "other.jpg")) is False


def test_changed_file_brings_dismissed_pair_back(tmp_path):
    a, b = make_pair(tmp_path)
    store = DismissedPairs(str(tmp_path / "db"))
    store.dismiss(a, b)

    with open(b, "ab") as handle:
        handle.write(b"edited")

    assert not store.is_dismissed(a, b)
    assert store.undismissed([(0.99, a, b)]) == [(0.99, a, b)]


def test_not_duplicates_button_hides_pair_unless_showing_dismissed(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(duplicate_ui, "DB_ROOT", str(tmp_path / "db"))
    a, b = make_pair(tmp_path)
    c = str(tmp_path / "c.jpg")
    with open(c, "wb") as handle:
        handle.write(b"x")
    pairs = [(0.99, a, b), (0.98, a, c)]

    shown = duplicate_ui.handle_toggle_dismissed(0, pairs, [], [], True, 10)
    assert shown[1] == pairs
    assert shown[-1].value == "Restore Pair"

    duplicate_ui.handle_toggle_dismissed(0, pairs, [], [], True, 10)  # restore
    hidden = duplicate_ui.handle_toggle_dismissed(0, pairs, [], [], False, 10)
    assert hidden[1] == [(0.98, a, c)]
    assert [path for path, _ in hidden[0]] == [a, c]


def test_toggle_dismissed_handles_empty_or_out_of_bounds_index(tmp_path, monkeypatch):
    monkeypatch.setattr(duplicate_ui, "DB_ROOT", str(tmp_path / "db"))
    res = duplicate_ui.handle_toggle_dismissed(5, [], [], [], False, 10)
    assert res[1] == []


def test_duplicate_progress_callback_advances_gradio_progress():
    updates = []

    def fake_progress(value, desc=None):
        updates.append((value, desc))

    cb = duplicate_ui.make_duplicate_progress_callback(fake_progress)
    cb("scanning")
    cb("loading_embeddings", total=10)
    cb("embedding", completed=5, total=10)
    cb("comparing", total=10)
    cb("done", pairs=2)

    assert len(updates) == 5
    values = [v for v, _ in updates]
    assert values == sorted(values)
    assert values[-1] == 1.0
