import functools
import html
import os
import time

import cv2
import gradio as gr
from gradio.data_classes import FileData

from device import get_best_device
from find_duplicates import (
    filter_gallery_items,
    filter_resolved_pairs,
    find_duplicates_in_folder,
    find_duplicates_in_folders,
)
from index_store import (
    DismissedPairs,
    get_media_file_info,
    is_path_under_folder,
    media_type_for_path,
    relative_caption,
    trash_and_delete_indexed_media,
)

DB_ROOT = "img_db"
device = get_best_device()

# OpenCV FourCC tags of codecs browsers decode in mp4/mov/webm. HEVC plays in
# Chromium on Windows and macOS but not in Firefox.
BROWSER_VIDEO_CODECS = {"h264", "avc1", "hevc", "hvc1", "hev1", "vp80", "vp90", "av01"}
BROWSER_VIDEO_CONTAINERS = {".mp4", ".mov", ".webm"}


def is_browser_playable(path: str) -> bool:
    if os.path.splitext(path)[1].lower() not in BROWSER_VIDEO_CONTAINERS:
        return False
    cap = cv2.VideoCapture(path)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return (
        fourcc.to_bytes(4, "little").decode("latin-1").lower() in BROWSER_VIDEO_CODECS
    )


_gradio_format_video = gr.Video._format_video


def _format_preview_video(self, path):
    if path is not None and is_browser_playable(str(path)):
        return FileData(path=str(path))
    return _gradio_format_video(self, path)


# gr.Video re-encodes HEVC and anything in .mov into its cache on every render. Patched
# on the class because Gradio rebuilds components for each update; it replaces a
# private method, so if Gradio renames it every such video is converted again.
gr.Video._format_video = _format_preview_video


def get_relative_caption(abs_path: str, indexed_folders: list[str]) -> str:
    """Returns the path relative to the deepest matching indexed parent folder."""
    if not abs_path:
        return ""
    if not indexed_folders:
        return abs_path

    folders = sorted(
        [f.strip() for f in indexed_folders if f and f.strip()],
        key=len,
        reverse=True,
    )
    for folder in folders:
        if is_path_under_folder(abs_path, folder):
            return relative_caption(abs_path, folder)
    return abs_path


def preview_updates(path: str, exists: bool) -> tuple[dict, dict]:
    """(image, video) preview updates showing the file in the matching component."""
    is_video = exists and media_type_for_path(path) == "video"
    shown = path if exists else None
    return (
        gr.update(value=None if is_video else shown, visible=not is_video),
        gr.update(value=shown if is_video else None, visible=is_video),
    )


def render_duplicate_pair_view(
    pairs: list,
    current_idx: int,
    indexed_folders: list[str],
):
    """Generates UI updates for the side-by-side duplicate reviewer."""
    if not pairs or current_idx < 0 or current_idx >= len(pairs):
        return (
            gr.Column(visible=False),
            0,
            "No duplicate pairs to review",
            gr.update(value=None, visible=True),
            "",
            gr.update(value=None, visible=True),
            "",
            gr.Button(value="Move to Recycle Bin", interactive=False),
            gr.Button(value="Move to Recycle Bin", interactive=False),
            gr.Button(interactive=False),
            gr.Button(interactive=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.Button(value="Not Duplicates", interactive=False),
        )

    sim, path_a, path_b = pairs[current_idx]
    folders = list(indexed_folders or [])
    info_a = get_media_file_info(path_a, base_folders=folders)
    info_b = get_media_file_info(path_b, base_folders=folders)

    status_text = (
        f"**Duplicate Pair {current_idx + 1} of {len(pairs)}** &nbsp;&bull;&nbsp; "
        f"**{sim * 100:.1f}%** Similarity"
    )

    def format_card_html(info: dict) -> str:
        if not info.get("exists"):
            missing_path = html.escape(str(info.get("path", "")))
            return (
                f"<div class='dup-info-card'>"
                f"  <div class='dup-info-caption' style='color: var(--body-text-color-subdued, #888);'>File Missing or Removed</div>"
                f"  <div class='dup-info-path' title='{missing_path}'>{missing_path}</div>"
                f"</div>"
            )

        caption = html.escape(str(info.get("caption", "")))
        full_path = html.escape(str(info.get("path", "")))
        dim_str = html.escape(str(info.get("dim_str", "Unknown")))
        size_str = html.escape(str(info.get("size_str", "0 B")))
        mtime_str = html.escape(str(info.get("mtime_str", "Unknown")))

        return (
            f"<div class='dup-info-card'>"
            f"  <div class='dup-info-caption' title='{full_path}'>{caption}</div>"
            f"  <div class='dup-info-grid'>"
            f"    <div class='dup-info-row'>"
            f"      <span class='dup-info-label'>Resolution</span>"
            f"      <span class='dup-info-val'>{dim_str}</span>"
            f"    </div>"
            f"    <div class='dup-info-row'>"
            f"      <span class='dup-info-label'>File Size</span>"
            f"      <span class='dup-info-val'>{size_str}</span>"
            f"    </div>"
            f"    <div class='dup-info-row'>"
            f"      <span class='dup-info-label'>Modified</span>"
            f"      <span class='dup-info-val'>{mtime_str}</span>"
            f"    </div>"
            f"    <div class='dup-info-row'>"
            f"      <span class='dup-info-label'>Location</span>"
            f"      <span class='dup-info-val dup-info-path' title='{full_path}'>{full_path}</span>"
            f"    </div>"
            f"  </div>"
            f"</div>"
        )

    info_a_html = format_card_html(info_a)
    info_b_html = format_card_html(info_b)

    can_trash_a = info_a["exists"]
    can_trash_b = info_b["exists"]

    label_a = "Move to Recycle Bin" if can_trash_a else "Remove Record"
    label_b = "Move to Recycle Bin" if can_trash_b else "Remove Record"

    has_prev = current_idx > 0
    has_next = current_idx < len(pairs) - 1
    dismissed = DismissedPairs(DB_ROOT).is_dismissed(path_a, path_b)
    dismiss_label = "Restore Pair" if dismissed else "Not Duplicates"
    image_a, video_a = preview_updates(path_a, can_trash_a)
    image_b, video_b = preview_updates(path_b, can_trash_b)

    return (
        gr.Column(visible=True),
        current_idx,
        status_text,
        image_a,
        info_a_html,
        image_b,
        info_b_html,
        gr.Button(value=label_a, interactive=True),
        gr.Button(value=label_b, interactive=True),
        gr.Button(interactive=has_prev),
        gr.Button(interactive=has_next),
        video_a,
        video_b,
        gr.Button(value=dismiss_label, interactive=True),
    )


def handle_duplicate_nav(
    step: int,
    current_idx: int,
    pairs: list,
    indexed_folders: list[str],
):
    """Navigate backward or forward through duplicate pairs."""
    if not pairs:
        new_idx = 0
    else:
        new_idx = max(0, min(len(pairs) - 1, current_idx + step))
    return render_duplicate_pair_view(pairs, new_idx, indexed_folders)


def review_remaining_pairs(
    gallery_images: list,
    pairs: list,
    current_idx: int,
    indexed_folders: list[str],
):
    """Shows the pair now at current_idx, or returns to search once none are left."""
    new_idx = max(0, min(len(pairs) - 1, current_idx)) if pairs else 0
    if not pairs:
        gr.Info("All duplicate pairs have been resolved.")
        selected_tabs = gr.Tabs(selected="tab_search", elem_classes=["hide-tabs-nav"])
    else:
        selected_tabs = gr.Tabs(
            selected="tab_duplicates", elem_classes=["show-tabs-nav"]
        )
    return (
        gallery_images,
        pairs,
        selected_tabs,
        *render_duplicate_pair_view(pairs, new_idx, indexed_folders),
    )


def handle_trash_duplicate(
    target_side: str,
    current_idx: int,
    pairs: list,
    gallery_images: list,
    current_db_path: str,
    chroma_client,
    indexed_folders: list[str],
):
    """Trashes the selected image from a duplicate pair and updates the reviewer."""
    if not pairs or current_idx < 0 or current_idx >= len(pairs):
        return (
            gallery_images,
            pairs,
            gr.Tabs(selected="tab_search", elem_classes=["hide-tabs-nav"]),
            *render_duplicate_pair_view([], 0, indexed_folders),
        )

    _sim, path_a, path_b = pairs[current_idx]
    folders = list(indexed_folders or [])
    info_a = get_media_file_info(path_a, base_folders=folders)
    info_b = get_media_file_info(path_b, base_folders=folders)

    if target_side == "left":
        target_path = path_a
        target_info = info_a
    elif target_side == "right":
        target_path = path_b
        target_info = info_b
    else:
        return (
            gallery_images,
            pairs,
            gr.Tabs(selected="tab_duplicates", elem_classes=["show-tabs-nav"]),
            *render_duplicate_pair_view(pairs, current_idx, indexed_folders),
        )

    collection = None
    if chroma_client:
        try:
            collection = chroma_client.get_collection("images")
        except Exception as e:
            print(f"Error accessing collection: {e}")

    file_existed = target_info.get("exists", False)
    success = trash_and_delete_indexed_media(target_path, current_db_path, collection)
    if success:
        if not file_existed:
            file_name = os.path.basename(target_path)
            gr.Info(f"Removed missing record '{file_name}' from index.")
    else:
        gr.Warning(
            f"Could not trash '{target_path}'. File may be locked by another process or permission denied."
        )
        return (
            gallery_images,
            pairs,
            gr.Tabs(selected="tab_duplicates", elem_classes=["show-tabs-nav"]),
            *render_duplicate_pair_view(pairs, current_idx, indexed_folders),
        )

    remaining_pairs = filter_resolved_pairs(pairs, target_path)
    updated_gallery = filter_gallery_items(gallery_images, target_path)
    return review_remaining_pairs(
        updated_gallery, remaining_pairs, current_idx, indexed_folders
    )


def handle_toggle_dismissed(
    current_idx: int,
    pairs: list,
    gallery_images: list,
    indexed_folders: list[str],
    show_dismissed: bool,
    max_gallery_items: int,
):
    """Marks the current pair as not duplicates, or restores a dismissed one."""
    if not pairs or current_idx < 0 or current_idx >= len(pairs):
        return review_remaining_pairs(gallery_images, pairs, 0, indexed_folders)

    _, path_a, path_b = pairs[current_idx]
    store = DismissedPairs(DB_ROOT)
    if store.is_dismissed(path_a, path_b):
        store.restore(path_a, path_b)
    else:
        store.dismiss(path_a, path_b)
        if not show_dismissed:
            pairs = pairs[:current_idx] + pairs[current_idx + 1 :]
            gallery_images = duplicate_gallery_items(pairs, indexed_folders)[
                : int(max_gallery_items)
            ]
    return review_remaining_pairs(gallery_images, pairs, current_idx, indexed_folders)


def duplicate_gallery_items(
    pairs: list, indexed_folders: list[str]
) -> list[tuple[str, str]]:
    """Both files of each pair, in pair order, for the results gallery."""
    gallery_images = []
    for _, path1, path2 in pairs:
        for path in (path1, path2):
            if os.path.exists(path):
                gallery_images.append(
                    (path, get_relative_caption(path, indexed_folders))
                )
            else:
                print(f"Missing: {path}")
    return gallery_images


def empty_duplicate_results():
    return (
        [],
        [],
        gr.Tabs(selected="tab_search", elem_classes=["hide-tabs-nav"]),
        *render_duplicate_pair_view([], 0, []),
    )


def make_duplicate_progress_callback(progress):
    def callback(stage: str, **kwargs):
        if stage == "scanning":
            progress(0.05, desc="Scanning folders...")
        elif stage == "loading_embeddings":
            total = kwargs.get("total", 0)
            progress(0.2, desc=f"Loading cached embeddings ({total:,} files)...")
        elif stage == "embedding":
            completed = kwargs.get("completed", 0)
            total = kwargs.get("total", 0)
            frac = 0.2 + 0.55 * (completed / total if total else 1.0)
            progress(frac, desc=f"Embedding new/updated files ({completed}/{total})...")
        elif stage == "comparing":
            total = kwargs.get("total", 0)
            progress(0.8, desc=f"Comparing {total:,} items for duplicates...")
        elif stage == "done":
            pairs = kwargs.get("pairs", 0)
            progress(1.0, desc=f"Found {pairs:,} duplicate pair(s).")

    return callback


def handle_find_duplicates(
    duplicate_folder_path: str,
    duplicate_threshold: float,
    current_model_path: str,
    current_db_path: str,
    active_model_state_val,
    active_processor_state_val,
    active_chroma_client_state_val,
    batch_size_ui: int,
    verbose_ui: bool,
    initial_n_results_ui: int,
    indexed_folders: list[str],
    show_dismissed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    """Finds duplicate images in a folder using the active model and ChromaDB."""
    if not duplicate_folder_path:
        gr.Warning("Please select a folder from the indexed folders.")
        return empty_duplicate_results()

    if not current_model_path or not current_db_path:
        gr.Warning("No active model or DB path. Please select a model first.")
        return empty_duplicate_results()

    if (
        not active_model_state_val
        or not active_processor_state_val
        or not active_chroma_client_state_val
    ):
        gr.Warning(
            "Model components (model, processor, or DB client) not loaded. Please re-select a model."
        )
        return empty_duplicate_results()

    scan_all_folders = duplicate_folder_path == "All"
    if scan_all_folders:
        duplicate_folders = list(indexed_folders or [])
        missing_folders = [
            folder for folder in duplicate_folders if not os.path.isdir(folder)
        ]
        duplicate_folders = [
            folder for folder in duplicate_folders if os.path.isdir(folder)
        ]
        if not duplicate_folders:
            gr.Warning("No indexed folders are available to scan.")
            return empty_duplicate_results()
        if missing_folders:
            print(
                "Skipping missing indexed folders: "
                + ", ".join(os.path.abspath(folder) for folder in missing_folders)
            )
            gr.Warning(f"Skipping {len(missing_folders)} missing indexed folder(s).")
    elif not os.path.isdir(duplicate_folder_path):
        print(f"Folder not found on disk: {os.path.abspath(duplicate_folder_path)}")
        gr.Warning(f"Folder not found: {duplicate_folder_path}")
        return empty_duplicate_results()
    else:
        duplicate_folders = [duplicate_folder_path]

    start_time = time.time()
    print(f"Processing duplicate search: {duplicate_folder_path}")
    print("Search Mode: DUPLICATES")
    progress_cb = make_duplicate_progress_callback(progress)

    try:
        if scan_all_folders:
            pairs = find_duplicates_in_folders(
                folder_paths=duplicate_folders,
                threshold=duplicate_threshold,
                batch_size=batch_size_ui,
                block_size=1024,
                active_model=active_model_state_val,
                active_processor=active_processor_state_val,
                active_chroma_client=active_chroma_client_state_val,
                db_path=current_db_path,
                device=device,
                progress_callback=progress_cb,
            )
        else:
            pairs = find_duplicates_in_folder(
                folder_path=duplicate_folder_path,
                threshold=duplicate_threshold,
                batch_size=batch_size_ui,
                block_size=1024,
                active_model=active_model_state_val,
                active_processor=active_processor_state_val,
                active_chroma_client=active_chroma_client_state_val,
                db_path=current_db_path,
                device=device,
                progress_callback=progress_cb,
            )

        hidden_count = 0
        if not show_dismissed:
            shown_pairs = DismissedPairs(DB_ROOT).undismissed(pairs)
            hidden_count = len(pairs) - len(shown_pairs)
            pairs = shown_pairs

        gallery_images = duplicate_gallery_items(pairs, indexed_folders)
        total_images_found = len(gallery_images)
        gallery_images = gallery_images[: int(initial_n_results_ui)]
        images_displayed = len(gallery_images)
        if hidden_count:
            gr.Info(f"Hid {hidden_count} pair(s) marked as not duplicates.")

        if not pairs:
            gr.Info("No duplicate or near-duplicate pairs found.")
        else:
            if total_images_found > initial_n_results_ui:
                gr.Info(
                    f"Found {len(pairs)} duplicate pairs ({total_images_found} images). "
                    f"Showing {images_displayed} images."
                )
            else:
                gr.Info(
                    f"Found {len(pairs)} duplicate pairs. Showing {images_displayed} images in gallery."
                )
            if verbose_ui:
                print(f"Found {len(pairs)} pairs:")
                for sim, p1, p2 in pairs:
                    print(f"{sim:.6f}\t{p1}\t{p2}")

        print(f"Returning {len(pairs)} duplicate pairs.")
        end_time = time.time()
        print(f"Search completed in {(end_time - start_time):.2f}s")
        view_updates = render_duplicate_pair_view(pairs, 0, indexed_folders)
        if not pairs:
            selected_tabs = gr.Tabs(
                selected="tab_search", elem_classes=["hide-tabs-nav"]
            )
        else:
            selected_tabs = gr.Tabs(
                selected="tab_search", elem_classes=["show-tabs-nav"]
            )
        return (
            gallery_images,
            pairs,
            selected_tabs,
            *view_updates,
        )

    except Exception as e:
        print(f"Error finding duplicates: {e}")
        gr.Warning(f"Failed to find duplicates: {e}", title="Error")
        progress(1, desc="Error.")
        end_time = time.time()
        print(f"Search completed in {(end_time - start_time):.2f}s")
        return empty_duplicate_results()


def with_duplicate_gallery(fn):
    """Also returns fn's gallery output (its first) for duplicate_gallery_state.

    Trashing can't take the Gallery itself as an input: Gradio rejects gallery
    inputs that reference files no longer on disk, which "Remove Record" is for.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        return (*result, result[0])

    return wrapper
