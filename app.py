import asyncio
import sys

# Silence "WinError 10054" console spam
if sys.platform == "win32":
    if hasattr(asyncio, "proactor_events"):
        _ProactorBasePipeTransport = asyncio.proactor_events._ProactorBasePipeTransport
    else:
        from asyncio.proactor_events import _ProactorBasePipeTransport

    _original_connection_lost = _ProactorBasePipeTransport._call_connection_lost

    def _safe_connection_lost(self, exc=None):
        try:
            _original_connection_lost(self, exc)
        except ConnectionResetError:
            pass
        except OSError as e:
            if e.winerror == 10054:
                pass
            else:
                raise

    _ProactorBasePipeTransport._call_connection_lost = _safe_connection_lost

import base64
import contextlib
import gc
import html
import io
import os
import subprocess
import threading
from pathlib import Path

import chromadb
import gradio as gr
import torch
from PIL import Image

from build_db import db_add_folders, db_delete_folder, db_update_indexed_folders
from device import get_best_device, get_best_dtype
from duplicate_ui import (
    DB_ROOT,
    empty_duplicate_results,
    handle_duplicate_nav,
    handle_find_duplicates,
    handle_toggle_dismissed,
    handle_trash_duplicate,
    render_duplicate_pair_view,
    with_duplicate_gallery,
)
from find_duplicates import filter_gallery_items
from index_store import (
    IndexStore,
    compact_db,
    db_size_bytes,
    format_bytes,
    migrate_legacy_db,
    open_images_collection,
    reveal_in_file_manager,
    trash_and_delete_indexed_media,
)
from model_utils import (
    SOFT_TOKEN_CHOICES,
    decode_frames,
    load_model_and_processor,
    probe_batch_size,
    supports_soft_tokens,
)
from search import (
    DEFAULT_COMBINED_IMAGE_WEIGHT,
    random_search,
    search,
)

__version__ = "1.9.0"

AVAILABLE_MODELS = [
    "google/embeddinggemma-2",
    "google/siglip2-so400m-patch14-384",
    "google/siglip2-so400m-patch16-512",
    "google/siglip2-base-patch16-224",
]
DEFAULT_MODEL_PATH = None
# EmbeddingGemma 2's own default; its index keeps the folder name it had before the option.
DEFAULT_SOFT_TOKENS = 280

INITIAL_N_RESULTS = 50  # Number of results to fetch from ChromaDB before filtering

FALLBACK_SIGLIP_THRESHOLD = -8.0
FALLBACK_TEXT_COSINE_THRESHOLD = 0.0
FALLBACK_COMBINED_THRESHOLD = 0.55
FALLBACK_IMAGE_ONLY_THRESHOLD = 0.70
FALLBACK_DUPLICATE_THRESHOLD = 0.97
MODEL_CONFIDENCE_DEFAULTS = {
    # Cosine search thresholds per max_soft_tokens; each passes the same share of
    # non-matches as SigLIP's defaults on screenshot and anime test sets (mean of
    # the two). 560 and 1120 are estimated from a 50-image subset.
    "google/embeddinggemma-2": {
        70: {
            "text_thresh": 0.65,
            "combined_thresh": 0.79,
            "image_only_thresh": 0.85,
            "duplicate_thresh": 0.97,
        },
        140: {
            "text_thresh": 0.64,
            "combined_thresh": 0.78,
            "image_only_thresh": 0.84,
            "duplicate_thresh": 0.97,
        },
        280: {
            "text_thresh": 0.62,
            "combined_thresh": 0.76,
            "image_only_thresh": 0.81,
            "duplicate_thresh": 0.97,
        },
        560: {
            "text_thresh": 0.62,
            "combined_thresh": 0.75,
            "image_only_thresh": 0.80,
            "duplicate_thresh": 0.97,
        },
        1120: {
            "text_thresh": 0.62,
            "combined_thresh": 0.76,
            "image_only_thresh": 0.82,
            "duplicate_thresh": 0.97,
        },
    },
    "google/siglip2-so400m-patch14-384": {
        "text_thresh": -8.0,
        "combined_thresh": 0.60,
        "image_only_thresh": 0.85,
        "duplicate_thresh": 0.97,
    },
    "google/siglip2-so400m-patch16-512": {
        "text_thresh": -8.0,
        "combined_thresh": 0.60,
        "image_only_thresh": 0.85,
        "duplicate_thresh": 0.97,
    },
    "google/siglip2-base-patch16-224": {
        "text_thresh": -8.0,
        "combined_thresh": 0.60,
        "image_only_thresh": 0.85,
        "duplicate_thresh": 0.97,
    },
}
# Upper bound; probe_batch_size lowers it when the model's batches won't fit in VRAM.
DEFAULT_BATCH_SIZE = 16
# EmbeddingGemma 2 on CUDA keeps getting faster past the default (measured up to 64):
# larger batches amortize the forward pass's per-call CPU work.
SOFT_TOKEN_MAX_BATCH_SIZE = 64

device = get_best_device()
dtype = get_best_dtype(device)

_cancel_indexing_event = threading.Event()


def release_device_memory(target_device: torch.device | str) -> None:
    """Reclaims Python references and GPU allocator cache between model loads."""
    gc.collect()
    dev_type = (
        target_device.type if hasattr(target_device, "type") else str(target_device)
    )
    if dev_type == "cuda":
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    elif dev_type == "xpu" and hasattr(torch, "xpu"):
        with contextlib.suppress(Exception):
            torch.xpu.empty_cache()
    elif dev_type == "mps" and hasattr(torch, "mps"):
        with contextlib.suppress(Exception):
            torch.mps.empty_cache()


def get_simplified_model_identifier(model_path_str: str) -> str:
    """Extracts a simplified model identifier (type+size) from the model path."""
    name_lower = model_path_str.lower()
    parts = name_lower.split("/")
    model_name_part = parts[-1]

    if "siglip2" in model_name_part:
        if "so400m" in model_name_part and "384" in model_name_part:
            return "siglip2-so400m-384"
        sub_parts = model_name_part.split("-")
        if len(sub_parts) >= 2:
            return f"{sub_parts[0]}-{sub_parts[1]}"  # "siglip2-so400m", "siglip2-base"
        return model_name_part
    return model_name_part.replace("-", "_").replace(".", "_")


def text_threshold_slider(value: float, has_logits: bool = True, visible: bool = True):
    if has_logits:
        return gr.Slider(
            minimum=-15.0,
            maximum=15.0,
            step=0.1,
            value=value,
            visible=visible,
            label="Text Search Threshold (Logit)",
            info="Minimum logit for text-only search. Higher = fewer, closer matches.",
        )
    return gr.Slider(
        minimum=0.0,
        maximum=1.0,
        step=0.01,
        value=value,
        visible=visible,
        label="Text Search Threshold",
        info="Minimum similarity for text-only search. Higher = fewer, closer matches.",
    )


def generate_db_path_for_model(
    model_path_str: str, soft_tokens: int | None = None
) -> str:
    """Generates a database directory path like 'img_db/simplified_model_id/'."""
    simplified_id = get_simplified_model_identifier(model_path_str)
    # Embeddings from different image detail levels don't compare, so each gets an index.
    if soft_tokens and soft_tokens != DEFAULT_SOFT_TOKENS:
        simplified_id += f"_{soft_tokens}"
    return os.path.join(DB_ROOT, simplified_id)


def normalize_folder_input(raw_path: str | None) -> str:
    """Strips whitespace and surrounding quotes (e.g. from Windows 'Copy as path')."""
    if not raw_path:
        return ""
    return raw_path.strip().strip('"').strip("'").strip()


def browse_for_folder():
    """Opens a native OS folder picker in a subprocess to stay thread-safe."""
    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "path = filedialog.askdirectory(title='Select Folder to Index'); "
        "root.destroy(); print(path or '')"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        selected = result.stdout.strip()
        if selected:
            return os.path.normpath(selected)
        if result.returncode != 0:
            gr.Warning("Folder picker is unavailable in this environment.")
    except Exception as e:
        print(f"Error opening folder picker: {e}")
        gr.Warning("Could not open the folder picker.")
    return gr.skip()


def read_indexed_folders(db_path: str) -> list[str]:
    """Reads indexed folders from the SQLite registry, falling back to the legacy text file."""
    if not db_path:
        return []
    try:
        folders = IndexStore(db_path).list_folders()
        if folders:
            return folders
    except Exception as e:
        print(f"Error reading indexed folders registry: {e}")

    indexed_folders_file = os.path.join(db_path, "indexed_folders.txt")
    folders = []
    if os.path.exists(indexed_folders_file):
        try:
            with open(indexed_folders_file, "r") as f:
                folders = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Error reading indexed folders: {e}")
            gr.Warning(f"Could not read indexed folders file: {indexed_folders_file}")
    return folders


def track_model_download(progress: gr.Progress) -> None:
    """Lets Gradio's tqdm tracking follow huggingface_hub's Xet downloads, one bar per file.

    hf_xet reports progress from its own threads, where Gradio finds no request context
    and drops the update. It also opens a second bar per file, for network bytes.
    """
    send = progress._progress_callback()
    progress._progress_callback = lambda: send
    track = progress.tqdm

    def tqdm(iterable, desc=None, total=None, unit="steps", _tqdm=None):
        if _tqdm is not None and str(desc).endswith(": downloading bytes"):
            # Detached, or its updates would be added to the bar that is kept.
            _tqdm._progress = None
            return None
        return track(iterable, desc, total, unit, _tqdm=_tqdm)

    progress.tqdm = tqdm


def load_and_switch_model_db(
    selected_model_path: str,
    soft_tokens: int = DEFAULT_SOFT_TOKENS,
    previous_chroma_client=None,
    progress=gr.Progress(track_tqdm=True),
):
    """Loads the selected model, its processor, and initializes/loads its specific ChromaDB."""
    if previous_chroma_client is not None:
        with contextlib.suppress(Exception):
            previous_chroma_client.close()
    yield (
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        None,
        gr.Dropdown(interactive=False),
        None,
        None,
        gr.Dropdown(interactive=False),
    )

    release_device_memory(device)

    if not selected_model_path:
        yield (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            [],
            text_threshold_slider(FALLBACK_SIGLIP_THRESHOLD, visible=False),
            FALLBACK_COMBINED_THRESHOLD,
            FALLBACK_IMAGE_ONLY_THRESHOLD,
            gr.Dropdown(interactive=True),
            DEFAULT_BATCH_SIZE,
            FALLBACK_DUPLICATE_THRESHOLD,
            gr.Dropdown(visible=False, interactive=True),
        )
        return

    progress(0, desc="Starting model...")
    track_model_download(progress)
    ui_siglip_thresh_to_set = FALLBACK_SIGLIP_THRESHOLD
    ui_combined_thresh_to_set = FALLBACK_COMBINED_THRESHOLD
    ui_image_only_thresh_to_set = FALLBACK_IMAGE_ONLY_THRESHOLD
    ui_duplicate_thresh_to_set = FALLBACK_DUPLICATE_THRESHOLD
    ui_batch_size_to_set = DEFAULT_BATCH_SIZE
    # Avoid baking stale soft_tokens into the path before confirming the model supports them.
    new_db_path = generate_db_path_for_model(selected_model_path)
    try:
        progress(0.1, desc="Loading model...")
        new_model, new_processor = load_model_and_processor(
            selected_model_path, device, dtype, soft_tokens
        )
        has_soft_tokens = supports_soft_tokens(new_processor)
        if not has_soft_tokens:
            soft_tokens = None
        new_db_path = generate_db_path_for_model(selected_model_path, soft_tokens)
        progress(0.3, desc=f"DB path: {new_db_path}")
        if not os.path.exists(new_db_path):
            os.makedirs(new_db_path)
            progress(0.35, desc=f"Created directory: {new_db_path}")
        indexed_folders_file = os.path.join(new_db_path, "indexed_folders.txt")
        if not os.path.exists(indexed_folders_file):
            try:
                with open(indexed_folders_file, "a"):
                    pass
                progress(0.4, desc=f"Created {indexed_folders_file}")
            except Exception as e:
                print(f"Error creating indexed folders file: {e}")
        progress(0.5, desc="Sizing batches to available memory...")
        # Other devices get the bound itself, so they keep the default.
        raise_bound = has_soft_tokens and device.type == "cuda"
        ui_batch_size_to_set = probe_batch_size(
            new_model,
            new_processor,
            device,
            SOFT_TOKEN_MAX_BATCH_SIZE if raise_bound else DEFAULT_BATCH_SIZE,
        )
        progress(0.6, desc="Calculating params...")
        new_logit_scale_exp_val = (
            new_model.logit_scale.exp().item()
            if hasattr(new_model, "logit_scale")
            else None
        )
        new_logit_bias_val = (
            new_model.logit_bias.item() if hasattr(new_model, "logit_bias") else None
        )
        has_logits = (
            new_logit_scale_exp_val is not None and new_logit_bias_val is not None
        )
        model_specific_conf = MODEL_CONFIDENCE_DEFAULTS.get(selected_model_path, {})
        if soft_tokens:
            model_specific_conf = model_specific_conf.get(soft_tokens, {})
        ui_siglip_thresh_to_set = model_specific_conf.get(
            "text_thresh",
            FALLBACK_SIGLIP_THRESHOLD if has_logits else FALLBACK_TEXT_COSINE_THRESHOLD,
        )
        ui_combined_thresh_to_set = model_specific_conf.get(
            "combined_thresh", FALLBACK_COMBINED_THRESHOLD
        )
        ui_image_only_thresh_to_set = model_specific_conf.get(
            "image_only_thresh", FALLBACK_IMAGE_ONLY_THRESHOLD
        )
        ui_duplicate_thresh_to_set = model_specific_conf.get(
            "duplicate_thresh", FALLBACK_DUPLICATE_THRESHOLD
        )
        progress(0.7, desc="Initializing ChromaDB client...")
        new_chroma_client = chromadb.PersistentClient(path=new_db_path)
        collection = open_images_collection(new_chroma_client, soft_tokens)
        try:
            migrated_count = migrate_legacy_db(new_db_path, collection)
            if migrated_count:
                progress(0.85, desc=f"Migrated {migrated_count} legacy records.")
        except Exception as db_e:
            print(f"ChromaDB collection error: {db_e}")
            gr.Warning(
                f"ChromaDB client initialized for '{new_db_path}', but error migrating legacy records: {db_e}"
            )
        progress(0.9, desc="ChromaDB client initialized.")
        gr.Info(
            f"Successfully switched to model: {selected_model_path} and DB: {new_db_path}"
        )
        current_indexed_folders = read_indexed_folders(new_db_path)
        yield (
            selected_model_path,
            new_db_path,
            new_model,
            new_processor,
            new_logit_scale_exp_val,
            new_logit_bias_val,
            new_chroma_client,
            current_indexed_folders,
            text_threshold_slider(ui_siglip_thresh_to_set, has_logits),
            ui_combined_thresh_to_set,
            ui_image_only_thresh_to_set,
            gr.Dropdown(interactive=True),
            ui_batch_size_to_set,
            ui_duplicate_thresh_to_set,
            gr.Dropdown(visible=has_soft_tokens, interactive=True),
        )
    except Exception as e:
        print(f"Error loading model/DB: {e}")
        gr.Warning(
            f"Error loading model/DB for {selected_model_path}: {e}", title="Error"
        )
        current_indexed_folders_on_error = read_indexed_folders(new_db_path)
        yield (
            selected_model_path,
            new_db_path,
            None,
            None,
            None,
            None,
            None,
            current_indexed_folders_on_error,
            text_threshold_slider(FALLBACK_SIGLIP_THRESHOLD, visible=False),
            FALLBACK_COMBINED_THRESHOLD,
            FALLBACK_IMAGE_ONLY_THRESHOLD,
            gr.Dropdown(interactive=True),
            DEFAULT_BATCH_SIZE,
            FALLBACK_DUPLICATE_THRESHOLD,
            gr.Dropdown(visible=False, interactive=True),
        )


def make_index_progress_callback(progress):
    def callback(status, **kwargs):
        if status == "start_processing":
            total_images = kwargs.get("total_images_to_process", 0)
            folders_being_processed = kwargs.get("folders_being_processed", [])
            if folders_being_processed:
                folder_names_str = ", ".join(
                    [os.path.basename(f) for f in folders_being_processed]
                )
            else:
                folder_names_str = "selected folder(s)"
            if total_images > 0:
                progress(
                    0,
                    desc=f"Processing {total_images} images from {folder_names_str}...",
                )
            else:
                progress(0, desc=f"No images to process in {folder_names_str}.")
        elif status == "batch_processed":
            current_batch = kwargs.get("current_batch_num", 0)
            total_batches = kwargs.get("total_batches", 0)
            images_in_batch = kwargs.get("images_in_batch", 0)
            cumulative_processed = kwargs.get("cumulative_processed_this_run", 0)
            total_images_to_process = kwargs.get("total_images_to_process", 1)
            batch_duration = kwargs.get("batch_duration_seconds")

            prog_fraction = (
                cumulative_processed / total_images_to_process
                if total_images_to_process > 0
                else 0
            )
            duration_part = (
                f" in {batch_duration:.2f}s" if batch_duration is not None else ""
            )
            desc_str = (
                f"Batch {current_batch}/{total_batches} "
                f"({images_in_batch} images{duration_part}). "
                f"Total: {cumulative_processed}/{total_images_to_process}"
            )
            progress(prog_fraction, desc=desc_str)
        elif status == "all_batches_done":
            total_added = kwargs.get("total_successfully_added", 0)
            cancelled = kwargs.get("cancelled", False)
            if cancelled:
                progress(1, desc=f"Cancelled after processing {total_added} images.")
            else:
                progress(1, desc=f"Successfully processed {total_added} images.")

    return callback


def handle_cancel_indexing():
    _cancel_indexing_event.set()
    return gr.Button(value="Cancelling...", interactive=False)


def handle_update_sync_button_click(
    current_model_path: str,
    current_db_path: str,
    active_model_state_val,
    active_processor_state_val,
    active_chroma_client_state_val,
    batch_size_ui: int,
    progress=gr.Progress(track_tqdm=True),
    cancel_event: threading.Event | None = None,
):
    if not current_model_path or not current_db_path:
        gr.Warning("No active model or DB path. Please select a model first.")
        return
    if (
        not active_model_state_val
        or not active_processor_state_val
        or not active_chroma_client_state_val
    ):
        gr.Warning(
            "Model components (model, processor, or DB client) not loaded. Please re-select a model."
        )
        return

    progress(0, desc="Starting DB update...")

    try:
        added, removed, skipped, cancelled = db_update_indexed_folders(
            db_path_str=current_db_path,
            collection_obj=active_chroma_client_state_val.get_collection("images"),
            model_obj=active_model_state_val,
            processor_obj=active_processor_state_val,
            device=device,
            batch_size=batch_size_ui,
            progress_callback=make_index_progress_callback(progress),
            cancel_event=cancel_event,
        )
        skipped_part = f", {skipped} skipped" if skipped else ""
        if cancelled:
            gr.Info(
                f"Sync cancelled: {added} added or updated, {removed} removed{skipped_part}."
            )
            progress(1, desc="DB update cancelled.")
        elif added or removed or skipped:
            gr.Info(
                f"Sync complete: {added} added or updated, {removed} removed{skipped_part}."
            )
            progress(1, desc="DB updated.")
        else:
            gr.Info("Sync complete: database is already up to date.")
            progress(1, desc="DB updated.")

    except Exception as e:
        print(f"Error updating DB directly: {e}")
        gr.Warning(
            f"An unexpected error occurred while trying to update DB '{current_db_path}': {e}",
            title="Error",
        )
        progress(1, desc="Error.")


def handle_add_folder_button_click(
    new_folder_to_add: str,
    current_model_path: str,
    current_db_path: str,
    active_model_state_val,
    active_processor_state_val,
    active_chroma_client_state_val,
    batch_size_ui: int,
    progress=gr.Progress(),
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], str]:
    new_folder_stripped = normalize_folder_input(new_folder_to_add)

    if not new_folder_stripped:
        gr.Warning("Folder path cannot be empty.")
        return read_indexed_folders(current_db_path), new_folder_to_add or ""

    if not current_model_path or not current_db_path:
        gr.Warning("No active model or DB path. Please select a model first.")
        return read_indexed_folders(current_db_path), new_folder_to_add or ""

    if (
        not active_model_state_val
        or not active_processor_state_val
        or not active_chroma_client_state_val
    ):
        gr.Warning(
            "Model components (model, processor, or DB client) not loaded. Please re-select a model."
        )
        return read_indexed_folders(current_db_path), new_folder_to_add or ""

    if not os.path.isdir(new_folder_stripped):
        print(f"Folder not found on disk: {os.path.abspath(new_folder_stripped)}")
        gr.Warning(f"Folder not found: {new_folder_stripped}")
        return read_indexed_folders(current_db_path), new_folder_to_add or ""

    index_progress = make_index_progress_callback(progress)
    folder_name = os.path.basename(new_folder_stripped) or new_folder_stripped

    def update_gradio_progress(status, **kwargs):
        if status == "add_folder_completed":
            duration = kwargs.get("duration_seconds", 0)
            added = kwargs.get("total_successfully_added", 0)
            skipped = kwargs.get("total_skipped", 0)
            cancelled = kwargs.get("cancelled", False)
            skipped_part = f", {skipped} skipped" if skipped else ""
            if cancelled:
                gr.Info(
                    f"Indexing '{folder_name}' cancelled after {duration:.2f}s "
                    f"({added} added/updated{skipped_part})."
                )
                progress(1, desc="Add folder cancelled.")
            else:
                gr.Info(
                    f"Folder '{folder_name}' processed in {duration:.2f}s "
                    f"({added} added/updated{skipped_part})."
                )
                progress(1, desc=f"Add folder completed in {duration:.2f}s.")
        else:
            index_progress(status, **kwargs)

    succeeded = False
    try:
        db_add_folders(
            folders_to_process=[new_folder_stripped],
            db_path_str=current_db_path,
            collection_obj=active_chroma_client_state_val.get_collection("images"),
            model_obj=active_model_state_val,
            processor_obj=active_processor_state_val,
            device=device,
            batch_size=batch_size_ui,
            progress_callback=update_gradio_progress,
            cancel_event=cancel_event,
        )
        succeeded = True
    except Exception as e:
        print(f"Error adding folder: {e}")
        gr.Warning(
            f"Failed to add folder '{folder_name}': {e}",
            title="Error",
        )
        progress(1, desc="Error adding folder.")

    current_indexed_folders = read_indexed_folders(current_db_path)
    return current_indexed_folders, ("" if succeeded else new_folder_to_add or "")


def handle_delete_folder_button_click(
    folder_to_delete: str,
    current_db_path: str,
    active_chroma_client_state_val,
    progress=gr.Progress(track_tqdm=True),
) -> list[str]:
    folder_to_delete_stripped = folder_to_delete.strip() if folder_to_delete else ""

    if not folder_to_delete_stripped:
        gr.Warning("No folder selected. Choose an indexed folder to delete.")
        return read_indexed_folders(current_db_path)

    if not current_db_path:
        gr.Warning("No active model or DB path. Please select a model first.")
        return read_indexed_folders(current_db_path)

    if not active_chroma_client_state_val:
        gr.Warning("ChromaDB client not loaded. Please re-select a model.")
        return read_indexed_folders(current_db_path)

    progress(0, desc="Deleting folder from DB...")

    try:
        action_taken = db_delete_folder(
            folder_to_delete_str=folder_to_delete_stripped,
            db_path_str=current_db_path,
            collection_obj=active_chroma_client_state_val.get_collection("images"),
        )
        if action_taken:
            gr.Info(
                f"Folder deleted successfully: {os.path.basename(folder_to_delete_stripped)}"
            )
        else:
            gr.Warning(
                f"Folder not found: {os.path.basename(folder_to_delete_stripped)}"
            )
        progress(1, desc="Delete folder completed.")

    except Exception as e:
        print(f"Error deleting folder: {e}")
        gr.Warning(
            f"Failed to delete folder '{os.path.basename(folder_to_delete_stripped)}': {e}",
            title="Error",
        )
        progress(1, desc="Error.")

    return read_indexed_folders(current_db_path)


def handle_compact_db_button_click(
    current_db_path: str | None,
    active_chroma_client_state_val,
    progress=gr.Progress(),
):
    if not current_db_path:
        gr.Warning("No active model or DB path. Please select a model first.")
        return active_chroma_client_state_val

    progress(0, desc="Compacting database...")

    def _on_progress(done: int, total: int):
        if total > 0:
            progress(
                min(0.9, done / total * 0.9),
                desc=f"Rebuilding index ({done:,}/{total:,})...",
            )

    try:
        new_client, result = compact_db(
            current_db_path,
            client=active_chroma_client_state_val,
            progress_callback=_on_progress,
        )
        progress(1, desc="Compaction completed.")
        before_str = format_bytes(result.before_bytes)
        after_str = format_bytes(result.after_bytes)
        if result.saved_bytes > 0:
            msg = f"Compacted database: {before_str} → {after_str} (saved {format_bytes(result.saved_bytes)})."
        else:
            msg = f"Database is already compact ({after_str})."
        if result.dropped_orphans:
            msg += f" Removed {result.dropped_orphans:,} orphaned entries."
        gr.Info(msg)
        return new_client
    except Exception as e:
        print(f"Error compacting database: {e}")
        gr.Warning(f"Failed to compact database: {e}", title="Error")
        progress(1, desc="Error.")
        if getattr(active_chroma_client_state_val, "_closed", False):
            with contextlib.suppress(Exception):
                return chromadb.PersistentClient(path=current_db_path)
        return active_chroma_client_state_val


def render_index_summary(db_path: str | None):
    counts, total = IndexStore(db_path).folder_item_counts() if db_path else ([], 0)
    size = db_size_bytes(db_path) if db_path else 0
    rows = "".join(
        f"<div class='index-row'><span class='index-path'>{html.escape(folder)}</span>"
        f"<span class='index-count'>{count:,}</span></div>"
        for folder, count in counts
    )
    summary_info = (
        f"{total:,} items total · {format_bytes(size)}"
        if size > 0
        else f"{total:,} items total"
    )
    # Mirrors the title / info / input structure of the neighbouring Gradio inputs.
    return (
        "<span class='index-title'>Indexed Folders</span>"
        f"<div class='index-info'>{summary_info}</div>"
        f"<div class='index-list'>{rows}</div>"
    )


# Lets the Remove Folder dropdown be reset; handlers treat "" as no selection.
NO_FOLDER_CHOICE = ("None", "")


def folder_dropdown_with_all(indexed_folders: list[str]):
    folders = list(indexed_folders or [])
    if not folders:
        return gr.Dropdown(choices=[], value=None)
    return gr.Dropdown(choices=["All", *folders], value="All")


def search_status_update(status: str):
    return gr.Markdown(value=status, visible=bool(status))


def clear_search_and_gallery():
    """Clears search inputs, gallery, duplicate state, and hides duplicate inspector."""
    return (
        "",
        None,
        [],
        [],
        search_status_update(""),
        [],
        [],
        gr.Tabs(selected="tab_search", elem_classes=["hide-tabs-nav"]),
        *render_duplicate_pair_view([], 0, []),
    )


def get_allowed_gallery_paths() -> list[str]:
    """Returns paths Gradio may serve; broad access remains the default."""
    configured_paths = os.environ.get("LOCALLENS_ALLOWED_PATHS")
    if configured_paths:
        return [path for path in configured_paths.split(os.pathsep) if path]

    paths = ["/"]
    if os.name == "nt":
        paths = [f"{chr(d)}:\\" for d in range(ord("A"), ord("Z") + 1)]
    return paths


def handle_gallery_select(evt: gr.SelectData):
    """Remembers the selected result's path for the gallery action buttons."""
    value = evt.value if isinstance(evt.value, dict) else {}
    media = value.get("image") or value.get("video") or {}
    path = media.get("path") if isinstance(media, dict) else None
    return path, gr.Row(visible=bool(path))


def handle_reveal(path: str | None):
    if not path or not reveal_in_file_manager(path):
        gr.Warning("Could not show the file in the file manager.")


def handle_reveal_duplicate(side: int, current_idx: int, pairs: list):
    """Reveals image A (side 1) or B (side 2) of the current duplicate pair."""
    if pairs and 0 <= current_idx < len(pairs):
        handle_reveal(pairs[current_idx][side])


def load_similar_query_image(path: str | None):
    """Decodes the selected image (or first frame of a video) as an image search query."""
    if not path or not os.path.exists(path):
        gr.Warning("Selected file is no longer available on disk.")
        return None, None
    try:
        frames = decode_frames(path)
        if not frames:
            gr.Warning("Could not decode the selected file.")
            return None, None
        return "", frames[0]
    except Exception as e:
        print(f"Error loading query image '{path}': {e}")
        gr.Warning(f"Could not load selected file for similarity search: {e}")
        return None, None


def handle_trash_search_result(
    selected_path: str | None,
    gallery_images: list,
    current_db_path: str,
    chroma_client,
):
    """Moves the selected search result to the Recycle Bin and removes it from the gallery."""
    if not selected_path:
        gr.Warning("No result selected.")
        return (
            gallery_images,
            gallery_images,
            gr.skip(),
            None,
            gr.Row(visible=False),
        )

    collection = None
    if chroma_client:
        try:
            collection = chroma_client.get_collection("images")
        except Exception as e:
            print(f"Error accessing collection: {e}")

    if not trash_and_delete_indexed_media(selected_path, current_db_path, collection):
        gr.Warning(
            f"Could not trash '{selected_path}'. File may be locked or permission denied."
        )
        return (
            gallery_images,
            gallery_images,
            gr.skip(),
            selected_path,
            gr.Row(visible=True),
        )

    updated = filter_gallery_items(gallery_images, selected_path)
    noun = "result" if len(updated) == 1 else "results"
    status_text = f"{len(updated):,} {noun} remaining" if updated else ""
    return (
        updated,
        updated,
        search_status_update(status_text),
        None,
        gr.Row(visible=False),
    )


CSS_PATH = Path(__file__).with_name("style.css")
APP_ICON_PATH = Path(__file__).with_name("assets") / "icon.png"
FAVICON_PATH = APP_ICON_PATH.with_name("icon-192.png")


def get_app_header_html() -> str:
    # Embed a small copy so the page doesn't pull the full 1024px logo for a 42px header icon.
    buf = io.BytesIO()
    Image.open(APP_ICON_PATH).resize((128, 128), Image.Resampling.LANCZOS).save(
        buf, format="PNG"
    )
    data_uri = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    return (
        f'<div class="locallens-header"><img src="{data_uri}" alt="LocalLens Icon" class="locallens-logo" />'
        '<h1 class="locallens-title">LocalLens</h1></div>'
    )


js_credits = """
function() {
    const footer = document.querySelector('footer');
    if (footer) {
        // Check if credits already exist
        if (footer.parentNode.querySelector('.locallens-credits')) {
            return;
        }
        const newContent = document.createElement('div');
        newContent.className = 'locallens-credits'; // Add a class for identification
        newContent.innerHTML = 'made by <a href="https://github.com/meangrinch">grinnch</a> with ❤️'; // credits

        newContent.style.textAlign = 'center';
        newContent.style.paddingTop = '50px';
        newContent.style.color = 'lightgray';

        // Style the hyperlink
        const link = newContent.querySelector('a');
        if (link) {
            link.style.color = 'gray';
            link.style.textDecoration = 'underline';
        }

        footer.parentNode.insertBefore(newContent, footer);
    }
}
"""

if __name__ == "__main__":
    # Serve indexed media in place rather than copying every result into Gradio's
    # cache; this also keeps gallery paths pointing at the original files.
    gr.set_static_paths(get_allowed_gallery_paths())
    with gr.Blocks(title="LocalLens") as app:
        gr.HTML(get_app_header_html(), padding=False)

        active_model_path_state = gr.State(DEFAULT_MODEL_PATH)
        active_db_path_state = gr.State(None)

        model_state = gr.State(None)
        processor_state = gr.State(None)
        logit_scale_state = gr.State(None)
        logit_bias_state = gr.State(None)
        chroma_client_state = gr.State(None)

        duplicate_pairs_state = gr.State([])
        selected_result_path_state = gr.State(None)
        search_gallery_state = gr.State([])
        duplicate_gallery_state = gr.State([])
        duplicate_pair_idx_state = gr.State(0)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Search Query")
                query_textbox = gr.Textbox(
                    label="Query",
                    placeholder="Search here...",
                    show_label=False,
                )
                query_image_input = gr.Image(
                    type="pil",
                    label="Image Search (Optional)",
                    show_label=True,
                    elem_id="query_image",
                )
                with gr.Row():
                    search_button = gr.Button("Search", variant="primary", min_width=50)
                    feeling_lucky_button = gr.Button(
                        "I'm Feeling Lucky", variant="primary", min_width=50
                    )
                with gr.Row():
                    clear_button = gr.Button("Clear", min_width=50)

                gr.Markdown("### Model & Database")
                model_dropdown = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value=None,
                    label="Select Model",
                    allow_custom_value=True,
                )
                soft_tokens_dropdown = gr.Dropdown(
                    choices=SOFT_TOKEN_CHOICES,
                    value=DEFAULT_SOFT_TOKENS,
                    visible=False,
                    label="Image Detail (soft tokens)",
                    info="Higher values see finer detail but index slower. Each value keeps its own index.",
                )
                with gr.Accordion("Database Management", open=False):
                    active_folder_dropdown = gr.Dropdown(
                        label="Folder to Search",
                        choices=["All"],
                        value="All",
                        info="Search one indexed folder, or all of them.",
                    )
                    indexed_folders_state = gr.State([])
                    index_summary = gr.HTML(container=True)
                    update_db_button = gr.Button(
                        "Update/Sync Full DB", variant="primary"
                    )
                    cancel_indexing_btn = gr.Button(
                        "Cancel Indexing", variant="stop", visible=False, min_width=50
                    )

                    new_folder_textbox = gr.Textbox(
                        label="Add Folder",
                        placeholder="/path/to/your/images",
                    )
                    with gr.Row():
                        add_folder_button = gr.Button("Add Folder", min_width=50)
                        browse_folder_button = gr.Button("Browse", min_width=50)

                    delete_folder_dropdown = gr.Dropdown(
                        label="Remove Folder",
                        choices=[NO_FOLDER_CHOICE],
                        value="",
                        info="Remove a folder from the index. Files on disk are untouched.",
                    )
                    delete_folder_button = gr.Button(
                        "Remove Folder", variant="stop", min_width=50
                    )
                    compact_db_button = gr.Button("Compact DB", min_width=50)

                gr.Markdown("### Find Duplicates")
                with gr.Accordion("Find Duplicates", open=False):
                    duplicate_folder_dropdown = gr.Dropdown(
                        label="Folder to Scan",
                        choices=["All"],
                        value="All",
                        info="Scan one indexed folder, or all of them.",
                    )
                    duplicate_threshold_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=FALLBACK_DUPLICATE_THRESHOLD,
                        label="Similarity Threshold",
                        info="Minimum similarity for a pair to count as duplicates. Higher = fewer, closer pairs.",
                    )
                    show_dismissed_checkbox = gr.Checkbox(
                        label="Show Pairs Marked Not Duplicates",
                        value=False,
                        info="Include dismissed pairs in the next scan so they can be restored.",
                    )
                    find_duplicates_button = gr.Button(
                        "Find Duplicates", variant="primary"
                    )

                gr.Markdown("### Advanced Parameters")
                with gr.Accordion("Advanced Parameters", open=False):
                    initial_n_results_slider = gr.Slider(
                        minimum=1,
                        maximum=500,
                        step=1,
                        value=INITIAL_N_RESULTS,
                        label="Max Results",
                        info="Fetches this many nearest matches, then filters them by the thresholds.",
                    )
                    siglip_thresh_slider = text_threshold_slider(
                        FALLBACK_SIGLIP_THRESHOLD, visible=False
                    )
                    image_only_cosine_thresh_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=FALLBACK_IMAGE_ONLY_THRESHOLD,
                        label="Image Search Threshold",
                        info="Minimum similarity for image-only search. Higher = fewer, closer matches.",
                    )
                    combined_cosine_thresh_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=FALLBACK_COMBINED_THRESHOLD,
                        label="Combined Search Threshold",
                        info="Minimum weighted average of image and text similarity. Higher = fewer, closer matches.",
                    )
                    combined_image_weight_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                        value=DEFAULT_COMBINED_IMAGE_WEIGHT,
                        label="Combined Image Weight",
                        info="Balance between image (1.0) and text (0.0) in combined search. Default 0.65 favors the image.",
                    )
                    batch_size_slider = gr.Slider(
                        minimum=4,
                        maximum=256,
                        step=4,
                        value=DEFAULT_BATCH_SIZE,
                        label="Batch Size",
                        info="Images embedded per batch while indexing. Reset to fit GPU memory when a model loads.",
                    )
                    live_search_checkbox = gr.Checkbox(
                        value=False,
                        label="Live Search",
                        info="Update results while typing a text query (no image input).",
                    )
                    show_scores_checkbox = gr.Checkbox(
                        value=False,
                        label="Show Scores",
                        info="Add each result's score to its caption, for tuning the thresholds.",
                    )
                    verbose_checkbox = gr.Checkbox(
                        value=False,
                        label="Verbose Logging",
                        info="Print per-result scores and similarity details to the console.",
                    )

            with (
                gr.Column(scale=3),
                gr.Tabs(
                    selected="tab_search",
                    elem_id="main_tabs",
                    elem_classes=["hide-tabs-nav"],
                ) as main_tabs,
            ):
                with gr.Tab("Search Results", id="tab_search"):
                    search_status_md = gr.Markdown(
                        "", elem_id="search_status", visible=False
                    )
                    results_gallery = gr.Gallery(
                        label="Search Results",
                        columns=3,
                        fit_columns=False,
                        show_label=False,
                        elem_id="gallery",
                        interactive=False,
                    )
                    with gr.Row(
                        visible=False, elem_classes=["gallery-actions-row"]
                    ) as gallery_actions_row:
                        reveal_result_btn = gr.Button("Show in Folder", min_width=50)
                        find_similar_btn = gr.Button("Find Similar", min_width=50)
                        trash_result_btn = gr.Button(
                            "Move to Recycle Bin", variant="stop", min_width=50
                        )

                with (
                    gr.Tab(
                        "Duplicate Inspector", id="tab_duplicates"
                    ) as duplicates_tab,
                    gr.Column(visible=False) as duplicate_inspector_group,
                ):
                    with gr.Row(elem_classes=["dup-nav-row"]):
                        prev_pair_btn = gr.Button("Previous Pair", min_width=50)
                        with gr.Column(elem_classes=["dup-pair-center"]):
                            pair_status_markdown = gr.Markdown(
                                "Pair 0 of 0", elem_id="dup_status"
                            )
                            dismiss_pair_btn = gr.Button(
                                "Not Duplicates",
                                size="sm",
                                min_width=50,
                                elem_id="dup_dismiss",
                            )
                        next_pair_btn = gr.Button("Next Pair", min_width=50)

                    with gr.Row():
                        with gr.Column():
                            with gr.Group():
                                img_a_preview = gr.Image(
                                    label="Image A",
                                    interactive=False,
                                    type="filepath",
                                    show_label=True,
                                    elem_classes=["dup-preview"],
                                )
                                vid_a_preview = gr.Video(
                                    label="Video A",
                                    interactive=False,
                                    visible=False,
                                    elem_classes=["dup-preview"],
                                )
                                img_a_info_html = gr.HTML(
                                    padding=False,
                                    elem_classes=["dup-info-html"],
                                )
                            reveal_a_btn = gr.Button("Show in Folder", min_width=50)
                            trash_a_btn = gr.Button(
                                "Move to Recycle Bin",
                                variant="stop",
                                min_width=50,
                            )
                        with gr.Column():
                            with gr.Group():
                                img_b_preview = gr.Image(
                                    label="Image B",
                                    interactive=False,
                                    type="filepath",
                                    show_label=True,
                                    elem_classes=["dup-preview"],
                                )
                                vid_b_preview = gr.Video(
                                    label="Video B",
                                    interactive=False,
                                    visible=False,
                                    elem_classes=["dup-preview"],
                                )
                                img_b_info_html = gr.HTML(
                                    padding=False,
                                    elem_classes=["dup-info-html"],
                                )
                            reveal_b_btn = gr.Button("Show in Folder", min_width=50)
                            trash_b_btn = gr.Button(
                                "Move to Recycle Bin",
                                variant="stop",
                                min_width=50,
                            )

        inspector_outputs = [
            duplicate_inspector_group,
            duplicate_pair_idx_state,
            pair_status_markdown,
            img_a_preview,
            img_a_info_html,
            img_b_preview,
            img_b_info_html,
            trash_a_btn,
            trash_b_btn,
            prev_pair_btn,
            next_pair_btn,
            vid_a_preview,
            vid_b_preview,
            dismiss_pair_btn,
        ]
        inspector_and_gallery_outputs = [
            results_gallery,
            duplicate_pairs_state,
            main_tabs,
            *inspector_outputs,
        ]
        duplicate_view_reset_outputs = [
            duplicate_pairs_state,
            main_tabs,
            *inspector_outputs,
        ]

        def reset_duplicate_view():
            return (
                [],
                gr.Tabs(selected="tab_search", elem_classes=["hide-tabs-nav"]),
                *render_duplicate_pair_view([], 0, []),
            )

        def reset_results_and_duplicates():
            return (
                *empty_duplicate_results(),
                [],
                search_status_update(""),
                [],
            )

        load_outputs = [
            active_model_path_state,
            active_db_path_state,
            model_state,
            processor_state,
            logit_scale_state,
            logit_bias_state,
            chroma_client_state,
            indexed_folders_state,
            siglip_thresh_slider,
            combined_cosine_thresh_slider,
            image_only_cosine_thresh_slider,
            model_dropdown,
            batch_size_slider,
            duplicate_threshold_slider,
            soft_tokens_dropdown,
        ]

        def update_all_folder_dropdowns(indexed_folders: list[str]):
            folders = list(indexed_folders or [])
            active_update = folder_dropdown_with_all(folders)
            dup_update = folder_dropdown_with_all(folders)
            delete_update = gr.Dropdown(
                choices=[NO_FOLDER_CHOICE, *folders],
                value="",
            )
            return active_update, dup_update, delete_update

        folder_dropdowns = [
            active_folder_dropdown,
            duplicate_folder_dropdown,
            delete_folder_dropdown,
        ]

        refresh_index_summary = {
            "fn": render_index_summary,
            "inputs": [active_db_path_state],
            "outputs": [index_summary],
        }

        reset_after_switch_outputs = [
            *inspector_and_gallery_outputs,
            search_gallery_state,
            search_status_md,
            duplicate_gallery_state,
        ]

        app.load(
            fn=load_and_switch_model_db,
            inputs=[active_model_path_state, soft_tokens_dropdown],
            outputs=load_outputs,
            show_progress="full",
        ).then(
            fn=update_all_folder_dropdowns,
            inputs=[indexed_folders_state],
            outputs=folder_dropdowns,
        ).then(
            fn=reset_results_and_duplicates,
            inputs=[],
            outputs=reset_after_switch_outputs,
        ).then(**refresh_index_summary)

        # .change, not .input: Gradio fires .input on every dropdown blur, changed or not.
        for switch_event in (model_dropdown.change, soft_tokens_dropdown.change):
            switch_event(
                fn=load_and_switch_model_db,
                inputs=[model_dropdown, soft_tokens_dropdown, chroma_client_state],
                outputs=load_outputs,
                show_progress="full",
            ).then(
                fn=update_all_folder_dropdowns,
                inputs=[indexed_folders_state],
                outputs=folder_dropdowns,
            ).then(
                fn=reset_results_and_duplicates,
                inputs=[],
                outputs=reset_after_switch_outputs,
            ).then(**refresh_index_summary)

        def run_update_sync_ui(
            current_model_path,
            current_db_path,
            active_model,
            active_processor,
            active_chroma_client,
            batch_size_ui,
            progress=gr.Progress(track_tqdm=True),
        ):
            _cancel_indexing_event.clear()
            yield gr.Button(value="Cancel Indexing", visible=True, interactive=True)
            handle_update_sync_button_click(
                current_model_path,
                current_db_path,
                active_model,
                active_processor,
                active_chroma_client,
                batch_size_ui,
                progress=progress,
                cancel_event=_cancel_indexing_event,
            )
            yield gr.Button(value="Cancel Indexing", visible=False, interactive=True)

        update_db_button.click(
            fn=run_update_sync_ui,
            inputs=[
                active_model_path_state,
                active_db_path_state,
                model_state,
                processor_state,
                chroma_client_state,
                batch_size_slider,
            ],
            outputs=[cancel_indexing_btn],
            show_progress="full",
            show_progress_on=[index_summary],
        ).then(**refresh_index_summary)

        cancel_indexing_btn.click(
            fn=handle_cancel_indexing,
            inputs=[],
            outputs=[cancel_indexing_btn],
            concurrency_limit=None,
        )

        def run_add_folder_ui(
            new_folder_to_add,
            current_model_path,
            current_db_path,
            active_model,
            active_processor,
            active_chroma_client,
            batch_size_ui,
            progress=gr.Progress(),
        ):
            _cancel_indexing_event.clear()
            yield (
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.Button(value="Cancel Indexing", visible=True, interactive=True),
            )
            indexed_folders_result, textbox_value = handle_add_folder_button_click(
                new_folder_to_add,
                current_model_path,
                current_db_path,
                active_model,
                active_processor,
                active_chroma_client,
                batch_size_ui,
                progress=progress,
                cancel_event=_cancel_indexing_event,
            )
            yield (
                indexed_folders_result,
                *update_all_folder_dropdowns(indexed_folders_result),
                textbox_value,
                gr.Button(value="Cancel Indexing", visible=False, interactive=True),
            )

        def handle_delete_folder_with_dropdown_update(*args):
            indexed_folders_result = handle_delete_folder_button_click(*args)
            return indexed_folders_result, *update_all_folder_dropdowns(
                indexed_folders_result
            )

        browse_folder_button.click(
            fn=browse_for_folder,
            inputs=[],
            outputs=[new_folder_textbox],
        )

        gr.on(
            [add_folder_button.click, new_folder_textbox.submit],
            fn=run_add_folder_ui,
            inputs=[
                new_folder_textbox,
                active_model_path_state,
                active_db_path_state,
                model_state,
                processor_state,
                chroma_client_state,
                batch_size_slider,
            ],
            outputs=[
                indexed_folders_state,
                *folder_dropdowns,
                new_folder_textbox,
                cancel_indexing_btn,
            ],
            show_progress="full",
        ).then(**refresh_index_summary)

        delete_folder_button.click(
            fn=handle_delete_folder_with_dropdown_update,
            inputs=[delete_folder_dropdown, active_db_path_state, chroma_client_state],
            outputs=[indexed_folders_state, *folder_dropdowns],
            show_progress="full",
        ).then(**refresh_index_summary)

        compact_db_button.click(
            fn=handle_compact_db_button_click,
            inputs=[active_db_path_state, chroma_client_state],
            outputs=[chroma_client_state],
            show_progress="full",
            show_progress_on=[index_summary],
        ).then(**refresh_index_summary)

        def run_find_duplicates_ui(*args, progress=gr.Progress(track_tqdm=True)):
            result = with_duplicate_gallery(handle_find_duplicates)(
                *args, progress=progress
            )
            gallery = result[0]
            pairs = result[1]
            status = (
                f"{len(pairs):,} duplicate {'pair' if len(pairs) == 1 else 'pairs'} found"
                if pairs
                else "No duplicate pairs found."
            )
            return (*result, gallery, search_status_update(status))

        find_duplicates_button.click(
            fn=run_find_duplicates_ui,
            inputs=[
                duplicate_folder_dropdown,
                duplicate_threshold_slider,
                active_model_path_state,
                active_db_path_state,
                model_state,
                processor_state,
                chroma_client_state,
                batch_size_slider,
                verbose_checkbox,
                initial_n_results_slider,
                indexed_folders_state,
                show_dismissed_checkbox,
            ],
            outputs=[
                *inspector_and_gallery_outputs,
                duplicate_gallery_state,
                search_gallery_state,
                search_status_md,
            ],
            show_progress="full",
        ).then(**refresh_index_summary)

        trash_inputs = [
            duplicate_pair_idx_state,
            duplicate_pairs_state,
            duplicate_gallery_state,
            active_db_path_state,
            chroma_client_state,
            indexed_folders_state,
        ]

        trash_a_btn.click(
            fn=with_duplicate_gallery(
                lambda idx, pairs, gal, db, client, folders: handle_trash_duplicate(
                    "left", idx, pairs, gal, db, client, folders
                )
            ),
            inputs=trash_inputs,
            outputs=[*inspector_and_gallery_outputs, duplicate_gallery_state],
        ).then(**refresh_index_summary)

        trash_b_btn.click(
            fn=with_duplicate_gallery(
                lambda idx, pairs, gal, db, client, folders: handle_trash_duplicate(
                    "right", idx, pairs, gal, db, client, folders
                )
            ),
            inputs=trash_inputs,
            outputs=[*inspector_and_gallery_outputs, duplicate_gallery_state],
        ).then(**refresh_index_summary)

        dismiss_pair_btn.click(
            fn=with_duplicate_gallery(handle_toggle_dismissed),
            inputs=[
                duplicate_pair_idx_state,
                duplicate_pairs_state,
                duplicate_gallery_state,
                indexed_folders_state,
                show_dismissed_checkbox,
                initial_n_results_slider,
            ],
            outputs=[*inspector_and_gallery_outputs, duplicate_gallery_state],
        )

        results_gallery.select(
            fn=handle_gallery_select,
            inputs=None,
            outputs=[selected_result_path_state, gallery_actions_row],
        )
        # Forget the selection once its preview is gone, so actions can't target a stale file.
        gr.on(
            [results_gallery.change, results_gallery.preview_close],
            fn=lambda: (None, gr.Row(visible=False)),
            inputs=None,
            outputs=[selected_result_path_state, gallery_actions_row],
        )
        reveal_result_btn.click(
            fn=handle_reveal, inputs=[selected_result_path_state], outputs=None
        )
        trash_result_btn.click(
            fn=handle_trash_search_result,
            inputs=[
                selected_result_path_state,
                search_gallery_state,
                active_db_path_state,
                chroma_client_state,
            ],
            outputs=[
                results_gallery,
                search_gallery_state,
                search_status_md,
                selected_result_path_state,
                gallery_actions_row,
            ],
        ).then(**refresh_index_summary)

        reveal_a_btn.click(
            fn=lambda idx, pairs: handle_reveal_duplicate(1, idx, pairs),
            inputs=[duplicate_pair_idx_state, duplicate_pairs_state],
            outputs=None,
        )
        reveal_b_btn.click(
            fn=lambda idx, pairs: handle_reveal_duplicate(2, idx, pairs),
            inputs=[duplicate_pair_idx_state, duplicate_pairs_state],
            outputs=None,
        )

        nav_inputs = [
            duplicate_pair_idx_state,
            duplicate_pairs_state,
            indexed_folders_state,
        ]

        # Gradio drops visibility updates sent while this tab is unmounted (results
        # arrive with the Search tab selected), so re-render the pair on open.
        duplicates_tab.select(
            fn=lambda idx, pairs, folders: handle_duplicate_nav(0, idx, pairs, folders),
            inputs=nav_inputs,
            outputs=inspector_outputs,
        )

        prev_pair_btn.click(
            fn=lambda idx, pairs, folders: handle_duplicate_nav(
                -1, idx, pairs, folders
            ),
            inputs=nav_inputs,
            outputs=inspector_outputs,
        )

        next_pair_btn.click(
            fn=lambda idx, pairs, folders: handle_duplicate_nav(1, idx, pairs, folders),
            inputs=nav_inputs,
            outputs=inspector_outputs,
        )

        search_inputs = [
            query_textbox,
            query_image_input,
            initial_n_results_slider,
            siglip_thresh_slider,
            image_only_cosine_thresh_slider,
            combined_cosine_thresh_slider,
            model_state,
            processor_state,
            logit_scale_state,
            logit_bias_state,
            chroma_client_state,
            active_db_path_state,
            verbose_checkbox,
            active_folder_dropdown,
            show_scores_checkbox,
            combined_image_weight_slider,
        ]
        search_outputs = [results_gallery, search_gallery_state, search_status_md]

        def run_search(*args):
            gallery, status = search(*args)
            return gallery, gallery, search_status_update(status)

        def run_random_search(*args):
            gallery, status = random_search(*args)
            return gallery, gallery, search_status_update(status)

        def handle_find_similar(selected_path, *rest_search_args):
            query_text, pil_img = load_similar_query_image(selected_path)
            if pil_img is None:
                return gr.skip()
            gallery, status = search(query_text, pil_img, *rest_search_args)
            return (
                query_text,
                pil_img,
                gallery,
                gallery,
                search_status_update(status),
                *reset_duplicate_view(),
            )

        find_similar_btn.click(
            fn=handle_find_similar,
            inputs=[selected_result_path_state, *search_inputs[2:]],
            outputs=[
                query_textbox,
                query_image_input,
                *search_outputs,
                *duplicate_view_reset_outputs,
            ],
        )

        query_textbox.submit(
            fn=reset_duplicate_view,
            inputs=[],
            outputs=duplicate_view_reset_outputs,
        ).then(
            fn=run_search,
            inputs=search_inputs,
            outputs=search_outputs,
        )

        search_button.click(
            fn=reset_duplicate_view,
            inputs=[],
            outputs=duplicate_view_reset_outputs,
        ).then(
            fn=run_search,
            inputs=search_inputs,
            outputs=search_outputs,
        )

        def live_search(live: bool, model, query: str, query_image_pil, *search_args):
            # Text only: an image query would re-run the vision encoder on every keystroke.
            # Without a model, stay quiet rather than warn per keystroke; Enter still warns.
            if not live or model is None or query_image_pil is not None:
                return gr.skip()
            if query.strip():
                results, status = search(query, None, *search_args)
            else:
                results, status = [], ""
            return (
                results,
                results,
                search_status_update(status),
                *reset_duplicate_view(),
            )

        # .change, not .input: Gradio's .input doesn't fire when characters are deleted.
        query_textbox.change(
            fn=live_search,
            inputs=[live_search_checkbox, model_state, *search_inputs],
            outputs=[*search_outputs, *duplicate_view_reset_outputs],
            # Runs one search at a time and queues only the newest keystroke behind it.
            trigger_mode="always_last",
            show_progress="hidden",
        )

        random_search_inputs = [
            initial_n_results_slider,
            chroma_client_state,
            active_db_path_state,
            active_folder_dropdown,
        ]
        feeling_lucky_button.click(
            fn=reset_duplicate_view,
            inputs=[],
            outputs=duplicate_view_reset_outputs,
        ).then(
            fn=run_random_search,
            inputs=random_search_inputs,
            outputs=search_outputs,
        )

        clear_button.click(
            fn=clear_search_and_gallery,
            inputs=[],
            outputs=[
                query_textbox,
                query_image_input,
                results_gallery,
                search_gallery_state,
                search_status_md,
                duplicate_pairs_state,
                duplicate_gallery_state,
                main_tabs,
                *inspector_outputs,
            ],
        )

    app.launch(
        inbrowser=True,
        allowed_paths=get_allowed_gallery_paths(),
        # Gradio 6's bundled Source Sans Pro SemiBold lacks most glyphs, so load it
        # from Google Fonts like Gradio 5 did; a bare Font stops Gradio declaring the local file.
        theme=gr.themes.Default(
            primary_hue="purple",
            font=[
                gr.themes.Font("Source Sans Pro"),
                "ui-sans-serif",
                "system-ui",
                "sans-serif",
            ],
        ),
        head='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600&display=swap">',
        js=js_credits,
        css_paths=str(CSS_PATH),
        favicon_path=str(FAVICON_PATH),
    )
