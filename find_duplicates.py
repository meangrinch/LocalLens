import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from index_store import (
    IndexStore,
    batched,
    build_media_record,
    canonical_path,
    kept_frame_rows,
    parse_chroma_id,
    path_key,
    scan_media_paths,
    write_media_embeddings,
)
from model_utils import (
    embed_prepared_batch,
    frame_distinct_threshold,
    prepare_image_batch,
)


def fetch_embeddings_from_db(
    collection, media_ids: list[str], batch_size: int = 1000
) -> dict:
    """Fetch each media's frame embeddings (rows ordered by frame) from ChromaDB."""
    frames: dict = {}
    for i in range(0, len(media_ids), batch_size):
        batch_ids = media_ids[i : i + batch_size]
        try:
            res = collection.get(
                where={"media_id": {"$in": batch_ids}},
                include=["embeddings"],
            )
        except Exception as e:
            print(f"Warning: DB get failed for batch starting at {i}: {e}")
            continue
        for chroma_id, emb in zip(res["ids"], res["embeddings"]):
            media_id, frame = parse_chroma_id(chroma_id)
            frames.setdefault(media_id, []).append(
                (frame, np.asarray(emb, dtype=np.float32))
            )
    return {
        media_id: np.stack([emb for _, emb in sorted(rows, key=lambda r: r[0])])
        for media_id, rows in frames.items()
    }


def _emit_progress(progress_callback, stage: str, **kwargs) -> None:
    if progress_callback:
        progress_callback(stage, **kwargs)


def compute_embeddings(
    image_paths: list[str],
    model,
    processor,
    device: torch.device | str,
    batch_size: int,
    progress_callback=None,
) -> tuple[np.ndarray, list[str]]:
    """Compute normalized embeddings in prefetched batches; returns one row and path per frame."""
    if not image_paths:
        return np.empty((0, 0), dtype=np.float32), []

    all_embeddings: list[np.ndarray] = []
    all_paths: list[str] = []
    batch_groups = list(batched(image_paths, batch_size))
    total = len(image_paths)
    completed = 0

    def _prepare(batch_paths):
        try:
            return prepare_image_batch(batch_paths, processor), None
        except Exception as e:
            return None, e

    with ThreadPoolExecutor(max_workers=1) as prepare_executor:
        prepare_future = prepare_executor.submit(_prepare, batch_groups[0])

        for batch_index, batch_paths in enumerate(batch_groups):
            prepared, prepare_error = prepare_future.result()
            if batch_index + 1 < len(batch_groups):
                prepare_future = prepare_executor.submit(
                    _prepare, batch_groups[batch_index + 1]
                )

            completed += len(batch_paths)
            if prepare_error is not None:
                print(
                    f"Error embedding batch starting at {batch_index * batch_size}: {prepare_error}"
                )
                _emit_progress(
                    progress_callback, "embedding", completed=completed, total=total
                )
                continue

            inputs, processed_paths = prepared
            if not processed_paths or inputs is None:
                _emit_progress(
                    progress_callback, "embedding", completed=completed, total=total
                )
                continue

            try:
                batch_embeds = embed_prepared_batch(
                    inputs, model, device, max_batch=batch_size
                )
            except Exception as e:
                print(
                    f"Error embedding batch starting at {batch_index * batch_size}: {e}"
                )
                _emit_progress(
                    progress_callback, "embedding", completed=completed, total=total
                )
                continue

            if batch_embeds.size > 0:
                all_embeddings.append(batch_embeds.astype(np.float32, copy=False))
                all_paths.extend(processed_paths)

            _emit_progress(
                progress_callback, "embedding", completed=completed, total=total
            )

    if not all_embeddings:
        return np.empty((0, 0), dtype=np.float32), []

    embeddings = np.vstack(all_embeddings)
    return embeddings.astype(np.float32, copy=False), all_paths


def find_similar_pairs(
    embeddings: np.ndarray,
    owners: list[str],
    threshold: float,
    block_size: int = 1024,
    device: torch.device | str = "cpu",
    col_block_size: int = 16384,
) -> list[tuple[float, str, str]]:
    """Find file pairs whose frames match with a containment score >= threshold.

    `embeddings` holds one L2-normalized row per frame and `owners` the file of each
    row. score = max(contain(A, B), contain(B, A)), where contain(A, B) is the mean
    over A's frames of their best cosine against B's frames: trimmed clips and frame
    grabs score high, a single shared frame does not, and two still images score
    their plain cosine. A mean of maxima never exceeds the best frame pair, so
    frame-level hits are a lossless candidate filter.
    """
    files = list(dict.fromkeys(owners))
    if len(files) < 2:
        return []
    file_index = {path: i for i, path in enumerate(files)}
    row_files = [file_index[owner] for owner in owners]
    rows_of: dict = {}
    for row, file_id in enumerate(row_files):
        rows_of.setdefault(file_id, []).append(row)

    # float32 (not half) because half precision is too coarse near thresholds like 0.97
    E = torch.from_numpy(np.ascontiguousarray(embeddings, dtype=np.float32)).to(device)
    row_file = torch.tensor(row_files, device=device)
    num_frames = E.shape[0]
    candidates = set()
    with torch.no_grad():
        for row_start in range(0, num_frames, block_size):
            row_end = min(row_start + block_size, num_frames)
            # Only columns at or after this block: the lower triangle is redundant. Tiling
            # them keeps each similarity block small however large the library is.
            for col_start in range(row_start, num_frames, col_block_size):
                col_end = min(col_start + col_block_size, num_frames)
                sim_block = E[row_start:row_end] @ E[col_start:col_end].T
                rows, cols = torch.nonzero(sim_block >= threshold, as_tuple=True)
                rows, cols = rows + row_start, cols + col_start
                upper = cols > rows
                file_a, file_b = row_file[rows[upper]], row_file[cols[upper]]
                cross = file_a != file_b
                pairs = torch.stack(
                    [torch.minimum(file_a, file_b), torch.maximum(file_a, file_b)],
                    dim=1,
                )[cross]
                candidates.update(map(tuple, pairs.unique(dim=0).tolist()))

    # Rescore on CPU: these matrices are at most N_FRAMES square, and a GPU sync per
    # pair is ~100x slower when many files share a frame (fades, title cards).
    # TODO: still quadratic in files sharing a frame; score candidates in padded
    # batches if libraries with thousands of such videos get slow.
    frames_np = E.cpu().numpy()
    frames_of = {f: frames_np[rows] for f, rows in rows_of.items()}
    results: list[tuple[float, str, str]] = []
    for a, b in candidates:
        sims = frames_of[a] @ frames_of[b].T
        score = float(max(sims.max(axis=1).mean(), sims.max(axis=0).mean()))
        if score >= threshold:
            results.append((score, files[a], files[b]))

    results.sort(key=lambda t: t[0], reverse=True)
    return results


def find_duplicates_in_folder(
    folder_path: str,
    threshold: float,
    batch_size: int,
    block_size: int,
    active_model,
    active_processor,
    active_chroma_client,
    db_path: str,
    device: torch.device | str,
    progress_callback=None,
) -> list[tuple[float, str, str]]:
    """Find duplicate pairs in a folder using the active model and ChromaDB."""
    return find_duplicates_in_folders(
        folder_paths=[folder_path],
        threshold=threshold,
        batch_size=batch_size,
        block_size=block_size,
        active_model=active_model,
        active_processor=active_processor,
        active_chroma_client=active_chroma_client,
        db_path=db_path,
        device=device,
        progress_callback=progress_callback,
    )


def find_duplicates_in_folders(
    folder_paths: list[str],
    threshold: float,
    batch_size: int,
    block_size: int,
    active_model,
    active_processor,
    active_chroma_client,
    db_path: str,
    device: torch.device | str,
    progress_callback=None,
) -> list[tuple[float, str, str]]:
    """Find duplicate pairs across one or more folders."""
    _emit_progress(progress_callback, "scanning")
    directories = [
        canonical_path(folder_path)
        for folder_path in folder_paths
        if folder_path and os.path.isdir(canonical_path(folder_path))
    ]
    directory_by_key = {path_key(directory): directory for directory in directories}
    directories = sorted(
        directory_by_key.values(),
        key=lambda item: (-len(path_key(item)), path_key(item)),
    )
    if not directories:
        return []

    try:
        collection = active_chroma_client.get_collection(name="images")
    except Exception as e:
        print(f"Warning: Could not get ChromaDB collection: {e}")
        return []

    store = IndexStore(db_path)
    records = []
    seen_paths = set()
    for directory in directories:
        store.upsert_folder(directory)
        for media_path in scan_media_paths(directory):
            record = build_media_record(media_path, directory)
            if record.path_key in seen_paths:
                continue
            seen_paths.add(record.path_key)
            records.append(record)

    if len(records) < 2:
        return []

    _emit_progress(progress_callback, "loading_embeddings", total=len(records))
    stale_ids = {r.media_id for r in store.records_needing_embedding(records)}
    fresh_ids = [r.media_id for r in records if r.media_id not in stale_ids]
    frames_by_id = fetch_embeddings_from_db(collection, fresh_ids, batch_size=1000)
    missing_records = [r for r in records if r.media_id not in frames_by_id]
    if missing_records:
        _emit_progress(
            progress_callback, "embedding", completed=0, total=len(missing_records)
        )
        miss_embeddings, miss_processed = compute_embeddings(
            image_paths=[record.path for record in missing_records],
            model=active_model,
            processor=active_processor,
            device=device,
            batch_size=batch_size,
            progress_callback=progress_callback,
        )
        if miss_embeddings.size > 0 and len(miss_processed) > 0:
            frame_threshold = frame_distinct_threshold(active_model)
            kept = kept_frame_rows(
                missing_records, miss_embeddings, miss_processed, frame_threshold
            )
            frames_by_id.update(
                {media_id: miss_embeddings[rows] for media_id, rows in kept.items()}
            )
            try:
                miss_records = write_media_embeddings(
                    collection,
                    missing_records,
                    miss_embeddings,
                    miss_processed,
                    frame_threshold,
                    kept,
                )
                store.upsert_media_records(miss_records)
            except Exception as e:
                print(f"Warning: failed to upsert embeddings: {e}")

    # One row per frame, in directory order for deterministic output.
    present = [r for r in records if r.media_id in frames_by_id]
    if len(present) < 2:
        return []
    embeddings = np.vstack([frames_by_id[r.media_id] for r in present])
    owners = [r.path for r in present for _ in frames_by_id[r.media_id]]

    print(f"Processing {len(present)} candidates from DB (Duplicates)")
    _emit_progress(progress_callback, "comparing", total=len(present))

    pairs = find_similar_pairs(
        embeddings,
        owners,
        threshold=threshold,
        block_size=block_size,
        device=device,
    )
    _emit_progress(progress_callback, "done", pairs=len(pairs))

    return pairs


def filter_resolved_pairs(pairs: list, trashed_path: str) -> list:
    """Filter out pairs containing a trashed file path."""
    target_key = path_key(trashed_path)
    return [
        p
        for p in pairs
        if path_key(p[1]) != target_key and path_key(p[2]) != target_key
    ]


def _extract_item_path(item) -> str:
    if not item:
        return ""
    if isinstance(item, (list, tuple)):
        return str(item[0]) if item else ""
    if isinstance(item, dict):
        img = item.get("image")
        if isinstance(img, dict):
            return str(img.get("path") or "")
        return str(img or item.get("name") or "")
    return getattr(item, "name", str(item))


def filter_gallery_items(gallery_items: list, trashed_path: str) -> list:
    """Filter out gallery items matching a trashed file path."""
    if not gallery_items:
        return []
    target_key = path_key(trashed_path)
    return [
        item
        for item in gallery_items
        if path_key(_extract_item_path(item)) != target_key
    ]
