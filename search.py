import os
import time

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F

from device import get_best_device
from index_store import (
    IndexStore,
    is_path_under_folder,
    parse_chroma_id,
    query_filter_for_folder,
)
from model_utils import (
    N_FRAMES,
    image_features,
    preprocess_images_cpu,
    text_features,
)

DEFAULT_COMBINED_IMAGE_WEIGHT = 0.65

device = get_best_device()


def filter_gallery_by_active_folder(gallery_images: list, active_folder: str) -> list:
    if not active_folder or active_folder == "All":
        return gallery_images
    return [
        (path, caption)
        for path, caption in gallery_images
        if is_path_under_folder(path, active_folder)
    ]


def unique_by_path(items: list[tuple]) -> list[tuple]:
    """Keeps the first (best-scoring) item per file path; videos match per frame."""
    seen = set()
    return [item for item in items if not (item[0] in seen or seen.add(item[0]))]


def query_files(collection, n_files: int, **query_kwargs) -> dict:
    """Single-embedding Chroma query returning the records of the n_files nearest files.

    Queries `n_files` records first so image-only libraries avoid an N_FRAMES over-fetch,
    and expands to `n_files * N_FRAMES` only when multi-frame duplicates truncate the page.
    """
    results = collection.query(n_results=n_files, **query_kwargs)
    ids = results["ids"][0]
    media_ids = [parse_chroma_id(cid)[0] for cid in ids]
    unique_ids = list(dict.fromkeys(media_ids))
    if len(unique_ids) < n_files and len(ids) >= n_files:
        results = collection.query(n_results=n_files * N_FRAMES, **query_kwargs)
        ids = results["ids"][0]
        media_ids = [parse_chroma_id(cid)[0] for cid in ids]
        unique_ids = list(dict.fromkeys(media_ids))
    nearest = set(unique_ids[:n_files])
    keep = [i for i, mid in enumerate(media_ids) if mid in nearest]
    return {
        key: [[results[key][0][i] for i in keep]]
        for key in ("ids", "documents", "embeddings", "metadatas", "distances")
        if results.get(key) is not None
    }


def caption_with_score(caption: str, score: float, show: bool) -> str:
    """Appends the score a search mode thresholds on, so captions match the sliders."""
    return f"{caption} · {score:.3f}" if show else caption


def _cosine_similarities(query_vec: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity between a 1D normalized query vector and 2D candidate embeddings."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix @ query_vec) / norms


def format_search_status(
    count: int, elapsed: float, mode: str, threshold: float | None = None
) -> str:
    if count > 0:
        noun = "result" if count == 1 else "results"
        return f"{count:,} {noun} in {elapsed:.2f}s"
    if mode == "text" and threshold is not None:
        return (
            f"No matches above threshold {threshold:.2f} — "
            "try lowering Text Search Threshold."
        )
    if mode == "image" and threshold is not None:
        return (
            f"No matches above threshold {threshold:.2f} — "
            "try lowering Image Search Threshold."
        )
    if mode == "combined" and threshold is not None:
        return (
            f"No matches above threshold {threshold:.2f} — "
            "try lowering Combined Search Threshold."
        )
    return "No indexed media found."


def search(
    query: str,
    query_image_pil,
    initial_n_results_ui: int,
    logit_thresh_ui: float,
    image_only_cosine_thresh_ui: float,
    combined_cosine_thresh_ui: float,
    current_model,
    current_processor,
    current_logit_scale_exp_val: float | None,
    current_logit_bias_val: float | None,
    current_chroma_client,
    current_db_path: str,
    verbose_ui: bool,
    active_folder: str = "All",
    show_scores: bool = False,
    combined_image_weight: float = DEFAULT_COMBINED_IMAGE_WEIGHT,
) -> tuple[list[tuple[str, str]], str]:
    start_time = time.time()
    text_query_present = bool(query and query.strip())
    image_query_present = query_image_pil is not None
    text_vec: np.ndarray | None = None
    image_vec: np.ndarray | None = None
    gallery_images: list[tuple[str, str]] = []

    if not current_chroma_client or not current_model or not current_db_path:
        gr.Warning("Model or Database not loaded. Please select a model.")
        return [], ""
    if not text_query_present and not image_query_present:
        gr.Info("Please provide a text query or an image to search.")
        return [], ""

    try:
        collection = current_chroma_client.get_collection("images")
    except Exception as e:
        print(f"Error getting collection: {e}")
        gr.Info(
            "Database collection 'images' not found or DB not initialized. "
            "Ensure `build_db.py` has been run for the selected model and then click 'Update/Sync Full DB'."
        )
        return [], ""

    store = IndexStore(current_db_path)
    folder_filter = query_filter_for_folder(active_folder, store)

    if text_query_present:
        print(f"Processing text query: '{query}'")
        with torch.no_grad():
            text_features_from_model = text_features(
                query, current_model, current_processor, device
            )
            text_vec = (
                F.normalize(text_features_from_model.to(torch.float32), p=2, dim=-1)
                .cpu()
                .squeeze(0)
                .numpy()
            )

    if image_query_present:
        print("Processing image query...")
        with torch.no_grad():
            inputs = preprocess_images_cpu([query_image_pil], current_processor).to(
                device
            )
            query_image_features = image_features(current_model, inputs)
            image_vec = (
                F.normalize(query_image_features.to(torch.float32), p=2, dim=-1)
                .cpu()
                .squeeze(0)
                .numpy()
            )

    mode = "text"
    active_threshold: float | None = None

    if text_query_present and not image_query_present:
        mode = "text"
        active_threshold = logit_thresh_ui
        print("Search Mode: TEXT")
        try:
            query_kwargs = {
                "query_embeddings": text_vec,
                "include": ["embeddings"],
            }
            query_kwargs.update(folder_filter)
            query_results = query_files(
                collection, int(initial_n_results_ui), **query_kwargs
            )
        except Exception as e:
            print(f"ChromaDB query error (Text): {e}")
            gr.Warning(f"Error searching images: {e}")
            return [], ""

        if (
            query_results["ids"]
            and query_results["embeddings"]
            and query_results["ids"][0]
        ):
            record_ids = query_results["ids"][0]
            media_ids_all = [parse_chroma_id(cid)[0] for cid in record_ids]
            candidates_count = len(record_ids)
            print(f"Processing {candidates_count} candidates from DB (Text)")

            batch_cos_sim = _cosine_similarities(
                text_vec, query_results["embeddings"][0]
            )
            has_logits = (
                current_logit_scale_exp_val is not None
                and current_logit_bias_val is not None
            )
            # Models without a logit scale/bias (EmbeddingGemma) threshold on cosine.
            scores = (
                batch_cos_sim * current_logit_scale_exp_val + current_logit_bias_val
                if has_logits
                else batch_cos_sim
            )
            passes_mask = scores >= logit_thresh_ui
            passing_indices = np.flatnonzero(passes_mask)

            lookup_ids = (
                list(dict.fromkeys(media_ids_all))
                if verbose_ui
                else list(dict.fromkeys(media_ids_all[idx] for idx in passing_indices))
            )
            records_by_id = store.get_media_by_ids(lookup_ids)

            temp_results = []
            for idx in passing_indices:
                record = records_by_id.get(media_ids_all[idx])
                if record is None:
                    continue
                temp_results.append(
                    (record.path, record.relative_path, float(scores[idx]))
                )

            temp_results.sort(key=lambda x: x[2], reverse=True)
            for doc_path, caption, score in temp_results:
                if os.path.exists(doc_path):
                    gallery_images.append(
                        (doc_path, caption_with_score(caption, score, show_scores))
                    )
                else:
                    print(f"Missing: {doc_path}")

            if verbose_ui:
                for i in range(candidates_count):
                    record = records_by_id.get(media_ids_all[i])
                    doc_path = record.path if record else media_ids_all[i]
                    cos_sim_val = float(batch_cos_sim[i])
                    score_val = float(scores[i])
                    status_char = "✓" if passes_mask[i] else "✗"
                    log_details = f"(cos: {cos_sim_val:.4f})"
                    if has_logits:
                        sigmoid_val = float(
                            1.0 / (1.0 + np.exp(-np.clip(score_val, -60, 60)))
                        )
                        log_details = (
                            f"(cos: {cos_sim_val:.4f}, logit: {score_val:.4f}, "
                            f"sigmoid: {sigmoid_val:.4f})"
                        )
                    print(f"{status_char} {doc_path} {log_details}")

    elif image_query_present and not text_query_present:
        mode = "image"
        active_threshold = image_only_cosine_thresh_ui
        print("Search Mode: IMAGE")
        try:
            query_kwargs = {
                "query_embeddings": image_vec,
                "include": ["embeddings"],
            }
            query_kwargs.update(folder_filter)
            query_results = query_files(
                collection, int(initial_n_results_ui), **query_kwargs
            )
        except Exception as e:
            print(f"ChromaDB query error (Image): {e}")
            gr.Warning(f"Error searching images: {e}")
            return [], ""

        if (
            query_results["ids"]
            and query_results["embeddings"]
            and query_results["ids"][0]
        ):
            record_ids = query_results["ids"][0]
            media_ids_all = [parse_chroma_id(cid)[0] for cid in record_ids]
            candidates_count = len(record_ids)
            print(f"Processing {candidates_count} candidates from DB (Image)")

            batch_cos_sim = _cosine_similarities(
                image_vec, query_results["embeddings"][0]
            )
            passes_mask = batch_cos_sim >= image_only_cosine_thresh_ui
            passing_indices = np.flatnonzero(passes_mask)

            lookup_ids = (
                list(dict.fromkeys(media_ids_all))
                if verbose_ui
                else list(dict.fromkeys(media_ids_all[idx] for idx in passing_indices))
            )
            records_by_id = store.get_media_by_ids(lookup_ids)

            temp_results = []
            for idx in passing_indices:
                record = records_by_id.get(media_ids_all[idx])
                if record is None:
                    continue
                temp_results.append(
                    (record.path, record.relative_path, float(batch_cos_sim[idx]))
                )

            temp_results.sort(key=lambda x: x[2], reverse=True)

            for doc_path, caption, cos_sim_val in temp_results:
                if os.path.exists(doc_path):
                    gallery_images.append(
                        (
                            doc_path,
                            caption_with_score(caption, cos_sim_val, show_scores),
                        )
                    )
                    if verbose_ui:
                        print(f"✓ {doc_path} (img_cos_sim: {cos_sim_val:.4f})")
                else:
                    print(f"Missing: {doc_path}")

            if verbose_ui and not gallery_images and record_ids:
                print("No images passed the image cosine similarity threshold.")
                for i in range(candidates_count):
                    record = records_by_id.get(media_ids_all[i])
                    doc_path = record.path if record else media_ids_all[i]
                    print(f"✗ {doc_path} (img_cos_sim: {float(batch_cos_sim[i]):.4f})")

    elif text_query_present and image_query_present:
        mode = "combined"
        active_threshold = combined_cosine_thresh_ui
        print("Search Mode: COMBINED")

        try:
            text_query_kwargs = {
                "query_embeddings": text_vec,
                "include": ["embeddings"],
            }
            text_query_kwargs.update(folder_filter)
            text_query_results = query_files(
                collection, int(initial_n_results_ui), **text_query_kwargs
            )
        except Exception as e:
            print(f"ChromaDB query error (Combined - Text Leg): {e}")
            gr.Warning(f"Error in combined search (text leg): {e}")
            return [], ""

        try:
            image_query_kwargs = {
                "query_embeddings": image_vec,
                "include": ["embeddings"],
            }
            image_query_kwargs.update(folder_filter)
            image_query_results = query_files(
                collection, int(initial_n_results_ui), **image_query_kwargs
            )
        except Exception as e:
            print(f"ChromaDB query error (Combined - Image Leg): {e}")
            gr.Warning(f"Error in combined search (image leg): {e}")
            return [], ""

        candidate_media_ids: list[str] = []
        candidate_embeddings: list = []
        seen_record_ids: set[str] = set()

        for leg_results in (text_query_results, image_query_results):
            if not (leg_results["ids"] and leg_results["ids"][0]):
                continue
            record_ids = leg_results["ids"][0]
            leg_embeddings = leg_results["embeddings"][0]
            for i, record_id in enumerate(record_ids):
                if record_id in seen_record_ids:
                    continue
                seen_record_ids.add(record_id)
                candidate_media_ids.append(parse_chroma_id(record_id)[0])
                candidate_embeddings.append(leg_embeddings[i])

        records_by_id = store.get_media_by_ids(list(dict.fromkeys(candidate_media_ids)))
        candidate_paths: list[str] = []
        candidate_captions: list[str] = []
        resolved_embeddings: list = []
        for mid, emb in zip(candidate_media_ids, candidate_embeddings):
            record = records_by_id.get(mid)
            if record is None:
                continue
            candidate_paths.append(record.path)
            candidate_captions.append(record.relative_path)
            resolved_embeddings.append(emb)
        candidate_embeddings = resolved_embeddings

        print(
            f"Processing {len(candidate_paths)} unique candidates from combined search."
        )
        final_combined_results_data = []

        if candidate_paths:
            embeddings_matrix = np.asarray(candidate_embeddings, dtype=np.float32)
            text_sims = _cosine_similarities(text_vec, embeddings_matrix)
            image_sims = _cosine_similarities(image_vec, embeddings_matrix)

            w = float(combined_image_weight)
            combined_scores = w * image_sims + (1.0 - w) * text_sims
            passing_indices = np.flatnonzero(
                combined_scores >= combined_cosine_thresh_ui
            )

            for idx in passing_indices:
                final_combined_results_data.append(
                    (
                        candidate_paths[idx],
                        candidate_captions[idx],
                        float(combined_scores[idx]),
                        float(text_sims[idx]),
                        float(image_sims[idx]),
                    )
                )

            final_combined_results_data.sort(key=lambda x: x[2], reverse=True)

            for doc_path, caption, score, ts, ims in unique_by_path(
                final_combined_results_data
            )[: int(initial_n_results_ui)]:
                if os.path.exists(doc_path):
                    gallery_images.append(
                        (doc_path, caption_with_score(caption, score, show_scores))
                    )
                    if verbose_ui:
                        print(
                            f"✓ {doc_path} (comb_score: {score:.4f}, txt_sim: {ts:.4f}, img_sim: {ims:.4f})"
                        )
                else:
                    print(f"Missing: {doc_path}")

            if verbose_ui and not gallery_images:
                print("No candidates passed the combined similarity threshold.")
                for i, doc_path in enumerate(candidate_paths):
                    print(
                        f"✗ {doc_path} (comb: {float(combined_scores[i]):.4f}, "
                        f"txt: {float(text_sims[i]):.4f}, img: {float(image_sims[i]):.4f})"
                    )

    gallery_images = filter_gallery_by_active_folder(
        unique_by_path(gallery_images), active_folder
    )

    result_count = len(gallery_images)
    if result_count == 0:
        print("No images found matching the criteria.")
    else:
        print(f"Returning {result_count} images.")

    elapsed = time.time() - start_time
    print(f"Search completed in {elapsed:.2f}s")
    status = format_search_status(result_count, elapsed, mode, active_threshold)
    return gallery_images, status


def random_search(
    initial_n_results_ui: int,
    current_chroma_client,
    current_db_path: str,
    active_folder: str = "All",
) -> tuple[list[tuple[str, str]], str]:
    """Returns a random selection of images from the index and a status string."""
    start_time = time.time()
    gallery_images: list[tuple[str, str]] = []

    if not current_chroma_client or not current_db_path:
        gr.Warning("Database not loaded. Please select a model.")
        return [], ""

    try:
        current_chroma_client.get_collection("images")
    except Exception as e:
        print(f"Error getting collection: {e}")
        gr.Info(
            "Database collection 'images' not found or DB not initialized. "
            "Ensure `build_db.py` has been run for the selected model and then click 'Update/Sync Full DB'."
        )
        return [], ""

    try:
        records = IndexStore(current_db_path).sample_media(
            int(initial_n_results_ui), active_folder
        )
        if not records:
            gr.Info("No images found in the database.")
            return [], format_search_status(0, time.time() - start_time, "random")

        print(f"Random search: Sampling {len(records)} images from the index.")

        for record in records:
            doc_path = record.path
            if os.path.exists(doc_path):
                gallery_images.append((doc_path, record.relative_path))
            else:
                print(f"Missing: {doc_path}")

        gallery_images = filter_gallery_by_active_folder(gallery_images, active_folder)

        result_count = len(gallery_images)
        if result_count == 0:
            print("No valid images found after random sampling.")
        else:
            print(f"Returning {result_count} random images.")

        elapsed = time.time() - start_time
        print(f"Random search completed in {elapsed:.2f}s")
        return gallery_images, format_search_status(result_count, elapsed, "random")

    except Exception as e:
        print(f"Error in random search: {e}")
        gr.Warning(f"Failed to retrieve random images: {e}", title="Error")
        return [], ""
