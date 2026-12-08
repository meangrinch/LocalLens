import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chromadb
import torch

from device import get_best_device, get_best_dtype
from index_store import (
    IndexStore,
    batched,
    build_media_records,
    canonical_path,
    compact_db,
    delete_media_embeddings,
    migrate_legacy_db,
    open_images_collection,
    path_key,
    update_media_folder_metadata,
    write_indexed_folders_mirror,
    write_media_embeddings,
)
from model_utils import (
    SOFT_TOKEN_CHOICES,
    embed_prepared_batch,
    frame_distinct_threshold,
    load_model_and_processor,
    prepare_image_batch,
)

torch.set_float32_matmul_precision("high")

device = get_best_device()
dtype = get_best_dtype(device)


def _emit_progress(progress_callback, status: str, **kwargs) -> None:
    if progress_callback:
        progress_callback(status=status, **kwargs)


def _delete_chroma_ids(collection, media_ids: list[str]) -> None:
    try:
        delete_media_embeddings(collection, media_ids)
    except Exception as e:
        print(f"Error deleting batch: {e}")


def _store_processed_records(store: IndexStore, records) -> None:
    store.upsert_media_records(list(records))


def _upsert_records_with_store(
    db_path_str: str,
    records,
    collection,
    model_param,
    processor_param,
    device,
    batch_size_param: int,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, int, bool]:
    if not records:
        return 0, 0, False

    store = IndexStore(db_path_str)
    processed_count = 0
    skipped_count = 0
    cancelled = False
    batch_groups = list(batched(records, batch_size_param))
    total_batches = len(batch_groups)

    def _prepare(batch_records):
        batch_paths = [record.path for record in batch_records]
        try:
            inputs, processed_files = prepare_image_batch(batch_paths, processor_param)
        except Exception as e:
            return None, e
        return (inputs, processed_files), None

    # Prefetch decode+CPU preprocess of the next batch while the GPU embeds.
    with ThreadPoolExecutor(max_workers=1) as prepare_executor:
        prepare_future = None
        if not (cancel_event is not None and cancel_event.is_set()):
            prepare_future = prepare_executor.submit(_prepare, batch_groups[0])

        for batch_number, batch_records in enumerate(batch_groups, start=1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                if prepare_future is not None:
                    prepare_future.cancel()
                break

            batch_start = time.perf_counter()
            prepared, prepare_error = prepare_future.result()
            prepare_future = None

            if batch_number < total_batches and not (
                cancel_event is not None and cancel_event.is_set()
            ):
                prepare_future = prepare_executor.submit(
                    _prepare, batch_groups[batch_number]
                )

            if prepare_error is not None:
                print(f"Error processing batch: {prepare_error}")
                skipped_count += len(batch_records)
                continue

            inputs, processed_files = prepared
            if not processed_files or inputs is None:
                print(
                    f"Batch failed: {len(batch_records)} files could not be processed"
                )
                skipped_count += len(batch_records)
                continue

            try:
                # processed_files has one entry per frame, so videos expand the batch.
                batch_embeddings = embed_prepared_batch(
                    inputs, model_param, device, max_batch=batch_size_param
                )
                batch_processed_records = write_media_embeddings(
                    collection,
                    batch_records,
                    batch_embeddings,
                    processed_files,
                    frame_distinct_threshold(model_param),
                )
                _store_processed_records(store, batch_processed_records)
            except Exception as e:
                print(f"Error processing batch: {e}")
                skipped_count += len(batch_records)
                continue

            processed_count += len(batch_processed_records)
            skipped_count += len(batch_records) - len(batch_processed_records)
            batch_duration = time.perf_counter() - batch_start
            print(
                f"Batch {batch_number}/{total_batches}: "
                f"{len(batch_processed_records)} images done in {batch_duration:.2f}s."
            )
            _emit_progress(
                progress_callback,
                "batch_processed",
                current_batch_num=batch_number,
                total_batches=total_batches,
                images_in_batch=len(batch_processed_records),
                cumulative_processed_this_run=processed_count,
                total_images_to_process=len(records),
                batch_duration_seconds=batch_duration,
            )

    return processed_count, skipped_count, cancelled


def process_images(
    folders,
    collection,
    mode="add",
    model_param=None,
    processor_param=None,
    device=None,
    progress_callback=None,
    batch_size_param=128,
    db_path_str: str | None = None,
    cancel_event: threading.Event | None = None,
):
    if not db_path_str:
        raise ValueError("db_path_str is required for indexed processing.")

    migrate_legacy_db(db_path_str, collection)
    store = IndexStore(db_path_str)
    invalidated = store.invalidate_animated_media()
    if invalidated:
        print(
            f"Marked {invalidated} videos/animated images for multi-frame re-embedding."
        )
    invalidated = store.invalidate_redecoded_stills()
    if invalidated:
        print(f"Marked {invalidated} rotated or multi-image photos for re-embedding.")

    if mode == "add":
        print(f"Adding folders: {', '.join(folders)}")
        valid_folders = []
        for folder_arg in folders:
            folder_path = canonical_path(folder_arg)
            if not os.path.isdir(folder_path):
                print(f"Warning: Folder not found: {folder_path}")
                continue
            store.upsert_folder(folder_path)
            valid_folders.append(folder_path)

        reassigned = store.reassign_nested_media()
        if reassigned:
            update_media_folder_metadata(collection, reassigned)

        records_by_id = {}
        # Most specific folder wins when nested folders are added together.
        for folder_path in sorted(
            valid_folders, key=lambda f: len(path_key(f)), reverse=True
        ):
            folder_records = build_media_records(folder_path)
            for record in store.records_needing_embedding(folder_records):
                records_by_id.setdefault(record.media_id, record)

        records_to_embed = list(records_by_id.values())
        _emit_progress(
            progress_callback,
            "start_processing",
            folders_being_processed=folders,
            total_images_to_process=len(records_to_embed),
        )

        if not records_to_embed:
            print("No new or changed media files found to add")
            _emit_progress(
                progress_callback,
                "all_batches_done",
                total_successfully_added=0,
                total_skipped=0,
                cancelled=False,
            )
            return 0, 0, False

        print(f"Processing {len(records_to_embed)} images...")
        processed_count, skipped_count, cancelled = _upsert_records_with_store(
            db_path_str,
            records_to_embed,
            collection,
            model_param,
            processor_param,
            device,
            batch_size_param,
            progress_callback,
            cancel_event=cancel_event,
        )
        print(f"Successfully added or updated {processed_count} images")
        _emit_progress(
            progress_callback,
            "all_batches_done",
            total_successfully_added=processed_count,
            total_skipped=skipped_count,
            cancelled=cancelled,
        )
        return processed_count, skipped_count, cancelled

    elif mode == "update":
        print("Updating database...")
        total_deleted = 0
        canonical_folders = [canonical_path(folder_arg) for folder_arg in folders]
        for folder_path in canonical_folders:
            store.upsert_folder(folder_path)
        reassigned = store.reassign_nested_media()
        if reassigned:
            update_media_folder_metadata(collection, reassigned)

        records_by_id = {}
        # Most specific folder wins when nested folders overlap.
        for folder_path in sorted(
            canonical_folders, key=lambda f: len(path_key(f)), reverse=True
        ):
            if not os.path.isdir(folder_path):
                print(f"Warning: Indexed folder not found: {folder_path}")
                continue

            filesystem_records = build_media_records(folder_path)
            filesystem_ids = {record.media_id for record in filesystem_records}
            stored_records = store.get_media_by_folder(folder_path)
            stored_ids = {record.media_id for record in stored_records}
            stale_ids = sorted(stored_ids - filesystem_ids)
            if stale_ids:
                print(f"Deleting {len(stale_ids)} stale images...")
                _delete_chroma_ids(collection, stale_ids)
                store.delete_media_ids(stale_ids)
                total_deleted += len(stale_ids)

            for record in store.records_needing_embedding(filesystem_records):
                records_by_id.setdefault(record.media_id, record)

        records_to_embed = list(records_by_id.values())
        _emit_progress(
            progress_callback,
            "start_processing",
            folders_being_processed=folders,
            total_images_to_process=len(records_to_embed),
        )
        total_added, total_skipped, cancelled = 0, 0, False
        if records_to_embed:
            print(f"Adding {len(records_to_embed)} images...")
            total_added, total_skipped, cancelled = _upsert_records_with_store(
                db_path_str,
                records_to_embed,
                collection,
                model_param,
                processor_param,
                device,
                batch_size_param,
                progress_callback,
                cancel_event=cancel_event,
            )
        _emit_progress(
            progress_callback,
            "all_batches_done",
            total_successfully_added=total_added,
            total_skipped=total_skipped,
            cancelled=cancelled,
        )

        if total_added == 0 and total_deleted == 0 and not cancelled:
            print("Database is up to date")
        else:
            print(f"Update complete: {total_added} added, {total_deleted} deleted")
        return total_added, total_deleted, total_skipped, cancelled


def db_add_folders(
    folders_to_process: list[str],
    db_path_str: str,
    collection_obj,
    model_obj,
    processor_obj,
    device: torch.device,
    batch_size: int,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, int, bool]:
    start_time = time.time()
    migrate_legacy_db(db_path_str, collection_obj)
    store = IndexStore(db_path_str)
    before_folders = set(store.list_folders())

    added, skipped, cancelled = process_images(
        folders_to_process,
        collection_obj,
        mode="add",
        model_param=model_obj,
        processor_param=processor_obj,
        device=device,
        progress_callback=progress_callback,
        batch_size_param=batch_size,
        db_path_str=db_path_str,
        cancel_event=cancel_event,
    )

    folders = store.list_folders()
    write_indexed_folders_mirror(db_path_str, folders)
    added_folders = set(folders) - before_folders
    if added_folders:
        print(f"Added {len(added_folders)} folders to index")
    else:
        print("Folders already indexed")

    end_time = time.time()
    print(f"Add folder completed in {(end_time - start_time):.2f}s")
    _emit_progress(
        progress_callback,
        "add_folder_completed",
        duration_seconds=(end_time - start_time),
        total_successfully_added=added,
        total_skipped=skipped,
        cancelled=cancelled,
    )
    return added, skipped, cancelled


def db_update_indexed_folders(
    db_path_str: str,
    collection_obj,
    model_obj,
    processor_obj,
    device: torch.device,
    batch_size: int,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, int, int, bool]:
    """Rescan indexed folders; returns (added_or_updated, removed, skipped, cancelled)."""
    start_time = time.time()
    migrate_legacy_db(db_path_str, collection_obj)
    store = IndexStore(db_path_str)
    indexed_folders = store.list_folders()
    added, removed, skipped, cancelled = 0, 0, 0, False
    if indexed_folders:
        added, removed, skipped, cancelled = process_images(
            indexed_folders,
            collection_obj,
            mode="update",
            model_param=model_obj,
            processor_param=processor_obj,
            device=device,
            progress_callback=progress_callback,
            batch_size_param=batch_size,
            db_path_str=db_path_str,
            cancel_event=cancel_event,
        )
        write_indexed_folders_mirror(db_path_str, store.list_folders())
    else:
        print("Index empty - nothing to update")
    end_time = time.time()
    print(f"Update completed in {(end_time - start_time):.2f}s")
    return added, removed, skipped, cancelled


def db_delete_folder(
    folder_to_delete_str: str, db_path_str: str, collection_obj
) -> bool:
    start_time = time.time()
    migrate_legacy_db(db_path_str, collection_obj)
    store = IndexStore(db_path_str)
    action_taken, media_ids, reassigned = store.delete_folder(folder_to_delete_str)
    if reassigned:
        try:
            update_media_folder_metadata(collection_obj, reassigned)
        except Exception as e:
            print(f"Error updating reassigned media metadata: {e}")
    if media_ids:
        _delete_chroma_ids(collection_obj, media_ids)
        print(f"Successfully removed {len(media_ids)} images from database")
    if action_taken:
        print(f"Removed folder from index: {os.path.basename(folder_to_delete_str)}")
    else:
        print(f"Folder not found in index: {folder_to_delete_str}")
    write_indexed_folders_mirror(db_path_str, store.list_folders())
    end_time = time.time()
    print(f"Delete folder completed in {(end_time - start_time):.2f}s")
    return action_taken


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Index image folders for a specific model and database."
    )
    parser.add_argument(
        "--model_path",
        help="Hugging Face ID or local path (e.g., 'google/siglip2-so400m-patch16-512')",
    )
    parser.add_argument(
        "--db_path",
        required=True,
        help="Path to the ChromaDB directory for this model (e.g., 'img_db/siglip2_so400m')",
    )
    parser.add_argument(
        "--add",
        nargs="+",
        help="Folders to add to the database. Creates DB if not exists.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update existing database by rescanning indexed folders.",
    )
    parser.add_argument(
        "--delete_folder",
        type=str,
        help="Folder path to remove from the index and database.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Rebuild ChromaDB from stored embeddings and vacuum SQLite to reclaim disk space.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Batch size for adding images to DB."
    )
    parser.add_argument(
        "--max_soft_tokens",
        type=int,
        choices=SOFT_TOKEN_CHOICES,
        help="Image detail for EmbeddingGemma 2 (default 280). Each value needs its own "
        "--db_path, e.g. 'img_db/embeddinggemma_2_140'.",
    )
    args = parser.parse_args(argv)

    needs_model = bool(args.add or args.update)
    if needs_model and not args.model_path:
        parser.error("--model_path is required with --add or --update.")
    if not (args.add or args.update or args.delete_folder or args.compact):
        print("No action specified (--add, --update, --delete_folder, or --compact)")
        return

    os.makedirs(args.db_path, exist_ok=True)

    if args.compact and not (args.add or args.update or args.delete_folder):
        new_client, _ = compact_db(args.db_path)
        new_client.close()
        return

    model, processor = (None, None)
    if needs_model:
        model, processor = load_model_and_processor(
            args.model_path, device, dtype, args.max_soft_tokens
        )

    print(f"Initializing ChromaDB: {args.db_path}")
    client = chromadb.PersistentClient(path=args.db_path)

    try:
        soft_tokens = (
            getattr(processor.image_processor, "max_soft_tokens", None)
            if processor is not None
            else args.max_soft_tokens
        )
        collection = (
            open_images_collection(client, soft_tokens)
            if needs_model
            else client.get_or_create_collection(
                name="images", metadata={"hnsw:space": "cosine"}
            )
        )
    except ValueError as e:
        client.close()
        parser.error(f"{e} Pass that --max_soft_tokens or use another --db_path.")

    migrate_legacy_db(args.db_path, collection)

    if args.add:
        db_add_folders(
            folders_to_process=args.add,
            db_path_str=args.db_path,
            collection_obj=collection,
            model_obj=model,
            processor_obj=processor,
            device=device,
            batch_size=args.batch_size,
        )
    elif args.update:
        db_update_indexed_folders(
            db_path_str=args.db_path,
            collection_obj=collection,
            model_obj=model,
            processor_obj=processor,
            device=device,
            batch_size=args.batch_size,
        )
    elif args.delete_folder:
        db_delete_folder(
            folder_to_delete_str=args.delete_folder,
            db_path_str=args.db_path,
            collection_obj=collection,
        )

    if args.compact:
        client, _ = compact_db(args.db_path, client=client)
    client.close()


if __name__ == "__main__":
    main()
