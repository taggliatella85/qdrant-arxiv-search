import json
import time
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import OptimizersConfigDiff, PointStruct

FILE_PATH = r"C:\Users\pollm\Downloads\archive\ml-arxiv-embeddings.json"
COLLECTION_NAME = "arxiv_papers"

client = QdrantClient(host="localhost", port=6333, timeout=300)


def stream_json(file_path):
    """Give back one paper at a time."""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def build_point(record):
    """Turn one paper into a Qdrant point."""
    payload = {key: value for key, value in record.items() if key != "embedding"}

    return PointStruct(
        id=str(uuid.uuid5(namespace=uuid.NAMESPACE_DNS, name=record["id"])),
        vector=record["embedding"],
        payload=payload,
    )


def set_indexing(threshold):
    """0 = pause indexing, 10000 = build the index."""
    client.update_collection(
        collection_name=COLLECTION_NAME,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=threshold),
    )


def send_batch(batch):
    """Send one box. If there is no answer, wait and try again."""
    delay = 5
    for attempt in range(1, 6):
        try:
            client.upsert(collection_name=COLLECTION_NAME, points=batch)
            return
        except ResponseHandlingException as error:
            if attempt == 5:
                raise
            print("Attempt", attempt, "failed:", error, "- waiting", delay, "seconds")
            time.sleep(delay)
            delay = delay * 2


def load_vectors_to_qdrant(file_path, start_at=0, batch_size=200):
    """Load the papers in batches, skipping the first start_at papers."""
    batch = []
    seen = 0
    loaded = 0

    for record in stream_json(file_path):
        # No embedding: skip this paper
        if not record.get("embedding"):
            continue

        # Already in Qdrant from the previous run
        seen += 1
        if seen <= start_at:
            continue

        batch.append(build_point(record))

        if len(batch) >= batch_size:
            send_batch(batch)
            loaded += len(batch)
            batch = []
            if loaded % 5000 == 0:
                print("Loaded in this run:", loaded)

    # Send the last box, which may not be full
    if batch:
        send_batch(batch)
        loaded += len(batch)

    print("Finished. Loaded in this run:", loaded)


if __name__ == "__main__":
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={"size": 1536, "distance": "Cosine"},
        )

    set_indexing(0)

    # Go back 1000 papers to be safe: upsert won't create duplicates
    already_loaded = client.count(collection_name=COLLECTION_NAME).count
    start_at = max(0, already_loaded - 1000)
    print("Already in Qdrant:", already_loaded, "- continuing from", start_at)

    load_vectors_to_qdrant(FILE_PATH, start_at=start_at)

    set_indexing(10000)
    print("Points in Qdrant:", client.count(collection_name=COLLECTION_NAME).count)