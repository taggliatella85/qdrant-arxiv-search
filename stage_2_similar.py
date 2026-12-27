from qdrant_client import QdrantClient

COLLECTION_NAME = "arxiv_papers"
PAPER_ID = "1311.5068"

client = QdrantClient(host="localhost", port=6333, timeout=60)


def get_paper_vector(collection_name, paper_id):
    """Find one paper by its arXiv ID and give back its vector."""
    points, next_page = client.scroll(
        collection_name=collection_name,
        scroll_filter={"must": [{"key": "id", "match": {"value": paper_id}}]},
        limit=1,
        with_vectors=True,
    )

    # Empty list = no paper with this ID
    if not points:
        raise ValueError(f"Paper {paper_id} was not found")

    return points[0].vector


def find_similar_papers(collection_name, paper_id, top_k=5):
    """Give back the top_k papers closest to this paper."""
    query_vector = get_paper_vector(collection_name, paper_id)

    return client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points


results = find_similar_papers(COLLECTION_NAME, PAPER_ID)

paper_ids = []
for result in results:
    paper_ids.append(result.payload["id"])

print(paper_ids)