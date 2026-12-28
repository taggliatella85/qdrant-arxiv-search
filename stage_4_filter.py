import re

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()  # read the key and URL from .env

COLLECTION_NAME = "arxiv_papers"
EMBEDDING_MODEL = "text-embedding-ada-002"
QUERY = "Mentions of point clouds by Tian-Xing Xu"

openai_client = OpenAI()
qdrant = QdrantClient(host="localhost", port=6333, timeout=60)


def extract_author(query):
    """Give back the author's name, or None if there isn't one."""
    match = re.search(r"by\s+([A-Za-z\s\-]+)", query)
    if match is None:
        return None
    return match.group(1).strip()


def get_embedding(text):
    """Turn a text into a vector of 1536 numbers."""
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text.replace("\n", " "),
    )
    return response.data[0].embedding


def search_papers(query, top_k=3):
    """Search by meaning, and by author if the question names one."""
    author = extract_author(query)

    query_filter = None  # no author = no filter
    if author is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="authors",
                    match=models.MatchText(text=author),
                )
            ]
        )

    return qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=get_embedding(query),
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    ).points


results = search_papers(QUERY)

paper_ids = []
for result in results:
    paper_ids.append(result.payload["id"])

print(paper_ids)