from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()  # read the key and URL from .env

COLLECTION_NAME = "arxiv_papers"
EMBEDDING_MODEL = "text-embedding-ada-002"
QUERY = "the attention mechanism in deep learning"

openai_client = OpenAI()  # finds the key and URL by itself
qdrant = QdrantClient(host="localhost", port=6333, timeout=60)


def get_embedding(text):
    """Turn a text into a vector of 1536 numbers."""
    clean_text = text.replace("\n", " ")  # line breaks become spaces

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=clean_text,
    )
    return response.data[0].embedding


def search_papers(query_vector, top_k=5):
    """Give back the top_k papers closest to this vector."""
    return qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points


query_vector = get_embedding(QUERY)
results = search_papers(query_vector)

paper_ids = []                                # empty list
for result in results:                        # one paper at a time
    paper_ids.append(result.payload["id"])    # add its arXiv ID

print(paper_ids)