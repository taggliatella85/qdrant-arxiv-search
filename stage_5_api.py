import re
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

load_dotenv()

COLLECTION_NAME = "arxiv_papers"
EMBEDDING_MODEL = "text-embedding-ada-002"

openai_client = OpenAI()
qdrant = QdrantClient(host="localhost", port=6333, timeout=60)
app = FastAPI()


# ---------- What comes in and goes out ----------
class SearchRequest(BaseModel):
    query: str
    top_n: Optional[int] = 5


class SearchResult(BaseModel):
    id: str
    payload: Dict
    score: float


class SearchResponse(BaseModel):
    results: List[SearchResult]


# ---------- Your Stage 4 code ----------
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


def search_papers(query, top_k=5):
    """Search by meaning, and by author if the question names one."""
    author = extract_author(query)

    query_filter = None
    if author is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="authors",
                    match=models.MatchSubstring(substring=author),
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


# ---------- The API ----------
@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    papers = search_papers(request.query, request.top_n)

    formatted = []
    for paper in papers:
        formatted.append(
            SearchResult(id=str(paper.id), payload=paper.payload, score=paper.score)
        )

    return SearchResponse(results=formatted)
