from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from fleet_copilot.config import get_settings

SOP_PATH = Path(__file__).resolve().parents[2] / "data" / "sop_manual.md"


@lru_cache
def _get_vector_store() -> InMemoryVectorStore:
    """Indexes sop_manual.md once and caches the in-memory vector store.
        Using @lru_cache prevents re-calling the embedding API on every tool invocation,
        saving latency and API quota.
    """
    settings = get_settings()
    raw_markdown = SOP_PATH.read_text(encoding="utf-8")
    headers_to_split_on = [('#', 'document'), ('##', 'section')]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
    documents = splitter.split_text(raw_markdown)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=settings.google_api_key,
    )

    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(documents)

    return vector_store


@tool("lookup_fleet_sop", description="Looks up the Fleet SOP manual for relevant information.")
def lookup_fleet_sop(query: str) -> str:
    """Search the official Fleet Dispatch SOP manual for safety rules matching cargo and weather conditions.
        Always call this tool after checking weather and before deciding risk_level or recommended_action.
        Pass a specific query mentioning the cargo type (e.g., 'Hazmat thunderstorm protocol' or 'Perishable Pharma wind limit').
    """
    vector_store = _get_vector_store()
    results = vector_store.similarity_search(query, k=2)

    if not results:
        return "No matching SOP section found. Apply conservative escalation and require human approval."

    formatted = []
    for doc in results:
        section = doc.metadata.get("section", "General Policy")
        formatted.append(f"[{section}\n{doc.page_content}]")
    return "\n\n---\n\n".join(formatted)
