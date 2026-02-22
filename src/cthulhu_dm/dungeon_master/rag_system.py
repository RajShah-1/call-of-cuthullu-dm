"""
RAG system for dungeon master using LlamaIndex FAISS store.

Build the store with: python -m cthulhu_dm.data.scripts.build_rag_store
Uses same embedding as build_rag_store: Google GenAI (gemini-embedding-001).
Retrieval uses HyDE (Hypothetical Document Embeddings) for better relevance.
"""
from pathlib import Path
from typing import Any, Dict, List

import yaml
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.index_store import SimpleIndexStore
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.faiss import FaissVectorStore

# Same default config as build_rag_store (project root config.yaml)
_DM_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DM_DIR.parent.parent.parent
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def build_retrieval_query(game_data: Dict[str, Any]) -> str:
    """
    Build a natural-language retrieval query from game context for better RAG results.
    """
    parts = []
    mood = (game_data.get("game_info") or {}).get("current_mood")
    if mood:
        parts.append(f"Current mood and tone: {mood}.")
    state = game_data.get("current_state") or {}
    location = state.get("player_location") or state.get("location") or state.get("scene_description")
    if location:
        parts.append(f"Investigators' situation and location: {location}.")
    world = state.get("world_state")
    if world:
        parts.append(f"World state: {world}.")
    events = state.get("possible_next_events") or state.get("next_states")
    if events:
        ev = ", ".join(events) if isinstance(events, (list, tuple)) else str(events)
        parts.append(f"Possible next story beats or transitions: {ev}.")
    if not parts:
        return "Call of Cthulhu scenario rules and Keeper guidance for the current scene."
    return " ".join(parts)


class RAGSystem:
    """
    RAG for scenario rulebook retrieval. Uses LlamaIndex FAISS store only.
    Requires a pre-built store (run build_rag_store script first).
    """

    def __init__(self, store_path: str, config_path: str | Path | None = None, pdf_path: str = "input.pdf"):
        self.config_path = str(config_path if config_path is not None else DEFAULT_CONFIG_PATH)
        self.pdf_path = pdf_path
        self.store_path = Path(store_path).resolve()
        if not self.store_path.is_dir():
            raise FileNotFoundError(
                f"RAG store directory not found: {self.store_path}. "
                "Run: python -m cthulhu_dm.data.scripts.build_rag_store"
            )
        # Use same embedding model as build_rag_store (gemini-embedding-001) for query embedding
        config_path_resolved = Path(self.config_path).resolve()
        config = {}
        if config_path_resolved.is_file():
            with open(config_path_resolved, "r") as f:
                config = yaml.safe_load(f) or {}
        api_key = (config.get("gemini_api_key") or "").strip()
        if not api_key:
            raise ValueError(
                "gemini_api_key not set in config (e.g. config.yaml). "
                "Set gemini_api_key so RAG uses the same Gemini embeddings as build_rag_store."
            )
        Settings.embed_model = GoogleGenAIEmbedding(
            api_key=api_key,
            model_name="gemini-embedding-001",
        )
        Settings.llm = GoogleGenAI(api_key=api_key, model="gemini-3-flash-preview")
        persist_dir = str(self.store_path)
        vector_store = FaissVectorStore.from_persist_dir(persist_dir)
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            docstore=SimpleDocumentStore.from_persist_dir(persist_dir=persist_dir),
            index_store=SimpleIndexStore.from_persist_dir(persist_dir=persist_dir),
        )
        index = load_index_from_storage(storage_context)
        self._retriever = index.as_retriever(similarity_top_k=5)
        self._hyde = HyDEQueryTransform(include_original=True)

    def build_retrieval_query(self, game_data: Dict[str, Any]) -> str:
        """Build a natural-language query from game_data for retrieval."""
        return build_retrieval_query(game_data)

    def search_relevant_rules(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return list of {text, page} for the top_k most relevant rule chunks. Uses HyDE for retrieval."""
        query_bundle = self._hyde.run(query, metadata={})
        nodes = self._retriever.retrieve(query_bundle)
        out = []
        for n in nodes[:top_k]:
            text = n.node.text if hasattr(n.node, "text") else str(n.node.get_content())
            out.append({"text": text, "page": "scenario"})
        return out

    def validate_scenario(self, scenario: str, context: Dict[str, Any]) -> Dict[str, Any]:
        query = f"{scenario}. Game context: {context.get('current_tension', '')} {context.get('current_mood', '')}"
        relevant_rules = self.search_relevant_rules(query, top_k=5)
        rules_text = "\n".join([r["text"] for r in relevant_rules])
        return {
            "valid": len(relevant_rules) > 0,
            "relevant_rules": relevant_rules,
            "rules_summary": rules_text[:500] if rules_text else "No relevant rules found",
        }
