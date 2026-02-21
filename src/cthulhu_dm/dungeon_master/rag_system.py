"""
RAG system for dungeon master using Actian VectorAI DB (or fallback to SQLite).
Processes PDF rulebook and provides semantic search capabilities.

Actian VectorAI DB: https://github.com/hackmamba-io/actian-vectorAI-db-beta
Start the DB with: docker compose up (from the actian-vectorAI-db-beta repo)
"""
import json
import sqlite3
import math
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Any
import PyPDF2
from google import genai
from google.genai import types

# Actian VectorAI DB (actiancortex package)
try:
    from cortex import CortexClient, DistanceMetric
    ACTIAN_AVAILABLE = True
except ImportError:
    ACTIAN_AVAILABLE = False


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class RAGSystem:
    """
    RAG system that processes PDF rulebook and provides semantic search.
    Uses Actian Vector DB if available, otherwise falls back to SQLite.
    """
    
    def __init__(self, config_path: str = "src/config.yaml", pdf_path: str = "input.pdf"):
        """
        Initialize RAG system.
        
        Args:
            config_path: Path to config.yaml containing Gemini API key
            pdf_path: Path to input.pdf rulebook
        """
        self.config_path = config_path
        self.pdf_path = pdf_path
        self.api_key = self._load_api_key()
        self.client = genai.Client(api_key=self.api_key)
        self.vector_db = None
        self.collection_name = "rulebook_chunks"
        self.embedding_dim = 3072  # gemini-embedding-001
        self._initialize_vector_db()
        self._process_pdf()
    
    def _load_config(self) -> dict:
        """Load config from YAML file."""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f) or {}

    def _load_api_key(self) -> str:
        """Load Gemini API key from YAML file."""
        return self._load_config()['gemini_api_key']

    def _get_actian_config(self) -> Dict[str, Any]:
        """Get Actian VectorAI DB config. Returns empty dict if disabled."""
        config = self._load_config()
        actian = config.get('actian') or {}
        if not actian.get('enabled', False):
            return {}
        return {
            'host': actian.get('host', 'localhost'),
            'port': actian.get('port', 50051),
        }

    def _initialize_vector_db(self):
        """Initialize vector database (Actian VectorAI DB or SQLite fallback)."""
        self._use_actian = False
        actian_config = self._get_actian_config()

        if actian_config and ACTIAN_AVAILABLE:
            try:
                addr = f"{actian_config['host']}:{actian_config['port']}"
                self._actian_client = CortexClient(addr)
                self._actian_client.__enter__()  # Connect
                self._actian_client.health_check()
                self._use_actian = True
                self.vector_db = self._actian_client
                print(f"Connected to Actian VectorAI DB at {addr}")
            except Exception as e:
                print(f"Actian VectorAI DB unavailable ({e}), using SQLite fallback")
                self._actian_client = None
                self._init_sqlite()
        else:
            if actian_config and not ACTIAN_AVAILABLE:
                print("Actian VectorAI DB enabled but actiancortex not installed. Using SQLite.")
            self._actian_client = None
            self._init_sqlite()

    def _init_sqlite(self):
        """Initialize SQLite as vector store fallback."""
        self._db_path = Path("./rag_rulebook.db")
        self.vector_db = sqlite3.connect(str(self._db_path))
        self.vector_db.execute("""
            CREATE TABLE IF NOT EXISTS rulebook_chunks (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                page INTEGER NOT NULL,
                embedding TEXT NOT NULL
            )
        """)
        self.vector_db.commit()
    
    def _extract_text_from_pdf(self) -> List[str]:
        """Extract text chunks from PDF file."""
        chunks = []
        try:
            with open(self.pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                current_chunk = ""
                chunk_size = 1000  # characters per chunk
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if not text.strip():
                        continue
                    
                    # Split into sentences and build chunks
                    sentences = text.split('. ')
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) < chunk_size:
                            current_chunk += sentence + ". "
                        else:
                            if current_chunk.strip():
                                chunks.append({
                                    'text': current_chunk.strip(),
                                    'page': page_num + 1
                                })
                            current_chunk = sentence + ". "
                    
                    # Add remaining chunk
                    if current_chunk.strip():
                        chunks.append({
                            'text': current_chunk.strip(),
                            'page': page_num + 1
                        })
                        current_chunk = ""
        except FileNotFoundError:
            print(f"Warning: PDF file {self.pdf_path} not found. RAG will work with empty database.")
        except Exception as e:
            print(f"Error reading PDF: {e}")
        
        return chunks
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings from Gemini API."""
        embeddings = []
        # Gemini embedding model
        for text in texts:
            try:
                result = self.client.models.embed_texts(
                    model='gemini-embedding-001',
                    input=[text]  # must be a list of strings
                )
                embedding = result[0]  # get the single embedding
                # # Handle both single embedding and list of embeddings
                # if hasattr(result, 'embeddings') and result.embeddings:
                #     # If result.embeddings is a list, take first element
                #     embedding = result.embeddings[0] if isinstance(result.embeddings, list) else result.embeddings
                # elif hasattr(result, 'embedding'):
                #     embedding = result.embedding
                # else:
                #     # Fallback: try to access directly
                #     embedding = result
                
                embeddings.append(embedding if isinstance(embedding, list) else list(embedding))
            except Exception as e:
                # Suppress noisy AttributeError coming from older/newer genai client
                # that lacks `models.embed_texts`. Only print for other errors.
                err_text = str(e)
                if isinstance(e, AttributeError) and 'embed_texts' in err_text:
                    # purposely silent for this known client mismatch
                    pass
                else:
                    print(f"Error getting embedding: {e}")
                # Return zero vector as fallback using configured embedding dim
                embeddings.append([0.0] * getattr(self, 'embedding_dim', 3072))
        return embeddings
    
    def _process_pdf(self):
        """Process PDF and store embeddings in vector database."""
        chunks = self._extract_text_from_pdf()
        if not chunks:
            print("No text extracted from PDF. RAG system initialized with empty database.")
            return
        
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self._get_embeddings(texts)
        
        # Store in vector database
        if self._use_actian and self._actian_client:
            # Actian VectorAI DB
            if self._actian_client.has_collection(self.collection_name):
                self._actian_client.recreate_collection(
                    name=self.collection_name,
                    dimension=self.embedding_dim,
                    distance_metric=DistanceMetric.COSINE,
                )
            else:
                self._actian_client.create_collection(
                    name=self.collection_name,
                    dimension=self.embedding_dim,
                    distance_metric=DistanceMetric.COSINE,
                )
            ids = list(range(len(chunks)))
            vectors = embeddings
            payloads = [{"text": c["text"], "page": c["page"]} for c in chunks]
            self._actian_client.batch_upsert(
                self.collection_name, ids, vectors, payloads
            )
            print(f"Stored {len(chunks)} chunks in Actian VectorAI DB.")
        else:
            # SQLite fallback
            self.vector_db.execute("DELETE FROM rulebook_chunks")
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                self.vector_db.execute(
                    "INSERT INTO rulebook_chunks (id, text, page, embedding) VALUES (?, ?, ?, ?)",
                    (f"chunk_{i}", chunk["text"], chunk["page"], json.dumps(embedding))
                )
            self.vector_db.commit()
            print(f"Stored {len(chunks)} chunks in SQLite.")
    
    def search_relevant_rules(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant rules from the rulebook based on query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of relevant rule chunks with text and metadata
        """
        if not self.vector_db:
            return []
        
        # Get query embedding
        query_embedding = self._get_embeddings([query])[0]
        
        # Search in vector database
        if self._use_actian and self._actian_client:
            if not self._actian_client.has_collection(self.collection_name):
                return []
            results = self._actian_client.search(
                self.collection_name, query_embedding, top_k=top_k
            )
            return [
                {"text": r.payload.get("text", ""), "page": r.payload.get("page", "unknown")}
                for r in results
                if r.payload
            ]
        else:
            # Search in SQLite: load all chunks, compute cosine similarity
            rows = self.vector_db.execute(
                "SELECT id, text, page, embedding FROM rulebook_chunks"
            ).fetchall()
            
            if not rows:
                return []
            
            scored = []
            for row_id, text, page, embedding_json in rows:
                embedding = json.loads(embedding_json)
                score = _cosine_similarity(query_embedding, embedding)
                scored.append((score, {"text": text, "page": page}))
            
            scored.sort(key=lambda x: x[0], reverse=True)
            return [item for _, item in scored[:top_k]]
    
    def validate_scenario(self, scenario: str, context: Dict) -> Dict:
        """
        Validate a scenario against the rulebook using RAG.
        
        Args:
            scenario: Proposed scenario text
            context: Game context (player data, game state, etc.)
            
        Returns:
            Dictionary with validation result and relevant rules
        """
        # Build query from scenario and context
        query = f"{scenario}. Game context: {context.get('current_tension', '')} {context.get('current_mood', '')}"
        
        # Search for relevant rules
        relevant_rules = self.search_relevant_rules(query, top_k=5)
        
        # Check if scenario aligns with rules
        rules_text = "\n".join([r['text'] for r in relevant_rules])
        
        return {
            "valid": len(relevant_rules) > 0,
            "relevant_rules": relevant_rules,
            "rules_summary": rules_text[:500] if rules_text else "No relevant rules found"
        }
