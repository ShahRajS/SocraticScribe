import logging
import hashlib
from pymongo import MongoClient
from google import genai
from socratic_scribe.config import settings

logger = logging.getLogger(__name__)

# Initialize PyMongo client
mongo_client = MongoClient(settings.MONGODB_URI)
db = mongo_client[settings.DATABASE_NAME]

# Collections
misconceptions_col = db["misconceptions"]
strategy_scores_col = db["strategy_scores"]
session_state_col = db["session_state"]

# Initialize Gemini Client for embeddings
try:
    if settings.GEMINI_API_KEY:
        genai_client = genai.Client(api_key=settings.GEMINI_API_KEY)
    else:
        genai_client = genai.Client()
except Exception as e:
    logger.warning(f"Failed to initialize google-genai client: {e}. Fallback to mock embedding will be used.")
    genai_client = None

def get_embedding(text: str) -> list[float]:
    """Generates a 768-dim vector embedding using text-embedding-004.
    
    If the API call fails or is unconfigured, returns a deterministic mock vector.
    """
    if genai_client:
        try:
            response = genai_client.models.embed_content(
                model="text-embedding-004",
                contents=text
            )
            if response.embeddings and len(response.embeddings) > 0:
                return response.embeddings[0].values
        except Exception as e:
            logger.warning(f"Google GenAI embedding API failed: {e}. Falling back to mock embedding.")
            
    # Deterministic mock fallback (768 dimensions)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    mock_vec = []
    for i in range(768):
        # Generate value between -1.0 and 1.0 based on hash and index
        val = ((h[i % 32] + i) % 256) / 128.0 - 1.0
        mock_vec.append(val)
    return mock_vec

def get_db():
    return db

def sanitize_for_mongo(obj):
    """Recursively converts sets to lists and ensures BSON compatibility."""
    if isinstance(obj, dict):
        return {k: sanitize_for_mongo(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_mongo(x) for x in obj]
    elif isinstance(obj, (set, tuple)):
        return [sanitize_for_mongo(x) for x in obj]
    return obj
