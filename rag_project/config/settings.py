"""
Configuration settings for RAG system
All project settings are centralized here
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Load environment variables from .env file
load_dotenv(PROJECT_ROOT / ".env")

# ==================== API Keys ====================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# ==================== LLM Provider ====================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

# ==================== Embedding Settings ====================
USE_OPENAI_EMBEDDINGS = False
GOOGLE_EMBEDDING_MODEL = "models/text-embedding-004"
EMBEDDING_DIMENSION = 768

# ==================== Text Processing Settings ====================
CHUNK_SIZE = 250
CHUNK_OVERLAP = 100

# ==================== Vector Store Settings ====================
CHROMA_DB_PATH = str(CHROMA_DB_DIR / "chroma_db_en")
COLLECTION_NAME = "documents"

# ==================== Retrieval Settings ====================
TOP_K_RESULTS = 5

# ==================== Generation Settings ====================
LLM_MODELS = {
    "openai": "gpt-3.5-turbo",
    "anthropic": "claude-3-sonnet-20240229",
    "gemini": "gemini-2.5-flash"
}
LLM_MODEL = LLM_MODELS.get(LLM_PROVIDER, "gemini-2.5-flash")
LLM_TEMPERATURE = 0.7
MAX_TOKENS = 500

# ==================== API Settings ====================
API_HOST = "0.0.0.0"
API_PORT = 8000

# ==================== Validation ====================
def validate_settings():
    """Validate that required settings are present"""
    # Create necessary directories
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    if LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY must be set in .env file when using OpenAI")
    elif LLM_PROVIDER == "anthropic" and not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY must be set in .env file when using Anthropic")
    elif LLM_PROVIDER == "gemini" and not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY must be set in .env file when using Gemini")
    
    print("✅ Settings loaded successfully!")
    print(f"   - Project Root: {PROJECT_ROOT}")
    print(f"   - Data Directory: {DATA_DIR}")
    print(f"   - ChromaDB Path: {CHROMA_DB_PATH}")
    print(f"   - LLM Provider: {LLM_PROVIDER}")
    print(f"   - LLM Model: {LLM_MODEL}")

if __name__ == "__main__":
    validate_settings()