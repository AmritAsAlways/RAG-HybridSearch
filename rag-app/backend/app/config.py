from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings

# Anchor to this file's location, not the process's cwd -- some MCP clients
# (e.g. Claude Desktop on Windows) don't reliably launch the process with
# the "cwd" you configured, so relative paths like "./data" would otherwise
# land in whatever directory the client happened to start in.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _BACKEND_ROOT / "data"


class Settings(BaseSettings):
    """Central config. Everything is env-overridable (see .env.example)."""

    embedding_provider: str = "sentence-transformers"  # or "openai"
    embedding_model: str = "all-MiniLM-L6-v2"

    chunk_size: int = 500
    chunk_overlap: int = 50

    top_k: int = 5
    rrf_k: int = 60  # standard RRF constant

    data_dir: str = str(_DEFAULT_DATA_DIR)
    chroma_dir: str = str(_DEFAULT_DATA_DIR / "chroma")
    bm25_index_path: str = str(_DEFAULT_DATA_DIR / "bm25_index.json")
    documents_meta_path: str = str(_DEFAULT_DATA_DIR / "documents.json")

    openai_api_key: Optional[str] = None

    # MCP server transport (used only by app/mcp/mcp_server.py)
    mcp_transport: str = "stdio"          # "stdio" | "streamable-http" | "sse"
    mcp_host: str = "127.0.0.1"           # only used for http/sse transports
    mcp_port: int = 8001                  # only used for http/sse transports

    class Config:
        # Absolute path so .env loads correctly regardless of the process's
        # actual working directory.
        env_file = str(_BACKEND_ROOT / ".env")


settings = Settings()

# Ensure data dirs exist on import
Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)
