"""全局配置：从环境变量 / .env 读取。"""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # dotenv 未安装时静默降级
    pass


def _get(name: str, default: str) -> str:
    return os.getenv(name, default)


# ===== 大模型 =====
LLM_BASE_URL = _get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
LLM_API_KEY = _get("LLM_API_KEY", "")
LLM_MODEL = _get("LLM_MODEL", "deepseek-chat")

# ===== 检索 =====
RETRIEVAL_MODE = _get("RETRIEVAL_MODE", "bm25")  # bm25 | vector
TOP_K = int(_get("TOP_K", "3"))

# ===== Embedding（vector 模式）=====
EMBEDDING_BASE_URL = _get("EMBEDDING_BASE_URL", LLM_BASE_URL).rstrip("/")
EMBEDDING_API_KEY = _get("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_MODEL = _get("EMBEDDING_MODEL", "text-embedding-v3")

# ===== 路径 =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.md")
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")
