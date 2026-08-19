"""大模型调用（OpenAI 兼容 Chat Completions / Embeddings）。"""
import requests

import config


def chat(messages, temperature: float = 0.3) -> str:
    """调用 OpenAI 兼容的 Chat Completions 接口。"""
    if not config.LLM_API_KEY:
        raise RuntimeError("未配置 LLM_API_KEY，请复制 .env.example 为 .env 并填写")
    url = f"{config.LLM_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def embed(text: str):
    """调用 OpenAI 兼容的 Embeddings 接口，返回向量。"""
    if not config.EMBEDDING_API_KEY:
        raise RuntimeError("未配置 EMBEDDING_API_KEY（vector 检索模式需要）")
    url = f"{config.EMBEDDING_BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {config.EMBEDDING_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(
        url, headers=headers, json={"model": config.EMBEDDING_MODEL, "input": text}, timeout=60
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]
