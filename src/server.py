"""FastAPI 服务。启动：python -m src.server，然后访问 http://127.0.0.1:8000/docs"""
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.rag_pipeline import RAGAssistant

app = FastAPI(title="ERP沙盘规则问答助手", description="企业经营沙盘模拟竞赛规则智能问答（RAG）", version="1.0.0")
assistant = RAGAssistant()


class QARequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class QAResponse(BaseModel):
    answer: str
    sources: List[str]


@app.get("/health")
def health():
    return {"status": "ok", "retrieval": assistant.retriever.__class__.__name__}


@app.post("/qa", response_model=QAResponse)
def qa(req: QARequest):
    answer, sources = assistant.answer(req.question, req.top_k)
    return QAResponse(answer=answer, sources=sources)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
