"""检索增强生成（RAG）主流程：检索 -> 拼装上下文 -> LLM 生成 -> 返回来源。"""
import re

import config
from src import llm as llm_module
from src.ingest import load_markdown_blocks
from src.retriever import BM25Index, VectorIndex

SYSTEM_PROMPT = (
    "你是一名企业经营沙盘模拟竞赛的资深教练。请根据提供的【规则知识库】片段回答学员的问题。\n"
    "要求：\n"
    "1) 只依据知识库内容回答；知识库未覆盖的内容，明确说明“该问题知识库暂未覆盖”；\n"
    "2) 回答简洁、分点、口语化，便于备赛学员理解；\n"
    "3) 涉及数值规则（额度、利率、期限）时，提示以官方规则书为准。"
)

_TITLE_RE = re.compile(r"^【(.+?)】")


class RAGAssistant:
    """加载知识库并对外提供问答能力。"""

    def __init__(self):
        blocks = load_markdown_blocks(config.KB_PATH)
        self.titles = [t for t, _ in blocks]
        self.docs = [f"【{t}】\n{c}" for t, c in blocks]
        if config.RETRIEVAL_MODE == "vector":
            self.retriever = VectorIndex(llm_module.embed)
        else:
            self.retriever = BM25Index()
        self.retriever.build(self.docs)

    def retrieve(self, question: str, top_k: int = None):
        top_k = top_k or config.TOP_K
        return self.retriever.retrieve(question, top_k)

    def answer(self, question: str, top_k: int = None):
        hits = self.retrieve(question, top_k)
        context = "\n\n".join(doc for doc, _ in hits)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【规则知识库】\n{context}\n\n【学员问题】\n{question}"},
        ]
        reply = llm_module.chat(messages)
        sources = []
        for doc, _ in hits:
            m = _TITLE_RE.match(doc)
            sources.append(m.group(1) if m else "知识库")
        return reply, sources
