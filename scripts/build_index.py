"""构建检索索引并自检。用法：python scripts/build_index.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_pipeline import RAGAssistant


def main():
    print("加载知识库并构建检索索引...")
    assistant = RAGAssistant()
    print(f"知识库分块数：{len(assistant.docs)}")
    print(f"检索模式：{assistant.retriever.__class__.__name__}")

    print("\n===== 检索自检 =====")
    for q in ["破产的判定条件是什么？", "长期贷款额度怎么算？", "怎么投广告竞单？", "所有者权益怎么计算？"]:
        hits = assistant.retrieve(q, 3)
        print(f"\nQ: {q}")
        for doc, score in hits:
            title = doc.split("】")[0].lstrip("【")
            print(f"  - [{score:.4f}] {title}")


if __name__ == "__main__":
    main()
