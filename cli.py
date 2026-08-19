"""命令行问答。用法：
    python cli.py "问题"            # 单次问答
    python cli.py                   # 交互模式（quit 退出）
    python cli.py "问题" --top-k 5  # 指定检索片段数
"""
import argparse

from src.rag_pipeline import RAGAssistant


def print_answer(assistant: RAGAssistant, question: str, top_k):
    answer, sources = assistant.answer(question, top_k)
    print("\n【回答】\n" + answer)
    print("\n【参考来源】")
    for s in sources:
        print("  - " + s)
    print()


def main():
    parser = argparse.ArgumentParser(description="ERP沙盘规则问答助手 - 命令行")
    parser.add_argument("question", nargs="?", help="要提问的问题；不传则进入交互模式")
    parser.add_argument("--top-k", type=int, default=None, help="检索片段数")
    args = parser.parse_args()

    assistant = RAGAssistant()
    if args.question:
        print_answer(assistant, args.question, args.top_k)
        return

    print("进入交互模式，输入 quit 退出。")
    while True:
        q = input("问题> ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit", "退出"):
            break
        print_answer(assistant, q, args.top_k)


if __name__ == "__main__":
    main()
