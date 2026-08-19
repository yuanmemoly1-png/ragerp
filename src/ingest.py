"""文档加载与切分：把 knowledge_base.md 按二级标题（## ）切分为独立知识块。"""
from pathlib import Path


def load_markdown_blocks(path: str):
    """读取 Markdown，按 `## ` 标题切分。

    返回 [(title, content), ...]，每个块为一条可检索的知识单元。
    """
    text = Path(path).read_text(encoding="utf-8")
    blocks = []
    current_title = "通用规则"
    current_lines = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_lines:
                blocks.append((current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            continue  # 跳过文档主标题
        else:
            current_lines.append(line)
    if current_lines:
        blocks.append((current_title, "\n".join(current_lines).strip()))
    return [(t, c) for t, c in blocks if c]
