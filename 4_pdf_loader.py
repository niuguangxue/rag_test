"""
04 · 加载 PDF：把一份 PDF 变成 LangChain 的 Document 列表

前面 1/2/3 号脚本读的都是 docs/ 下的 .md 纯文本，直接 open().read() 就行。
真实项目里语料大多是 PDF，这一号就解决"PDF → 可切块的文本"这一段。

核心只有三行：
    reader = PdfReader(path)          # 打开 PDF
    page.extract_text()               # 抽出这一页的文字
    Document(page_content=..., metadata=...)   # 包成 LangChain 的标准容器

Document 是什么？就是一个带标签的字符串：
    page_content : 正文
    metadata     : 一份字典，随便塞，检索时可以用来过滤、也能用来标注出处

装依赖：pip install pypdf
    （LangChain 官方的 PyPDFLoader 在 langchain-community 里，底层用的也是 pypdf，
      为了少装一个大包，这里直接调用 pypdf）

跑法：
    .venv/bin/python 4_pdf_loader.py                      # 用自带样例
    .venv/bin/python 4_pdf_loader.py ~/Downloads/xx.pdf   # 传自己的文件
"""

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DEFAULT_PDF = Path(__file__).parent / "docs" / "rag入门样例.pdf"


def load_pdf(path: Path) -> list[Document]:
    """一份 PDF → 一页一个 Document。"""
    reader = PdfReader(str(path))
    source = Path(path).name
    total = len(reader.pages)

    docs: list[Document] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()

        # 关键的一步检查：扫描件（图片版 PDF）抽出来是空字符串
        if not text:
            print(f"  [跳过] 第 {i + 1} 页没抽到文字，可能是扫描件")
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": source,   # 哪份文件
                    "page": i + 1,      # 第几页（从 1 数，给人看）
                    "total_pages": total,
                },
            )
        )
    return docs


def main() -> None:
    pdf = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf.exists():
        print(f"文件不存在：{pdf}")
        return

    # ---------- 第一步：加载 ----------
    print(f"读取：{pdf.name}")
    pages = load_pdf(pdf)
    chars = sum(len(d.page_content) for d in pages)
    print(f"  → {len(pages)} 页有文字，共 {chars} 字，平均每页 {chars // max(len(pages), 1)} 字")

    if not pages:
        print("整份 PDF 都没抽到文字，需要走 OCR，本次跳过")
        return

    # 看一眼第一个 Document 长什么样
    first = pages[0]
    print("\n【第 1 页的 Document】")
    print(f"  正文前 60 字：{first.page_content[:60]}...")
    print(f"  metadata     ：{first.metadata}")

    # ---------- 第二步：切块 ----------
    # split_documents 和 split_text 的区别：前者吃 Document 列表、吐 Document 列表，
    # 并且会把每个原 Document 的 metadata 原样复制到它切出来的每个块上。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=60,
        separators=["\n\n", "\n", "。", "；", "，", " "],
    )
    chunks = splitter.split_documents(pages)

    print(f"\n切块：{len(pages)} 页 → {len(chunks)} 块")
    print(f"  块长度：{[len(c.page_content) for c in chunks]}")

    # 验证 metadata 有没有跟着走
    print("\n【切块后 metadata 还在不在】")
    for c in chunks[:3]:
        print(f"  第{c.metadata['page']}页 的块，来自 {c.metadata['source']}：{c.page_content[:24]}...")

    # 同一页切出来的块，metadata 完全一样 —— 这正是"答案能溯源到第几页"的基础。
    # 后面接向量库时，metadata 会一起存进去，检索命中后就能print出处。
    print("\n【完整的一块长这样】")
    c = chunks[1]
    print(f"  metadata: {c.metadata}")
    print(f"  正文:\n    {c.page_content}")


if __name__ == "__main__":
    main()
