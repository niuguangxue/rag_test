"""3 · 用 LangChain 的封装写 RAG（最小例子）

前面两个文件是手写的：切分、算余弦、拼提示词，一百多行。
LangChain 的封装把这套流程拆成了几个可替换的部件，拼起来只剩二十来行。

四个部件（记住这四个就够了）：
    Embeddings      文字 → 向量。接口就两个方法：embed_documents / embed_query
    VectorStore     存向量、按相似度查。这里用 InMemoryVectorStore（内存里暴力比余弦）
    Retriever       VectorStore 的查询外壳，统一 invoke(问题) → 文档列表
                    （换成 BM25、换成 Milvus，上层代码都不用改）
    TextSplitter    切块，RecursiveCharacterTextSplitter 按分隔符从粗到细切

拼装用 LCEL 管道（LangChain v1 里没有 langchain.chains 了，
老的 create_retrieval_chain 已移除，官方推荐直接用管道组合）：

    {"context": retriever | 拼成一坨文本, "question": 原样透传} | prompt | model | 解析

关键前提：豆包的嵌入接口是 /embeddings/multimodal，不是标准 /embeddings，
所以得自己包一个 Embeddings 子类接进去——这也是 LangChain 最实际的用法：
接口对不上就包一层，包完之后所有 LangChain 组件都能用。

跑法：
    .venv/bin/python 3_rag_langchain.py
"""
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOC_DIR = Path(__file__).parent / "docs"
CACHE = Path(__file__).parent / "emb_cache.json"       # 和 2_rag_vector.py 共用缓存
EMB_MODEL = "doubao-embedding-vision-251215"
BASE = "https://ark.cn-beijing.volces.com/api/v3"


# ========== 1. 把豆包嵌入接口包装成 LangChain 的 Embeddings ==========
class DoubaoEmbeddings(Embeddings):
    """只需要实现两个方法，就能接进 LangChain 的任何向量库。"""

    def __init__(self):
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.calls = 0

    @staticmethod
    def _key(t):
        return hashlib.sha1(f"{EMB_MODEL}:{t}".encode()).hexdigest()

    def _call(self, text):
        body = {"model": EMB_MODEL, "input": [{"type": "text", "text": text}]}
        req = urllib.request.Request(
            f"{BASE}/embeddings/multimodal",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.environ['DOUBAO_API_KEY1']}"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["data"]["embedding"]

    def embed_documents(self, texts):                  # 建库时调用
        todo = [t for t in texts if self._key(t) not in self.cache]
        if todo:
            with ThreadPoolExecutor(max_workers=4) as pool:
                vecs = list(pool.map(self._call, todo))    # 该接口不支持批量，只能并发单条
            self.calls += len(todo)
            for t, v in zip(todo, vecs):
                self.cache[self._key(t)] = v
            CACHE.write_text(json.dumps(self.cache))
        return [self.cache[self._key(t)] for t in texts]

    def embed_query(self, text):                       # 查询时调用
        return self.embed_documents([text])[0]


# ========== 2. 装文档、切块 ==========
embeddings = DoubaoEmbeddings()
pages = [Document(page_content=f.read_text(encoding="utf-8"),
                  metadata={"source": f.name}) for f in sorted(DOC_DIR.glob("*.md"))]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=60,
    separators=["\n\n", "\n", "。", "；", "，", " "],   # 中文：先从段落切，实在不行再切到逗号
)
chunks = splitter.split_documents(pages)

# ========== 3. 建向量库 + 检索器 ==========
store = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 3})

# ========== 4. 提示词 + 模型 ==========
model = ChatOpenAI(
    model="doubao-seed-2-1-lite-260915",
    base_url=BASE,
    api_key=os.environ.get("DOUBAO_API_KEY1"),
    temperature=0,
)

prompt = ChatPromptTemplate.from_template(
    """只根据下面的资料回答问题。
1. 用 [编号] 标出依据来自哪一段；
2. 资料里没有的，直接回答「资料中未提及」；
3. 中文，三句话以内。

资料：
{context}

问题：{question}"""
)


def format_docs(docs):
    return "\n\n".join(f"[{i + 1}] （{d.metadata['source']}）{d.page_content}"
                       for i, d in enumerate(docs))


# ========== 5. 拼链（这一行就是 RAG） ==========
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

if __name__ == "__main__":
    print(f"文档 {len(pages)} 篇 → Document {len(chunks)} 块（LangChain 切块器）"
          f"｜新建向量 {embeddings.calls} 条，缓存 {len(embeddings.cache)} 条")

    for q in ["LangGraph 里 reducer 是干什么的？",
              "checkpointer 和 store 有什么区别？",
              "豆包 seed 模型一百万 token 多少钱？"]:
        print("\n" + "=" * 70)
        print("问题：", q)

        # 检索单独跑一次，方便看清"递给模型的到底是什么"
        hits = retriever.invoke(q)
        for i, dd in enumerate(hits, 1):
            print(f"  [{i}] {dd.metadata['source']}  {dd.page_content[:36]}…")

        print("--- 回答 ---")
        print(chain.invoke(q))
