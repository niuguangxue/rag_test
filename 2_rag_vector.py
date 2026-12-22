"""2 · RAG（向量检索版）

和 1 号文件的唯一区别：检索器从 BM25 换成向量余弦。
切分、拼提示词、生成逻辑完全一样 —— 这就是「检索层可替换」的意义。

一条链路上的四个环节：
    docs/*.md  ──切分──>  chunks  ──向量化──>  vectors + 缓存
                                                  │
    用户问题 ──向量化──> 问题向量 ──余弦相似度────┘──> top-k 块 ──拼提示词──> 大模型 ──> 答案

豆包向量模型的三个实测事实（照这几个坑写代码，别踩）：
  1. 端点不是 /embeddings，是 /embeddings/multimodal
     （普通 /embeddings 会报 does not support this api）
  2. 每次只能传 1 段文本：一次传 2 段只返回 1 个向量，不会报错，静默丢数据
     → 所以下面用线程池并发调用，而不是批量
  3. 维度 2048。相关性参考：同一话题 ≈0.5，无关 ≈0.2，所以阈值不能照抄 OpenAI 的经验

跑法：
    .venv/bin/python 2_rag_vector.py
首次运行会调 15 次接口建缓存（约 10 秒），之后直接读 emb_cache.json。
"""
import hashlib                              # 给每段文本算指纹，当缓存 key
import json                                 # 读写缓存、拼请求体
import math                                 # 算余弦要开根号
import os                                   # 读环境变量里的密钥
import re                                   # 按空行切段落
import time                                 # 重试时的退避等待
import urllib.error                         # 捕获 HTTPError（区分 4xx / 5xx）
import urllib.request                       # 手写 HTTP 请求：豆包嵌入不是标准接口，用 SDK 反而不方便
from concurrent.futures import ThreadPoolExecutor   # 并发调接口，绕过"一次只能传一条"的限制
from pathlib import Path

from langchain_openai import ChatOpenAI     # 生成用 LangChain；豆包兼容 OpenAI 协议，所以套这个壳

DOC_DIR = Path(__file__).parent / "docs"
CACHE = Path(__file__).parent / "emb_cache.json"   # 向量缓存落盘，避免重复花钱
CHUNK_SIZE, OVERLAP, TOP_K = 300, 60, 3     # 每块字数 / 相邻块重叠字数 / 检索取前几名
EMB_MODEL = "doubao-embedding-vision-251215"       # 实测唯一可用的嵌入模型
BASE = "https://ark.cn-beijing.volces.com/api/v3"  # 方舟（豆包）的统一入口

# 生成模型：只管"读资料写答案"，不参与检索
model = ChatOpenAI(
    model="doubao-seed-2-1-lite-260915",
    base_url=BASE,
    api_key=os.environ.get("DOUBAO_API_KEY1"),   # 密钥只放在 ~/.zshrc，不在代码里
    temperature=0,                              # 问答场景要稳定可复现，不要发挥
)


# =========================================================
# 切分（与 1 号文件同一套，保证对比公平）
# =========================================================
def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """把一篇 md 切成若干块，尽量在段落边界上切。

    策略：贪心地往 buf 里塞段落，塞不下就先把 buf 收成一个块，
    再处理"单段就比 size 还长"的极端情况（只能硬切）。
    """
    # 第 1 步：按空行切开，得到段落列表（strip 掉空白，丢掉空段）
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""                    # chunks 是成品，buf 是当前正在攒的这一块
    for p in paras:
        # 情况 A：这段塞得进当前 buf（+1 是补上换行符的宽度）
        if len(buf) + len(p) + 1 <= size:
            buf = f"{buf}\n{p}" if buf else p
        else:
            # 情况 B：塞不进 → 先把 buf 封口入库
            if buf:
                chunks.append(buf)
            # 情况 C：这一段自己就超长，窗口式硬切，靠 overlap 保留上下文衔接
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap:]      # 往后挪 size-overlap，重叠部分仍留在下一块开头
            # 硬切完还剩一截，把它接到上一块的尾部重叠上，作为新 buf 的开头
            # ⚠️ 坑：当 overlap=0 时这一行会退化成 chunks[-1][-0:] == 整串，
            #    块会越切越大（实测 104→195→272→360→518 字）。安全写法：
            #    tail = chunks[-1][-overlap:] if overlap > 0 and chunks else ""
            buf = chunks[-1][-overlap:] + "\n" + p if chunks else p
    if buf:                                 # 收尾：最后没封口的那一块
        chunks.append(buf)
    return chunks


def load_docs():
    """读全部 md → 切成块 → 每条记成 (块ID, 文件名, 正文) 三元组。

    块ID 形如 "03_记忆与检查点#2"，后面打印命中结果时一眼能看出出处。
    """
    items = []
    # 文档做个排序，然后开始切分片段
    for f in sorted(DOC_DIR.glob("*.md")):  # sorted 保证每次跑的顺序一致，结果可复现
        for i, c in enumerate(split_text(f.read_text(encoding="utf-8"))):
            items.append((f"{f.stem}#{i}", f.name, c))
    return items


# =========================================================
# 向量化：单条调用 + 磁盘缓存
# =========================================================
def _call_api(text):
    """调一次豆包嵌入接口，返回 2048 维向量（list[float]）。

    不用 openai SDK 的原因：这个端点的请求/响应结构是豆包自己的
    （input 要写成 [{"type": "text", "text": ...}]），手写 request 反而更直白。
    """
    body = {"model": EMB_MODEL, "input": [{"type": "text", "text": text}]}
    req = urllib.request.Request(
        f"{BASE}/embeddings/multimodal",             # 注意：不是 /embeddings
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['DOUBAO_API_KEY1']}",
        },
    )
    for attempt in range(3):                  # 简单重试：网络抖动不该毁掉整次运行
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                # 响应里向量在 data.embedding（不是 data[0].embedding，这是单条接口的特点）
                return json.loads(r.read())["data"]["embedding"]
        except urllib.error.HTTPError as e:
            # 4xx 是请求本身错了（参数、密钥、额度），重试也没用 → 立刻抛
            # 5xx 是服务端临时故障 → 指数退避 1s、2s 后再试，第 3 次还失败就抛
            if e.code < 500 or attempt == 2:
                raise
            time.sleep(2 ** attempt)


class Embedder:
    """带磁盘缓存的向量化器。

    缓存结构：{sha1(模型名 + ":" + 文本): 向量}
    把模型名算进 key 是关键 —— 哪天换了嵌入模型，旧向量自动失效，
    不会出现"两个不同模型的向量混在一个库里算余弦"这种灾难。
    """

    def __init__(self, cache_path: Path = CACHE):
        self.cache_path = cache_path
        # 缓存文件存在就直接读进内存（整个 dict），不存在就从空开始
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.calls = 0                       # 统计这一轮真正调了几次接口（用来印在输出里）

    def _key(self, text):
        # sha1 而不是直接用文本：文本可能很长，而且中文当 key 不好读、占空间
        return hashlib.sha1(f"{EMB_MODEL}:{text}".encode()).hexdigest()

    def embed_many(self, texts):
        """批量向量化，但内部只对"缓存里没有的"发请求。"""
        todo = [t for t in texts if self._key(t) not in self.cache]
        if todo:                             # 只有缓存里没有的才真正调接口
            # 接口不支持批量 → 用 4 个线程并发单条调用，把 15 次串行压到几个往返
            with ThreadPoolExecutor(max_workers=4) as pool:
                vecs = list(pool.map(_call_api, todo))   # map 保持顺序，与 todo 一一对应
            self.calls += len(todo)
            for t, v in zip(todo, vecs):
                self.cache[self._key(t)] = v
            self.cache_path.write_text(json.dumps(self.cache))   # 立刻落盘，中断也不白跑
        # 最后按调用方传入的顺序，从缓存里逐个取出来返回
        return [self.cache[self._key(t)] for t in texts]

    def embed(self, text):
        """单条向量化的便捷封装（查问题时用）。"""
        return self.embed_many([text])[0]


# =========================================================
# 向量检索
# =========================================================
def cosine(a, b):
    """余弦相似度：两个向量夹角的余弦，只看方向不看长度。

    值域 [-1, 1]，越大越相似。+1e-9 是防止零向量导致除零。
    """
    dot = sum(x * y for x, y in zip(a, b))          # 点积
    na = math.sqrt(sum(x * x for x in a))           # a 的模长
    nb = math.sqrt(sum(y * y for y in b))           # b 的模长
    return dot / (na * nb + 1e-9)


class VectorRetriever:
    """最朴素的向量检索器：全部算一遍余弦，排序取前 k。

    没有索引、没有 ANN（近似最近邻）—— 15 个块的数据量，
    暴力扫一遍就是最优解；上千块之后才需要考虑 FAISS / Milvus。
    """

    def __init__(self, items, embedder):
        self.items = items
        self.embedder = embedder
        # 建库：把所有块一次性向量化（首次调接口，之后就吃缓存）
        self.vecs = embedder.embed_many([c for _, _, c in items])

    def search(self, query, k=TOP_K):
        """返回 [(相似度, 块ID, 文件名, 正文), ...]，按相似度降序。"""
        qv = self.embedder.embed(query)                    # 问题也要向量化，且必须用同一个模型
        scored = [(cosine(qv, v), i) for i, v in enumerate(self.vecs)]
        scored.sort(reverse=True)                          # 元组比较：先比分数，分数相同再比下标
        return [(s, *self.items[i]) for s, i in scored[:k]]


# =========================================================
# 生成（提示词与 1 号文件保持一致）
# =========================================================
# 提示词里三条规则各自对应一个真实需求：
#   1 标编号  → 可溯源，用户能核对答案出自哪段
#   2 允许拒答 → 治幻觉。BM25 和向量都会"硬凑"出 top-k，哪怕全不相关
#   3 限三句   → 控制篇幅，也逼模型别绕
PROMPT = """只根据下面的资料回答问题。
规则：
1. 答案里用 [编号] 标出依据来自哪一段；
2. 资料里没有的，直接回答「资料中未提及」，不要自己编；
3. 用中文，三句话以内。

资料：
{context}

问题：{question}"""


def answer(question, hits):
    """把检索到的块拼成 context，喂给模型。"""
    # 每块前面加 [序号] 和来源文件名，模型才能照着编号引用
    # hits 的元素是 (score, cid, src, txt)，这里用 _ 忽略掉用不上的 score
    context = "\n\n".join(f"[{i + 1}] （{src}）{txt}" for i, (_, _, src, txt) in enumerate(hits))
    return model.invoke(PROMPT.format(context=context, question=question)).content


# =========================================================
if __name__ == "__main__":
    # 先切分文档
    items = load_docs()
    # todo
    embedder = Embedder()                   # 缓存器：读 emb_cache.json（1 号不产生缓存，这里自己攒）
    # 再做向量化输出
    retriever = VectorRetriever(items, embedder)
    # calls>0 说明有新文本（首跑，或改了 docs），否则纯命中缓存、零接口开销
    print(f"切分 {len(items)} 块，本次新建向量 {embedder.calls} 条，缓存共 {len(embedder.cache)} 条，"
          f"维度 {len(retriever.vecs[0])}")

    questions = [
        "LangGraph 里 reducer 是干什么的？",
        "checkpointer 和 store 有什么区别？",
        "豆包 seed 模型一百万 token 多少钱？",     # 资料里没有，用来验证"会不会硬编答案"
    ]

    for q in questions:
        print("\n" + "=" * 70)
        print("问题：", q)
        hits = retriever.search(q, TOP_K)
        print("--- 检索结果（余弦相似度）---")
        # 分数只用于同一批内部排序，不要跨 query 定阈值
        for rank, (score, cid, src, txt) in enumerate(hits, 1):
            print(f"[{rank}] cos={score:.4f}  {cid}  {txt[:38].replace(chr(10), ' ')}…")
        print("--- 回答 ---")
        print(answer(q, hits))
