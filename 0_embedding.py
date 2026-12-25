"""0 · Embedding 最小例子

只做一件事：把一句话变成一串数字，然后看"意思近的话，数字也近"。

不切分、不建库、不生成，就是最裸的一层：
    文字 ──嵌入模型──> 2048 个浮点数

跑法：
    .venv/bin/python 0_embedding.py

豆包嵌入有两个必须知道的脾气（后面写 RAG 时会踩）：
  1. 端点是 /embeddings/multimodal，不是 /embeddings
  2. 一次只能传一条：传 2 条只回 1 条向量，还不报错，静默丢数据
"""
import json
import math
import os
import urllib.request

BASE = "https://ark.cn-beijing.volces.com/api/v3"
EMB_MODEL = "doubao-embedding-vision-251215"

# 五句大白话，故意让它们成两组：前两句讲同一件事，中间一句无关，后两句是另一件事
SENTENCES = [
    "今天北京下雨，出门记得带伞",
    "外面在下雨，你别忘了拿雨伞",
    "红烧肉要先焯水再小火慢炖",
    "我的手机没电了，得找个充电器",
    "手机电量见底，需要充电",
]


def embed(text: str) -> list[float]:
    """一句话 → 2048 维向量。"""
    body = json.dumps({
        "model": EMB_MODEL,
        "input": [{"type": "text", "text": text}],   # 注意是数组里放对象，不是直接放字符串
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/embeddings/multimodal",
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ['DOUBAO_API_KEY1']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["data"]["embedding"]        # 向量就藏在 data.data.embedding 里


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度：只比方向，不比长度。范围 -1 ~ 1，越大越像。"""
    dot = sum(x * y for x, y in zip(a, b))
    # dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + ... + a[2047]*b[2047]
    # zip(a, b)：把两个列表逐位置配对，产出 `(a[0], b[0])`、`(a[1], b[1])`…，就像把两条拉链齿咬合在一起。
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm
# a = (3, 4)        # sum(x*x) = 9+16 = 25  → sqrt = 5
# b = (0.6, 0.8)    # sum(y*y) = 0.36+0.64 = 1 → sqrt = 1
# dot = 3*0.6 + 4*0.8   # = 1.8 + 3.2 = 5.0
# norm = 5 * 1 = 5.0
# dot / norm = 5.0 / 5.0 = 1.0     # 余弦为 1，方向完全一致

# 1. 逐句向量化（5 次接口调用）
vectors = [embed(s) for s in SENTENCES]
# vectors = [
#     embed("今天北京下雨，出门记得带伞"),   # 这就是 vectors[0]
#     embed("外面在下雨，你别忘了拿雨伞"),   # vectors[1]
#     embed("红烧肉要先焯水再小火慢炖"),     # vectors[2]
#     embed("我的手机没电了，得找个充电器"), # vectors[3]
#     embed("手机电量见底，需要充电"),       # vectors[4]
# ]

# 2. 看一眼向量长什么样
print(f"维度 = {len(vectors[0])}")
# 给每句话打一张 2048 项的评分表，每项打一个分，只是这 2048 个评分项没有名字。
# 不像 “情感”“长度”“是否疑问” 这类能看懂的标签，
# 模型自己学出来的是什么，人读不出来。你能看到的只有 2048 个浮点数。
print(f"前 6 个数字 = {[round(x, 4) for x in vectors[0][:6]]}")
print(f"向量长度（模）= {math.sqrt(sum(x * x for x in vectors[0])):.4f}")
# 各个维度的平方 的和，开平方，就是向量长度（模长），约 1 就是归一化的，不是 1 就得自己先除一遍。
print()

# 3. 两两相似度矩阵：行和列都是那五句话
print("两两余弦相似度")
print("      " + "".join(f"  第{j+1}句" for j in range(len(SENTENCES))))
# enumerate 遍历列表时，同时拿到 “序号” 和 “元素”。
# 矩阵的行和列是同一组数据，所以 i 和 j 一样。两层循环，外层是行，内层是列。
for i, vi in enumerate(vectors):
    row = "".join(f"  {cosine(vi, vj):.3f}" for vj in vectors)
    print(f"第{i+1}句{row}")
print()

# 4. 拿一句新问题去找最像的
query = "外面下雨了"
qv = embed(query)
ranked = sorted(
    ((cosine(qv, v), s) for v, s in zip(vectors, SENTENCES)),
    reverse=True,                              # 分数放元组第一位，排序才按分数走
)
print(f"提问：{query}")
for score, s in ranked:
    print(f"  {score:.4f}  {s}")
