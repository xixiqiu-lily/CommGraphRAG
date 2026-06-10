# CommGraphRAG · 通信领域 GraphRAG 问答系统 MVP+

面向无线通信专业知识检索场景的轻量级 GraphRAG 问答系统。系统支持上传 3GPP 协议、无线通信教材、SCI 论文、专利 PDF，自动完成文档解析、文本分块、向量入库、通信实体关系抽取、Neo4j 知识图谱构建、图谱可视化、GraphRAG 问答，以及与纯向量 RAG 的简单对比评测。

## 1. 功能闭环

```text
通信 PDF
  → PDF 解析：MinerU 可选，默认 PyMuPDF / pypdf 兜底
  → 文本分块：chunk + overlap
  → 本地 embedding：默认 hashing embedding，避免 HuggingFace 网络依赖
  → Milvus：向量存储与相似度检索
  → 规则 + LLM：通信实体与关系三元组抽取
  → Neo4j：知识图谱写入与邻居扩展
  → GraphRAG：向量召回 + 图谱关系扩展 + LLM 生成答案
  → Vector RAG：纯向量检索基线
  → 20 题小型问答评测 + CSV 人工评分表
```

## 2. 相比基础 MVP 的增强点

1. **PDF 去重机制**：基于 PDF 内容 SHA1 生成 `document_id`，相同 PDF 重复上传会自动跳过，不再重复写入 Milvus 和 Neo4j。
2. **20 个通信问答测试集**：覆盖 SINR、PRB、QoS、MIMO、干扰协调、网络切片、资源分配、MINLP、GraphRAG 等主题。
3. **GraphRAG vs Vector RAG 评测**：支持运行小型对比评测，生成关键词覆盖率和 CSV 人工评分表。
4. **规则 + LLM 三元组抽取**：规则抽取保证稳定；配置 OpenAI-compatible API 后，额外调用 LLM 抽取实体关系三元组。
5. **完整 README 与工程说明**：包含架构、启动、接口、评测、简历表达。

## 3. 项目结构

```text
CommGraphRAG-MVP/
├── comm_graphrag/
│   ├── main.py
│   ├── api/
│   │   ├── documents.py
│   │   ├── graph.py
│   │   ├── qa.py
│   │   └── evaluation.py
│   ├── services/
│   │   ├── parser.py
│   │   ├── chunker.py
│   │   ├── embeddings.py
│   │   ├── milvus_store.py
│   │   ├── entity_extractor.py
│   │   ├── graph_store.py
│   │   ├── rag.py
│   │   ├── llm_client.py
│   │   ├── pipeline.py
│   │   └── evaluator.py
│   └── static/index.html
├── data/evaluation/
│   ├── comm_qa_eval.json
│   └── manual_scoring_template.csv
├── scripts/
│   ├── reset_stores.py
│   └── run_eval.py
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## 4. 启动步骤

### 4.1 启动 Milvus + Neo4j

```bash
cd CommGraphRAG-MVP

docker compose up -d etcd minio milvus neo4j

docker ps
```

正常应看到：

```text
comm-etcd
comm-minio
comm-milvus
comm-neo4j
```

### 4.2 创建 Python 环境

```bash
conda create -n commgraphrag python=3.10 -y
conda activate commgraphrag
pip install -r requirements.txt
```

### 4.3 配置环境变量

```bash
cp .env.example .env
nano .env
```

如果使用火山方舟 Ark，配置示例：

```env
OPENAI_API_KEY=ark-你的真实key
OPENAI_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
CHAT_MODEL=doubao-1-5-lite-32k-250115
ENABLE_LLM_RELATION_EXTRACTION=true
```

如果不配置 `OPENAI_API_KEY`，系统仍可完成上传、分块、入库、图谱构建和检索，但回答会退化为检索上下文摘要，LLM 三元组抽取也会自动关闭。

### 4.4 启动后端

```bash
uvicorn comm_graphrag.main:app --reload --host 0.0.0.0 --port 8000
```

浏览器打开：

```text
http://localhost:8000
```

## 5. API 说明

### 上传 PDF

```text
POST /api/documents/upload
```

返回字段：

```json
{
  "document_id": "doc_xxx",
  "filename": "xxx.pdf",
  "chunks": 5,
  "entities": 58,
  "relations": 47,
  "duplicate": false,
  "llm_triples": 12,
  "message": "上传、解析、入库、建图完成"
}
```

如果重复上传相同 PDF：

```json
{
  "duplicate": true,
  "message": "检测到相同 PDF 内容，已跳过去重，未重复写入 Milvus 和 Neo4j"
}
```

### GraphRAG / Vector RAG 问答

```text
POST /api/qa/ask
```

请求体：

```json
{
  "question": "SINR、干扰和资源分配目标函数之间是什么关系？",
  "mode": "graph",
  "top_k": 5
}
```

### 对比问答

```text
POST /api/qa/compare
```

### 图谱快照

```text
GET /api/graph/snapshot?limit=180
```

### 评测集

```text
GET /api/evaluation/questions
POST /api/evaluation/run?limit=20&top_k=5
```

## 6. 运行小型评测

网页中可以点击“运行 GraphRAG vs Vector RAG 评测”。也可以命令行运行：

```bash
python scripts/run_eval.py --limit 20 --top-k 5
```

输出 CSV：

```text
data/evaluation/graphrag_vector_eval_report.csv
```

CSV 中包含：

```text
问题编号、类别、问题、期望关键词、Vector关键词覆盖率、GraphRAG关键词覆盖率、图谱扩展数量、人工评分栏位
```

人工评分建议：

```text
1 分：基本错误或答非所问
2 分：只命中少量关键词，逻辑不完整
3 分：基本正确，但缺少因果链或依据
4 分：正确且较完整，有一定可追溯依据
5 分：答案准确、结构清晰、因果链完整、依据充分
```

## 7. 面试讲法

可以这样介绍：

> 我做了一个通信领域 GraphRAG 问答系统。系统支持上传 3GPP、无线通信论文和专利 PDF，自动解析、分块，并写入 Milvus 向量库。同时，我通过规则和 LLM 结合的方式抽取 SINR、干扰、QoS、功率控制、资源分配等通信实体关系，并写入 Neo4j 构建知识图谱。问答阶段支持纯向量 RAG 和 GraphRAG 两种模式，GraphRAG 会在向量召回后基于图谱做实体邻居扩展，更适合处理通信领域跨概念关联问题。我还设计了 20 个通信问答样例，用于做 GraphRAG 和 Vector RAG 的简单对比评测。

## 8. 简历表达建议

```text
通信领域 GraphRAG 问答系统 | FastAPI, Milvus, Neo4j, LLM API, PDF Parsing
- 构建面向 3GPP 协议、无线通信论文与专利的领域问答系统，支持 PDF 上传、解析、文本分块、向量化入库与检索增强生成。
- 基于 Milvus 实现通信文档向量检索，基于 Neo4j 存储 SINR、干扰、QoS、功率控制、资源分配等领域实体关系，并支持图谱可视化浏览。
- 设计规则 + LLM 的实体关系抽取流程，输出通信知识三元组，提升跨概念问答中的关系召回能力。
- 实现 GraphRAG 与纯向量 RAG 对比模块，并构建 20 题通信问答测试集与人工评分表，用于分析两类检索策略的回答差异。
```

## 9. 注意事项

- 当前默认 embedding 是轻量 hashing embedding，适合本地 MVP 演示；真实部署建议替换为 BGE、Sentence-BERT、OpenAI embedding 或火山 embedding。
- 当前评测是小型人工评测，不要在简历里写“准确率显著优于”这类夸大表述。
- `.env` 不要上传 GitHub，避免 API Key 泄露。
