# CommGraphRAG-MVP

通信领域 GraphRAG 问答系统 MVP。项目面向 3GPP 协议、无线通信教材、SCI 论文、专利等 PDF 文档，实现上传、解析、分块、向量入库、通信实体关系抽取、Neo4j 知识图谱构建、图谱可视化、GraphRAG 问答，以及与纯向量 RAG 的简单对比。


## MVP 功能

- PDF 上传：`/api/documents/upload`
- PDF 解析：优先调用 MinerU 命令；没有 MinerU 时自动 fallback 到 PyMuPDF/PyPDF 文本解析
- 文本分块：滑窗 chunk + overlap
- 向量库：Milvus collection `comm_chunks`
- 知识图谱：Neo4j 节点 `Document/Chunk/Entity`，关系 `CONTAINS/MENTIONS/RELATED_TO`
- 通信实体抽取：内置规则抽取通信术语；可选 OpenAI-compatible LLM 抽取关系
- GraphRAG 问答：Milvus 向量召回 + Neo4j 图谱邻居扩展 + LLM 生成
- 纯向量 RAG 对比：`mode=vector` 与 `mode=graph`
- 图谱可视化：浏览器打开 `http://localhost:8000`

## 快速启动

### 1. 启动依赖

```bash
docker compose up -d etcd minio milvus neo4j
```

Neo4j 浏览器：`http://localhost:7474`，账号密码默认 `neo4j / commgraphrag123`。

### 2. 创建后端环境

```bash
conda create -n commgraphrag python=3.10 -y
conda activate commgraphrag
pip install -r requirements.txt
cp .env.example .env
```

### 3. 配置模型

`.env` 默认使用 sentence-transformers 本地 embedding。LLM 使用 OpenAI-compatible API，可接火山方舟、OpenAI、通义千问兼容接口等。

```env
OPENAI_API_KEY=你的key
OPENAI_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
CHAT_MODEL=doubao-seed-1-6-250615
```

如果不配置 LLM，系统仍可完成上传、解析、入库、建图、检索，但问答会返回检索上下文摘要而不是大模型答案。

### 4. 启动服务

```bash
uvicorn comm_graphrag.main:app --reload --host 0.0.0.0 --port 8000
```

打开：`http://localhost:8000`

## API 示例

### 上传并建库

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "file=@./docs/3gpp_example.pdf"
```

### GraphRAG 问答

```bash
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"什么是 PRB？它和子载波、时隙有什么关系？", "mode":"graph", "top_k":5}'
```

### 纯向量 RAG 问答

```bash
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"什么是 PRB？", "mode":"vector", "top_k":5}'
```

### 对比 GraphRAG 与 Vector RAG

```bash
curl -X POST "http://localhost:8000/api/qa/compare" \
  -H "Content-Type: application/json" \
  -d '{"question":"SINR、吞吐量和资源分配目标函数之间是什么关系？", "top_k":5}'
```

## 项目结构

```text
CommGraphRAG-MVP/
├── comm_graphrag/
│   ├── main.py
│   ├── api/
│   │   ├── documents.py
│   │   ├── graph.py
│   │   └── qa.py
│   ├── core/
│   │   └── config.py
│   ├── schemas/
│   │   └── dto.py
│   ├── services/
│   │   ├── chunker.py
│   │   ├── embeddings.py
│   │   ├── entity_extractor.py
│   │   ├── graph_store.py
│   │   ├── llm_client.py
│   │   ├── milvus_store.py
│   │   ├── parser.py
│   │   ├── pipeline.py
│   │   └── rag.py
│   └── static/
│       └── index.html
├── data/
│   ├── uploads/
│   └── parsed/
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## 面试展示建议

展示顺序建议：

1. 上传一份 3GPP 或通信论文 PDF。
2. 说明系统自动做 PDF 解析、chunk、embedding 入 Milvus。
3. 展示 Neo4j 图谱：`Document -> Chunk -> Entity -> Entity`。
4. 问一个通信专业问题，例如 “SINR 和 weighted sum rate 在资源分配中如何关联？”
5. 点击“对比检索”，展示 GraphRAG 比纯向量 RAG 多了实体邻居和跨文档关系。

## 注意

这是 MVP，不追求完整 LightRAG 官方库接入，也不包含复杂模型网关、MCP、多 worker 队列和大规模评测。核心目标是跑通通信 PDF 到 GraphRAG 问答的最小闭环。
