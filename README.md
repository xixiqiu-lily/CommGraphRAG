# CommGraphRAG · 通信领域 GraphRAG 问答系统 MVP+

CommGraphRAG 是一个面向无线通信领域知识检索与跨文档问答的轻量级 GraphRAG 系统。系统支持上传通信论文、专利、协议文档或技术说明 PDF，自动完成文档解析、文本分块、向量索引、通信实体关系抽取、Neo4j 知识图谱构建、图谱可视化、GraphRAG 问答，以及与纯向量 RAG 的对比评测。

该项目重点关注通信领域中的跨概念关系推理问题，例如：

* 无线电环境地图、频谱预测与动态频谱接入之间的关系；
* GCN、GAT、PPO、Transformer、多头注意力在不同通信任务中的作用差异；
* 干扰、SINR、链路速率、QoS 与资源分配目标之间的因果链；
* 空天地边缘计算中任务 DAG、GAT 编码、PPO 决策和资源分配之间的链路。

---

## 1. 功能闭环

```text
通信 PDF
  → PDF 解析：默认 PyMuPDF / pypdf
  → 文本分块：chunk + overlap
  → 本地 Embedding：默认 hashing embedding，避免 HuggingFace 网络依赖
  → Milvus：向量存储与相似度检索
  → 规则 + LLM：通信实体与关系三元组抽取
  → Neo4j：知识图谱写入与邻居扩展
  → Redis：短期会话 Memory 与异步上传任务状态
  → GraphRAG：向量召回 + 图谱关系扩展 + LLM 生成答案
  → Vector RAG：纯向量检索基线
  → 评测：跨文档通信问答测试集 + 自动评分 + CSV 报告
```

---

## 2. 核心功能

1. **PDF 上传与解析**
   支持通信领域 PDF 文档上传，包括论文、专利、协议、教材或技术说明文档。

2. **文本分块与向量索引**
   将文档切分为带重叠窗口的文本块，并写入 Milvus 向量库。

3. **本地 Hashing Embedding**
   默认使用轻量 hashing embedding，避免本地环境访问 HuggingFace 失败的问题，便于快速部署和演示。

4. **通信实体关系抽取**
   使用规则抽取保证稳定性，并支持接入 OpenAI-compatible LLM API 进行实体关系三元组增强抽取。

5. **Neo4j 知识图谱构建**
   将通信实体和关系写入 Neo4j，用于图谱可视化和 GraphRAG 图上下文扩展。

6. **GraphRAG 问答**
   在向量召回基础上，结合 Neo4j 图谱邻居关系，增强跨概念、跨文档、关系链类问题的回答能力。

7. **Vector RAG 基线对比**
   系统支持纯向量 RAG 与 GraphRAG 的同题对比，便于分析图谱增强的效果。

8. **评测与 CSV 报告**
   内置通信领域跨文档评测集，自动生成 Vector RAG 与 GraphRAG 的对比评分报告。

---

## 3. 技术栈

| 模块        | 技术                                                             |
| --------- | -------------------------------------------------------------- |
| Web 后端    | FastAPI                                                        |
| PDF 解析    | PyMuPDF / pypdf                                                |
| 向量库       | Milvus                                                         |
| 图数据库      | Neo4j                                                          |
| 会话/任务状态   | Redis                                                          |
| Embedding | local-hashing / sentence-transformers / openai-compatible          |
| LLM 接入    | OpenAI-compatible API                                          |
| 前端页面      | HTML / JavaScript                                              |
| 部署依赖      | Docker Compose                                                 |
| 评测输出      | CSV                                                            |

---

## 4. 项目结构

```text
CommGraphRAG/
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
│   │   ├── redis_client.py
│   │   ├── conversation_memory.py
│   │   ├── task_manager.py
│   │   ├── pipeline.py
│   │   └── evaluator.py
│   └── static/
│       └── index.html
├── data/
│   └── evaluation/
│       ├── comm_qa_eval.json
│       ├── graphrag_vector_eval_report.csv
│       └── manual_scoring_template.csv
├── scripts/
│   ├── reset_stores.py
│   └── run_eval.py
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 5. 启动步骤

### 5.1 启动 Redis、Milvus 与 Neo4j

```bash
docker compose up -d redis etcd minio milvus neo4j
docker ps
```

正常情况下应看到：

```text
comm-redis
comm-etcd
comm-minio
comm-milvus
comm-neo4j
```

### 5.2 创建 Python 环境

```bash
conda create -n commgraphrag python=3.10 -y
conda activate commgraphrag
pip install -r requirements.txt
```

### 5.3 配置环境变量

```bash
cp .env.example .env
nano .env
```

OpenAI-compatible API 配置示例：

```env
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
CHAT_MODEL=your-chat-model
ENABLE_LLM_RELATION_EXTRACTION=true
```

Redis 与管理接口安全配置：

```env
REDIS_URL=redis://localhost:6379/0
MEMORY_ENABLED=true
MEMORY_MAX_TURNS=3
MEMORY_TTL_SECONDS=86400
TASK_STATUS_TTL_SECONDS=604800
ENABLE_API_KEY_AUTH=false
API_KEY=change-me
```

如果不配置 `OPENAI_API_KEY`，系统仍可完成 PDF 上传、解析、分块、向量入库、图谱构建与检索，但问答会退化为检索上下文摘要，LLM 三元组抽取也会自动关闭。

### 5.4 Embedding 配置

系统通过 `EMBEDDING_PROVIDER` 选择向量生成方式，默认保留 `local-hashing` 作为本地兜底方案。

| Provider | 适用场景 | 关键配置 |
| --- | --- | --- |
| `local-hashing` | 不依赖网络，适合快速启动、开发调试和离线 demo | `EMBEDDING_MODEL=local-hashing`，`EMBEDDING_DIM=384` |
| `sentence-transformers` | 本地语义向量模型方案，适合需要更高语义检索质量的场景 | 例如 `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`，`EMBEDDING_DIM=512` |
| `openai-compatible` | 外部 API 向量服务方案，适合接入 OpenAI / 豆包 / 通义等兼容 embeddings API 的服务 | `EMBEDDING_API_KEY`，`EMBEDDING_BASE_URL`，`EMBEDDING_MODEL`，`EMBEDDING_DIM` |

本地默认配置：

```env
EMBEDDING_PROVIDER=local-hashing
EMBEDDING_MODEL=local-hashing
EMBEDDING_DIM=384
EMBEDDING_BATCH_SIZE=32
```

本地语义模型示例：

```env
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_DIM=512
```

外部 API 示例：

```env
EMBEDDING_PROVIDER=openai-compatible
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
EMBEDDING_BATCH_SIZE=32
EMBEDDING_API_KEY=your-embedding-api-key
EMBEDDING_BASE_URL=https://api.openai.com/v1
```

`EMBEDDING_DIM` 必须与已存在的 Milvus collection 向量维度一致。切换 provider 或模型导致维度变化时，请保持 `EMBEDDING_DIM` 与已有 collection 一致，或执行 `python scripts/reset_stores.py` / 删除旧 collection 后重新上传文档。

### 5.5 Rerank 配置

系统可在召回后启用精排层。默认 `RERANK_PROVIDER=none`，保持原始检索排序。

| Provider | 适用场景 | 关键配置 |
| --- | --- | --- |
| `none` | 关闭精排，保持默认行为 | `RERANK_PROVIDER=none` |
| `keyword` | 本地关键词重合度精排，不依赖外部模型 | `RERANK_PROVIDER=keyword`，`RERANK_WEIGHT=0.5` |
| `cross-encoder` | 使用 `sentence_transformers.CrossEncoder` 对 query-document pair 打分 | `RERANK_PROVIDER=cross-encoder`，`RERANK_MODEL=BAAI/bge-reranker-base` |

配置示例：

```env
RERANK_PROVIDER=none
RERANK_MODEL=
RERANK_TOP_K_MULTIPLIER=3
RERANK_WEIGHT=0.5
```

启用 `cross-encoder` 时，首次运行可能需要下载模型；CPU 环境下会增加检索延迟。

### 5.6 启动后端服务

```bash
uvicorn comm_graphrag.main:app --reload --host 0.0.0.0 --port 8000
```

浏览器访问：

```text
http://localhost:8000
```

---

## 6. API 说明

### 6.1 上传 PDF

```text
POST /api/documents/upload
```

返回示例：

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

### 6.2 异步文档入库接口

同步接口适合小文件和调试。较大 PDF 可使用异步接口，上传后立即返回 `task_id`，后台继续执行解析、向量入库和图谱写入。

```text
POST /api/documents/upload_async
GET /api/documents/tasks/{task_id}
GET /api/documents/tasks?limit=20
```

异步上传返回示例：

```json
{
  "task_id": "task_uuid",
  "filename": "xxx.pdf",
  "status": "pending",
  "message": "任务已创建，后台入库中"
}
```

异步上传任务状态保存在 Redis 中，key 格式为：

```text
task:upload:{task_id}
```

任务列表通过 Redis ZSET 索引 `task:upload:index` 查询最近任务。任务字段包括 `task_id`、`filename`、`status`、`stage`、`progress`、`document_id`、`error`、`created_at`、`updated_at` 等，默认 TTL 为 `TASK_STATUS_TTL_SECONDS=604800`。本项目继续使用 FastAPI `BackgroundTasks` 执行后台入库，不引入 Celery/RQ。

### 6.3 GraphRAG / Vector RAG 问答

```text
POST /api/qa/ask
```

请求体示例：

```json
{
  "question": "SINR、干扰和资源分配目标函数之间是什么关系？",
  "mode": "graph",
  "top_k": 5,
  "session_id": "demo-session-001",
  "use_memory": true
}
```

其中：

```text
mode = graph   使用 GraphRAG
mode = vector  使用纯向量 RAG
mode = hybrid  使用向量、关键词和图谱加权召回
mode = agent   使用 LangGraph Agentic RAG 工作流
mode = auto    等同 agent，由 QueryRouter 自动规划检索工具
```

`agent/auto` 模式会进入 `AgentGraphService` 的 LangGraph `StateGraph`：先由
`route_query_node` 调用 `QueryRouter` 判断 `routed_mode`，再由 `retrieve_node`
按路由结果复用现有 `RAGService` 工具（`vector_search_tool`、
`hybrid_search_tool`、`graph_search_tool`、`graph_path_search_tool`），随后拼接
上下文、调用 `LLMClient.answer` 生成答案，并在 `trace` 中记录每个节点和工具调用。

问答接口支持 Redis Session Memory。当前 Memory 是 session-level short-term memory，用于保留同一 `session_id` 下最近几轮用户问题和助手回答。Memory key 格式为：

```text
memory:session:{session_id}
```

每条消息只保存 `role`、`content`、`timestamp`，只记录用户问题和最终回答文本，不写入 PDF 原文、检索 chunk、Milvus 检索上下文或 Neo4j 图谱上下文。系统默认保留最近 `MEMORY_MAX_TURNS=3` 轮，并在 LLM Prompt 上下文中追加清晰分隔的“历史对话”区块。当前 Memory 主要参与 Prompt 构造，不直接参与 Milvus 向量检索；后续可扩展 Query Rewrite，使历史对话参与检索 query 改写。如果请求不传 `session_id`，后端会自动生成并在响应中返回；如果 Redis 暂不可用，基础问答会继续执行，响应中的 `memory_used=false`。

### 6.4 对比问答

```text
POST /api/qa/compare
```

该接口会同时返回 `vector`、`graph`、`hybrid` 和 `agent` 四种结果，其中
`agent` 使用 LangGraph Agentic RAG 工作流。

### 6.5 图谱快照

```text
GET /api/graph/snapshot?limit=180
```

### 6.6 评测接口

```text
GET /api/evaluation/questions
POST /api/evaluation/run?limit=30&top_k=5
```

### 6.7 API Key Auth

默认 `ENABLE_API_KEY_AUTH=false`，便于本地调试。开启后，文档上传、异步上传和评测接口需要请求头：

```text
X-API-Key: your-api-key
```

问答接口默认不保护，便于前端和 curl 测试；健康检查接口不受影响。

上传示例：

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -H "X-API-Key: change-me" \
  -F "file=@/path/to/demo.pdf"
```

多轮问答示例：

```bash
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"SINR是什么？","mode":"agent","top_k":5,"session_id":"demo-session-001","use_memory":true}'

curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"它和QoS有什么关系？","mode":"agent","top_k":5,"session_id":"demo-session-001","use_memory":true}'
```

异步任务查询示例：

```bash
curl "http://localhost:8000/api/documents/tasks/{task_id}"
```

---

## 7. 评测设计

为了评估 GraphRAG 相比纯向量 RAG 在通信领域跨文档问答中的作用，项目构建了 30 题通信问答评测集，覆盖以下 6 类问题：

| 题型                       | 说明                                     |
| ------------------------ | -------------------------------------- |
| causal_reasoning         | 因果推理题，例如频谱预测如何影响频谱接入、时延和能耗             |
| comparison               | 方法对比题，例如 GCN、GAT、PPO、Transformer 的作用差异 |
| cross_document_reasoning | 跨文档关系题，需要综合多个 PDF 中的概念                 |
| hard_graphrag            | 综合推理题，要求归纳多个通信任务和算法模块                  |
| relation_chain           | 关系链追踪题，例如 Spearman → 邻接矩阵 → GCN → 频谱预测 |
| system_design            | 系统设计题，例如如何设计通信知识图谱节点与边                 |

### 7.1 评分指标

项目采用综合评分机制，而不是只使用关键词覆盖率：

```text
final_score = 0.30 × keyword_score
            + 0.25 × entity_score
            + 0.30 × relation_chain_score
            + 0.15 × source_diversity_score
```

其中：

| 指标                     | 含义               |
| ---------------------- | ---------------- |
| keyword_score          | 答案对预期关键词的覆盖程度    |
| entity_score           | 答案对核心通信实体的覆盖程度   |
| relation_chain_score   | 答案是否覆盖预期的多跳实体关系链 |
| source_diversity_score | 检索来源是否覆盖预期的多个文档  |

---

## 8. GraphRAG vs Vector RAG 评测结果

评测集共 30 题，知识库覆盖无线电环境地图估计、频谱预测、空天地边缘计算、SINR/QoS/资源分配等主题。

### 8.1 总体结果

| 指标     | Vector RAG | GraphRAG |
| ------ | ---------: | -------: |
| 综合评分   |     0.8816 |   0.9137 |
| 关键词覆盖率 |     0.9538 |   0.9555 |
| 实体覆盖率  |     0.9656 |   0.9739 |
| 关系链覆盖率 |     0.7804 |   0.8785 |
| 来源多样性  |     0.8000 |   0.8000 |

结果显示，相比纯向量 RAG，GraphRAG 综合评分提升约 **3.2 个百分点**，关系链覆盖率提升约 **9.8 个百分点**。这说明 GraphRAG 的主要优势不在于简单命中更多关键词，而在于能够更完整地组织通信领域中的实体关系、模块链路和因果链。

### 8.2 分类型结果

| 题型             | Vector Final | GraphRAG Final |    综合提升 |   关系链提升 |
| -------------- | -----------: | -------------: | ------: | ------: |
| 因果推理           |       0.9235 |         0.9880 | +0.0645 | +0.1333 |
| 方法对比           |       0.7748 |         0.8048 | +0.0300 | +0.1333 |
| 跨文档关系推理        |       0.8955 |         0.9125 | +0.0170 | +0.1083 |
| 综合 GraphRAG 推理 |       0.8456 |         0.8713 | +0.0257 | +0.0300 |
| 关系链追踪          |       0.9725 |         1.0000 | +0.0275 | +0.0917 |
| 系统设计           |       0.8780 |         0.9055 | +0.0275 | +0.0917 |

从分类型结果可以看出，GraphRAG 在所有类别上的综合评分均高于纯向量 RAG，尤其在因果推理、方法对比和跨文档关系推理类问题上，关系链覆盖提升更明显。

### 8.3 代表性问题

GraphRAG 优势较明显的问题包括：

* 无线电环境地图估计和频谱预测如何共同辅助动态频谱接入；
* 频谱预测准确性提高后，为什么可能降低频谱感知能耗和接入时延；
* 传输速率如何影响传输时延、传输能耗和任务卸载决策；
* 如何将 GCN、GAT、PPO、Transformer 和多头注意力归类到图建模、时序建模、决策优化和生成重构模块；
* 在 Neo4j 图谱中，如何设计 GCN、GAT、PPO、Transformer、SINR 等通信实体及其关系。

---

## 9. 命令行评测

```bash
PYTHONPATH=. python scripts/run_eval.py --limit 30 --top-k 5
```

输出文件：

```text
data/evaluation/graphrag_vector_eval_report.csv
```

CSV 包含：

```text
问题编号、类别、问题、期望关键词、期望实体、期望关系链、期望来源文件、
Vector RAG 各项评分、GraphRAG 各项评分、人工评分栏位、两种方法的回答内容
```

---

## 10. 项目限制与后续优化

1. **Embedding 配置影响检索质量**
   默认 `local-hashing` 适合本地演示和快速部署。生产或高质量语义检索场景建议按部署条件切换到 `sentence-transformers` 或 `openai-compatible`，并确保 `EMBEDDING_DIM` 与 Milvus collection 维度一致。

2. **图谱关系抽取仍可增强**
   当前使用规则 + LLM 的方式抽取实体关系。对于“方法—输入—输出—适用场景—优化目标”等细粒度关系，仍可设计更严格的三元组抽取模板。

3. **评测规模较小**
   当前评测集为 30 题，适合 MVP 阶段分析 GraphRAG 与 Vector RAG 的差异。后续可扩展为更大规模的领域问答评测集，并引入人工专家评分。

4. **GraphRAG 检索策略仍可优化**
   当前 GraphRAG 主要采用向量召回后进行图谱邻居扩展。后续可加入路径搜索、关系类型过滤、多跳子图排序和图谱重排序策略。

5. **前端交互仍较简单**
   当前前端主要用于上传、问答、对比和图谱展示。后续可增加问答历史、检索来源高亮、实体链路展示和评测可视化。

---

## 11. 安全说明

`.env` 文件包含 API Key，不应提交到 GitHub。项目已在 `.gitignore` 中忽略 `.env`。

建议提交前检查：

```bash
git check-ignore -v .env
git status
```
