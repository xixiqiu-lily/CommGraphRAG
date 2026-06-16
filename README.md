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
| Embedding | Hashing Embedding，支持替换为 BGE / Sentence-BERT / OpenAI Embedding |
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

### 5.1 启动 Milvus 与 Neo4j

```bash
docker compose up -d etcd minio milvus neo4j
docker ps
```

正常情况下应看到：

```text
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

如果不配置 `OPENAI_API_KEY`，系统仍可完成 PDF 上传、解析、分块、向量入库、图谱构建与检索，但问答会退化为检索上下文摘要，LLM 三元组抽取也会自动关闭。

### 5.4 启动后端服务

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

### 6.2 GraphRAG / Vector RAG 问答

```text
POST /api/qa/ask
```

请求体示例：

```json
{
  "question": "SINR、干扰和资源分配目标函数之间是什么关系？",
  "mode": "graph",
  "top_k": 5
}
```

其中：

```text
mode = graph   使用 GraphRAG
mode = vector  使用纯向量 RAG
```

### 6.3 对比问答

```text
POST /api/qa/compare
```

### 6.4 图谱快照

```text
GET /api/graph/snapshot?limit=180
```

### 6.5 评测接口

```text
GET /api/evaluation/questions
POST /api/evaluation/run?limit=30&top_k=5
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

1. **Embedding 模型较轻量**
   当前默认使用 hashing embedding，适合本地演示和快速部署。后续可替换为 BGE、Sentence-BERT、OpenAI Embedding 或火山 Embedding，以提升语义召回质量。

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
