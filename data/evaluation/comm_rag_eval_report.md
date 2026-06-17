# Communication RAG Evaluation Report

## Evaluation config

- Total questions: 3
- top_k: 5
- eval file path: `data/evaluation/comm_qa_eval.json`
- embedding provider / model / dim: `local-hashing` / `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` / `384`
- rerank provider / model: `none` / ``
- report csv path: `data/evaluation/comm_rag_eval_report.csv`

## Overall metrics

| Mode | Avg final score | Avg keyword score | Avg entity score | Avg relation chain score | Avg source diversity score | Avg source count | Citation hit rate | Empty retrieval rate | Graph path hit rate | Avg rerank score | Avg latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.4242 | 0.4000 | 0.5167 | 0.4167 | 0.3333 | 5.00 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 7839.21 |
| graph | 0.4033 | 0.4000 | 0.4333 | 0.4167 | 0.3333 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 4708.24 |
| hybrid | 0.4742 | 0.5111 | 0.5833 | 0.4167 | 0.3333 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 7343.88 |
| agent | 0.4033 | 0.4000 | 0.4333 | 0.4167 | 0.3333 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 5210.45 |

## Improvement vs vector

| Comparison | Delta avg final score |
|---|---:|
| graph - vector | -0.0209 |
| hybrid - vector | 0.0500 |
| agent - vector | -0.0209 |

## Category-level metrics

| Category | Vector | Graph | Hybrid | Agent |
|---|---:|---:|---:|---:|
| basic_concept | 0.4242 | 0.4033 | 0.4742 | 0.4033 |

## Agent routed mode distribution

| Routed mode | Count |
|---|---:|
| graph | 1 |
| hybrid | 2 |

## Per-question summary

| ID | Category | Vector | Graph | Hybrid | Agent | Hybrid-Vector | Agent-Vector |
|---|---|---:|---:|---:|---:|---:|---:|
| Q01 | basic_concept | 0.2350 | 0.1725 | 0.2350 | 0.1725 | 0.0000 | -0.0625 |
| Q02 | basic_concept | 0.1375 | 0.1375 | 0.1875 | 0.1375 | 0.0500 | 0.0000 |
| Q03 | basic_concept | 0.9000 | 0.9000 | 1.0000 | 0.9000 | 0.1000 | 0.0000 |