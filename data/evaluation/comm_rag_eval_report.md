# Communication RAG Evaluation Report

## Evaluation config

- Total questions: 30
- top_k: 5
- eval file path: `data/evaluation/comm_qa_eval.json`
- embedding provider / model / dim: `sentence-transformers` / `BAAI/bge-small-zh-v1.5` / `512`
- rerank provider / model: `keyword` / ``
- report csv path: `data/evaluation/comm_rag_eval_report.csv`

## Overall metrics

| Mode | Avg final score | Avg keyword score | Avg entity score | Avg relation chain score | Avg source diversity score | Avg source count | Citation hit rate | Empty retrieval rate | Graph path hit rate | Avg rerank score | Avg latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.6942 | 0.6844 | 0.7156 | 0.5833 | 0.9000 | 5.00 | 1.0000 | 0.0000 | 0.0000 | 0.2773 | 10018.76 |
| graph | 0.6990 | 0.6914 | 0.7204 | 0.5884 | 0.9000 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.2773 | 10898.71 |
| hybrid | 0.6870 | 0.6821 | 0.7090 | 0.5810 | 0.8722 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.2935 | 10869.47 |
| agent | 0.7012 | 0.7003 | 0.7223 | 0.5991 | 0.8722 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.2931 | 11938.09 |

## Improvement vs vector

| Comparison | Delta avg final score |
|---|---:|
| graph - vector | 0.0048 |
| hybrid - vector | -0.0072 |
| agent - vector | 0.0070 |

## Category-level metrics

| Category | Vector | Graph | Hybrid | Agent |
|---|---:|---:|---:|---:|
| basic_concept | 0.6112 | 0.6437 | 0.5437 | 0.5862 |
| causal_reasoning | 0.8438 | 0.8136 | 0.8540 | 0.7986 |
| comparison | 0.6225 | 0.7044 | 0.6863 | 0.6519 |
| cross_document_reasoning | 0.6196 | 0.5589 | 0.6065 | 0.6441 |
| relation_chain | 0.7629 | 0.7813 | 0.7431 | 0.7931 |

## Agent routed mode distribution

| Routed mode | Count |
|---|---:|
| graph | 3 |
| hybrid | 27 |

## Per-question summary

| ID | Category | Vector | Graph | Hybrid | Agent | Hybrid-Vector | Agent-Vector |
|---|---|---:|---:|---:|---:|---:|---:|
| Q01 | basic_concept | 0.3850 | 0.3850 | 0.3850 | 0.3850 | 0.0000 | 0.0000 |
| Q02 | basic_concept | 0.3625 | 0.4750 | 0.3625 | 0.4750 | 0.0000 | 0.1125 |
| Q03 | basic_concept | 0.9000 | 0.9000 | 0.9000 | 1.0000 | 0.0000 | 0.1000 |
| Q04 | basic_concept | 0.8458 | 0.8458 | 0.4583 | 0.4583 | -0.3875 | -0.3875 |
| Q05 | basic_concept | 0.5625 | 0.6125 | 0.6125 | 0.6125 | 0.0500 | 0.0500 |
| Q06 | cross_document_reasoning | 0.7821 | 0.5714 | 0.9083 | 0.9500 | 0.1262 | 0.1679 |
| Q07 | cross_document_reasoning | 0.3863 | 0.3863 | 0.3863 | 0.3863 | 0.0000 | 0.0000 |
| Q08 | cross_document_reasoning | 0.6310 | 0.6310 | 0.6310 | 0.6310 | 0.0000 | 0.0000 |
| Q09 | cross_document_reasoning | 0.3536 | 0.2607 | 0.3536 | 0.5339 | 0.0000 | 0.1803 |
| Q10 | cross_document_reasoning | 0.8321 | 0.8321 | 0.6643 | 0.6643 | -0.1678 | -0.1678 |
| Q11 | cross_document_reasoning | 0.5875 | 0.5083 | 0.5792 | 0.5792 | -0.0083 | -0.0083 |
| Q12 | cross_document_reasoning | 0.7643 | 0.7226 | 0.7226 | 0.7643 | -0.0417 | 0.0000 |
| Q13 | relation_chain | 0.9583 | 0.8250 | 0.9583 | 0.9583 | 0.0000 | 0.0000 |
| Q14 | relation_chain | 0.6250 | 0.6250 | 0.6250 | 0.6250 | 0.0000 | 0.0000 |
| Q15 | relation_chain | 0.8547 | 0.9583 | 0.8547 | 0.8547 | 0.0000 | 0.0000 |
| Q16 | relation_chain | 1.0000 | 0.8666 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| Q17 | relation_chain | 0.3940 | 0.5964 | 0.3940 | 0.3940 | 0.0000 | 0.0000 |
| Q18 | relation_chain | 0.5583 | 0.6667 | 0.4000 | 0.8000 | -0.1583 | 0.2417 |
| Q19 | relation_chain | 0.8375 | 0.8375 | 0.8375 | 0.8375 | 0.0000 | 0.0000 |
| Q20 | relation_chain | 0.8750 | 0.8750 | 0.8750 | 0.8750 | 0.0000 | 0.0000 |
| Q21 | comparison | 0.5464 | 0.5464 | 0.5464 | 0.5464 | 0.0000 | 0.0000 |
| Q22 | comparison | 0.5000 | 0.6625 | 0.4250 | 0.4000 | -0.0750 | -0.1000 |
| Q23 | comparison | 0.7351 | 0.7351 | 0.7351 | 0.7351 | 0.0000 | 0.0000 |
| Q24 | comparison | 0.6685 | 0.8530 | 1.0000 | 0.8530 | 0.3315 | 0.1845 |
| Q25 | comparison | 0.6625 | 0.7250 | 0.7250 | 0.7250 | 0.0625 | 0.0625 |
| Q26 | causal_reasoning | 0.8738 | 0.8738 | 0.8738 | 0.8738 | 0.0000 | 0.0000 |
| Q27 | causal_reasoning | 0.9500 | 0.9500 | 0.9500 | 0.9500 | 0.0000 | 0.0000 |
| Q28 | causal_reasoning | 0.9155 | 0.9155 | 0.9155 | 0.7643 | 0.0000 | -0.1512 |
| Q29 | causal_reasoning | 0.9250 | 0.7738 | 0.8500 | 0.8500 | -0.0750 | -0.0750 |
| Q30 | causal_reasoning | 0.5548 | 0.5548 | 0.6809 | 0.5548 | 0.1261 | 0.0000 |