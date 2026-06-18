# Communication RAG Evaluation Report

## Evaluation config

- Total questions: 30
- top_k: 5
- eval file path: `data/evaluation/comm_qa_eval.json`
- embedding provider / model / dim: `sentence-transformers` / `BAAI/bge-small-zh-v1.5` / `512`
- rerank provider / model: `none` / ``
- report csv path: `data/evaluation/comm_rag_eval_report.csv`

## Overall metrics

| Mode | Avg final score | Avg keyword score | Avg entity score | Avg relation chain score | Avg source diversity score | Avg source count | Citation hit rate | Empty retrieval rate | Graph path hit rate | Avg rerank score | Avg latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.6895 | 0.6795 | 0.7054 | 0.5810 | 0.9000 | 5.00 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 11205.65 |
| graph | 0.6968 | 0.6912 | 0.7190 | 0.5824 | 0.9000 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.0000 | 10840.47 |
| hybrid | 0.6953 | 0.6884 | 0.7145 | 0.5893 | 0.8889 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.0000 | 10670.29 |
| agent | 0.6850 | 0.6781 | 0.7215 | 0.5597 | 0.8889 | 5.00 | 1.0000 | 0.0000 | 0.9333 | 0.0000 | 10628.63 |

## Improvement vs vector

| Comparison | Delta avg final score |
|---|---:|
| graph - vector | 0.0073 |
| hybrid - vector | 0.0058 |
| agent - vector | -0.0045 |

## Category-level metrics

| Category | Vector | Graph | Hybrid | Agent |
|---|---:|---:|---:|---:|
| basic_concept | 0.6170 | 0.6412 | 0.6278 | 0.6262 |
| causal_reasoning | 0.8690 | 0.8365 | 0.8136 | 0.7548 |
| comparison | 0.6200 | 0.6150 | 0.6200 | 0.6444 |
| cross_document_reasoning | 0.5843 | 0.6349 | 0.6507 | 0.6225 |
| relation_chain | 0.7581 | 0.7496 | 0.7496 | 0.7584 |

## Agent routed mode distribution

| Routed mode | Count |
|---|---:|
| graph | 3 |
| hybrid | 27 |

## Per-question summary

| ID | Category | Vector | Graph | Hybrid | Agent | Hybrid-Vector | Agent-Vector |
|---|---|---:|---:|---:|---:|---:|---:|
| Q01 | basic_concept | 0.3850 | 0.3850 | 0.3850 | 0.3850 | 0.0000 | 0.0000 |
| Q02 | basic_concept | 0.5375 | 0.3625 | 0.3375 | 0.3375 | -0.2000 | -0.2000 |
| Q03 | basic_concept | 0.9000 | 1.0000 | 1.0000 | 1.0000 | 0.1000 | 0.1000 |
| Q04 | basic_concept | 0.6500 | 0.8458 | 0.8042 | 0.8458 | 0.1542 | 0.1958 |
| Q05 | basic_concept | 0.6125 | 0.6125 | 0.6125 | 0.5625 | 0.0000 | -0.0500 |
| Q06 | cross_document_reasoning | 0.6560 | 0.8238 | 0.9083 | 0.8405 | 0.2523 | 0.1845 |
| Q07 | cross_document_reasoning | 0.3863 | 0.3863 | 0.3863 | 0.3863 | 0.0000 | 0.0000 |
| Q08 | cross_document_reasoning | 0.6310 | 0.6310 | 0.7988 | 0.5047 | 0.1678 | -0.1263 |
| Q09 | cross_document_reasoning | 0.3536 | 0.2607 | 0.2607 | 0.5339 | -0.0929 | 0.1803 |
| Q10 | cross_document_reasoning | 0.8321 | 0.8321 | 0.8321 | 0.8321 | 0.0000 | 0.0000 |
| Q11 | cross_document_reasoning | 0.5083 | 0.8292 | 0.5792 | 0.5792 | 0.0709 | 0.0709 |
| Q12 | cross_document_reasoning | 0.7226 | 0.6809 | 0.7893 | 0.6809 | 0.0667 | -0.0417 |
| Q13 | relation_chain | 0.8666 | 0.8250 | 0.9583 | 0.9583 | 0.0917 | 0.0917 |
| Q14 | relation_chain | 0.6250 | 0.6250 | 0.6250 | 0.6250 | 0.0000 | 0.0000 |
| Q15 | relation_chain | 0.9583 | 0.8381 | 0.8381 | 0.9583 | -0.1202 | 0.0000 |
| Q16 | relation_chain | 1.0000 | 1.0000 | 0.8666 | 0.7084 | -0.1334 | -0.2916 |
| Q17 | relation_chain | 0.3940 | 0.5964 | 0.5964 | 0.5964 | 0.2024 | 0.2024 |
| Q18 | relation_chain | 0.5083 | 0.4000 | 0.4000 | 0.5083 | -0.1083 | 0.0000 |
| Q19 | relation_chain | 0.8375 | 0.8375 | 0.8375 | 0.8375 | 0.0000 | 0.0000 |
| Q20 | relation_chain | 0.8750 | 0.8750 | 0.8750 | 0.8750 | 0.0000 | 0.0000 |
| Q21 | comparison | 0.5464 | 0.5464 | 0.5464 | 0.5464 | 0.0000 | 0.0000 |
| Q22 | comparison | 0.4250 | 0.4000 | 0.4250 | 0.4000 | 0.0000 | -0.0250 |
| Q23 | comparison | 0.7351 | 0.7351 | 0.7351 | 0.7351 | 0.0000 | 0.0000 |
| Q24 | comparison | 0.6685 | 0.6685 | 0.6685 | 0.8155 | 0.0000 | 0.1470 |
| Q25 | comparison | 0.7250 | 0.7250 | 0.7250 | 0.7250 | 0.0000 | 0.0000 |
| Q26 | causal_reasoning | 0.8738 | 0.8738 | 0.8738 | 0.8738 | 0.0000 | 0.0000 |
| Q27 | causal_reasoning | 0.9500 | 0.7875 | 0.9500 | 0.9500 | 0.0000 | 0.0000 |
| Q28 | causal_reasoning | 0.9155 | 0.9155 | 0.9155 | 0.7643 | 0.0000 | -0.1512 |
| Q29 | causal_reasoning | 0.7571 | 0.9250 | 0.7738 | 0.6310 | 0.0167 | -0.1261 |
| Q30 | causal_reasoning | 0.8488 | 0.6809 | 0.5548 | 0.5548 | -0.2940 | -0.2940 |