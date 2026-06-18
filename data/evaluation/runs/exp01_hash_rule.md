# Communication RAG Evaluation Report

## Evaluation config

- Total questions: 30
- top_k: 5
- eval file path: `data/evaluation/comm_qa_eval.json`
- embedding provider / model / dim: `local-hashing` / `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` / `384`
- rerank provider / model: `none` / ``
- report csv path: `data/evaluation/comm_rag_eval_report.csv`

## Overall metrics

| Mode | Avg final score | Avg keyword score | Avg entity score | Avg relation chain score | Avg source diversity score | Avg source count | Citation hit rate | Empty retrieval rate | Graph path hit rate | Avg rerank score | Avg latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.4810 | 0.5567 | 0.5900 | 0.4523 | 0.2056 | 5.00 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8151.92 |
| graph | 0.4871 | 0.5725 | 0.5991 | 0.4491 | 0.2056 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 8519.28 |
| hybrid | 0.4599 | 0.5330 | 0.5659 | 0.4255 | 0.2056 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 7555.08 |
| agent | 0.4705 | 0.5487 | 0.5793 | 0.4343 | 0.2056 | 5.00 | 1.0000 | 0.0000 | 0.6667 | 0.0000 | 7405.90 |

## Improvement vs vector

| Comparison | Delta avg final score |
|---|---:|
| graph - vector | 0.0061 |
| hybrid - vector | -0.0211 |
| agent - vector | -0.0105 |

## Category-level metrics

| Category | Vector | Graph | Hybrid | Agent |
|---|---:|---:|---:|---:|
| basic_concept | 0.3945 | 0.4170 | 0.3637 | 0.4270 |
| causal_reasoning | 0.7083 | 0.7083 | 0.7083 | 0.7555 |
| comparison | 0.4139 | 0.4350 | 0.4139 | 0.4139 |
| cross_document_reasoning | 0.5071 | 0.4866 | 0.5235 | 0.4488 |
| relation_chain | 0.4121 | 0.4257 | 0.3377 | 0.3741 |

## Agent routed mode distribution

| Routed mode | Count |
|---|---:|
| graph | 3 |
| hybrid | 27 |

## Per-question summary

| ID | Category | Vector | Graph | Hybrid | Agent | Hybrid-Vector | Agent-Vector |
|---|---|---:|---:|---:|---:|---:|---:|
| Q01 | basic_concept | 0.1725 | 0.2350 | 0.1725 | 0.2350 | 0.0000 | 0.0625 |
| Q02 | basic_concept | 0.1875 | 0.1875 | 0.1875 | 0.1375 | 0.0000 | -0.0500 |
| Q03 | basic_concept | 0.9000 | 0.9000 | 0.9000 | 1.0000 | 0.0000 | 0.1000 |
| Q04 | basic_concept | 0.3875 | 0.3875 | 0.2333 | 0.3875 | -0.1542 | 0.0000 |
| Q05 | basic_concept | 0.3250 | 0.3750 | 0.3250 | 0.3750 | 0.0000 | 0.0500 |
| Q06 | cross_document_reasoning | 0.5631 | 0.5631 | 0.5631 | 0.6476 | 0.0000 | 0.0845 |
| Q07 | cross_document_reasoning | 0.6577 | 0.5137 | 0.7726 | 0.1649 | 0.1149 | -0.4928 |
| Q08 | cross_document_reasoning | 0.2619 | 0.2619 | 0.2619 | 0.2619 | 0.0000 | 0.0000 |
| Q09 | cross_document_reasoning | 0.0750 | 0.0750 | 0.0750 | 0.0750 | 0.0000 | 0.0000 |
| Q10 | cross_document_reasoning | 0.6821 | 0.6821 | 0.6821 | 0.6821 | 0.0000 | 0.0000 |
| Q11 | cross_document_reasoning | 0.7792 | 0.7792 | 0.7792 | 0.7792 | 0.0000 | 0.0000 |
| Q12 | cross_document_reasoning | 0.5309 | 0.5309 | 0.5309 | 0.5309 | 0.0000 | 0.0000 |
| Q13 | relation_chain | 0.1084 | 0.2166 | 0.2166 | 0.2166 | 0.1082 | 0.1082 |
| Q14 | relation_chain | 0.0167 | 0.0167 | 0.0167 | 0.0167 | 0.0000 | 0.0000 |
| Q15 | relation_chain | 0.1905 | 0.1905 | 0.1905 | 0.1905 | 0.0000 | 0.0000 |
| Q16 | relation_chain | 1.0000 | 1.0000 | 0.7084 | 1.0000 | -0.2916 | 0.0000 |
| Q17 | relation_chain | 0.2440 | 0.2440 | 0.2440 | 0.2440 | 0.0000 | 0.0000 |
| Q18 | relation_chain | 0.2500 | 0.2500 | 0.0000 | 0.0000 | -0.2500 | -0.2500 |
| Q19 | relation_chain | 0.6875 | 0.6875 | 0.6875 | 0.6875 | 0.0000 | 0.0000 |
| Q20 | relation_chain | 0.8000 | 0.8000 | 0.6375 | 0.6375 | -0.1625 | -0.1625 |
| Q21 | comparison | 0.3964 | 0.3964 | 0.3964 | 0.3964 | 0.0000 | 0.0000 |
| Q22 | comparison | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.0000 | 0.0000 |
| Q23 | comparison | 0.6601 | 0.6601 | 0.6601 | 0.6601 | 0.0000 | 0.0000 |
| Q24 | comparison | 0.4131 | 0.5185 | 0.4131 | 0.4131 | 0.0000 | 0.0000 |
| Q25 | comparison | 0.3500 | 0.3500 | 0.3500 | 0.3500 | 0.0000 | 0.0000 |
| Q26 | causal_reasoning | 0.8738 | 0.8738 | 0.8738 | 0.8738 | 0.0000 | 0.0000 |
| Q27 | causal_reasoning | 0.8000 | 0.8000 | 0.8000 | 0.8000 | 0.0000 | 0.0000 |
| Q28 | causal_reasoning | 0.4631 | 0.4631 | 0.4631 | 0.6988 | 0.0000 | 0.2357 |
| Q29 | causal_reasoning | 0.9250 | 0.9250 | 0.9250 | 0.9250 | 0.0000 | 0.0000 |
| Q30 | causal_reasoning | 0.4798 | 0.4798 | 0.4798 | 0.4798 | 0.0000 | 0.0000 |