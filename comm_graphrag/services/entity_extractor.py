import itertools
import re
from dataclasses import dataclass

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.llm_client import LLMClient


@dataclass(frozen=True)
class Entity:
    name: str
    type: str


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    relation: str
    evidence: str
    source_type: str = "UNKNOWN"
    target_type: str = "UNKNOWN"
    extractor: str = "rule"


class CommunicationEntityExtractor:
    """Rule + LLM communication-domain entity and relation extractor.

    MVP 稳定性优先：规则抽取永远启用；配置 OPENAI_API_KEY 后，会额外调用
    LLM 抽取通信实体三元组，再与规则结果合并去重。
    """

    TERM_PATTERNS: dict[str, list[str]] = {
        "METRIC": [
            "SINR", "SNR", "RSRP", "RSRQ", "RSSI", "CQI", "BER", "BLER",
            "throughput", "sum rate", "weighted sum rate", "spectral efficiency",
            "latency", "delay", "QoS", "capacity", "Shannon capacity", "data rate",
        ],
        "RESOURCE": [
            "PRB", "RB", "resource block", "subcarrier", "sub-channel", "subchannel",
            "channel", "time slot", "slot", "bandwidth", "carrier", "frequency band",
            "power allocation", "channel allocation", "resource allocation", "spectrum",
        ],
        "NETWORK_ENTITY": [
            "UE", "user equipment", "user", "base station", "BS", "gNB", "eNB",
            "UAV", "UAV-BS", "AP", "access point", "cell", "relay", "RIS", "satellite",
        ],
        "TECHNOLOGY": [
            "5G", "NR", "LTE", "OFDM", "OFDMA", "NOMA", "MIMO", "massive MIMO",
            "beamforming", "mmWave", "HetNet", "cognitive radio", "D2D", "URLLC",
            "eMBB", "mMTC", "uplink", "downlink", "network slicing", "slice",
        ],
        "ALGORITHM": [
            "optimization", "convex optimization", "MINLP", "NP-hard", "greedy",
            "genetic algorithm", "deep reinforcement learning", "DRL", "DQN", "DDPG",
            "PPO", "GNN", "GCN", "R-GCN", "knowledge graph", "GraphRAG", "PageRank",
        ],
        "CHANNEL_MODEL": [
            "path loss", "shadowing", "Rayleigh fading", "Rician fading", "LoS", "NLoS",
            "interference", "co-channel interference", "noise", "large-scale fading",
            "small-scale fading", "channel gain", "CSI", "ICIC", "CoMP",
        ],
        "STANDARD": [
            "3GPP", "TS 38.211", "TS 38.214", "TS 38.331", "TR 38.901",
            "Release 15", "Release 16", "Release 17", "Release 18",
        ],
        "CONSTRAINT": [
            "power limit", "QoS constraint", "minimum rate", "latency constraint",
            "single-channel constraint", "reliability constraint",
        ],
        "OBJECTIVE": [
            "objective function", "weighted sum-rate maximization", "sum-rate maximization",
            "energy efficiency maximization", "utility maximization",
        ],
    }

    RELATION_HINTS = {
        "affects": ["affect", "influence", "impact", "determine", "limit", "improve", "degrade", "降低", "提升", "影响"],
        "computed_from": ["computed from", "calculated from", "defined as", "given by", "depends on", "由", "计算", "定义"],
        "allocated_to": ["allocated to", "assigned to", "scheduled to", "mapped to", "分配", "调度", "映射"],
        "interferes_with": ["interfere", "interference", "co-channel", "干扰", "同频"],
        "part_of": ["part of", "consists of", "composed of", "contains", "include", "包含", "组成"],
        "optimized_by": ["optimized by", "solved by", "trained by", "learned by", "优化", "求解", "训练"],
        "constrained_by": ["constraint", "bounded by", "limited by", "约束", "上限", "下限"],
    }

    def __init__(self):
        self.settings = get_settings()
        self.llm = LLMClient()

    def extract_entities(self, text: str) -> list[Entity]:
        found: dict[str, Entity] = {}
        for entity_type, terms in self.TERM_PATTERNS.items():
            for term in terms:
                pattern = r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])"
                if re.search(pattern, text, flags=re.IGNORECASE):
                    canonical = term.strip()
                    found[canonical.lower()] = Entity(name=canonical, type=entity_type)
        return sorted(found.values(), key=lambda e: (e.type, e.name.lower()))

    def extract_relations(self, text: str, entities: list[Entity], max_pairs: int = 12) -> list[Relation]:
        if len(entities) < 2:
            return []
        entity_type_map = {e.name.lower(): e.type for e in entities}
        sentences = re.split(r"(?<=[。.!?])\s+|\n+", text)
        relations: set[Relation] = set()
        entity_names = [e.name for e in entities]

        for sent in sentences:
            lower_sent = sent.lower()
            mentioned = [
                name for name in entity_names
                if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", sent, flags=re.IGNORECASE)
            ]
            if len(mentioned) < 2:
                continue
            rel_type = "related_to"
            for candidate, hints in self.RELATION_HINTS.items():
                if any(h.lower() in lower_sent for h in hints):
                    rel_type = candidate
                    break
            for a, b in itertools.combinations(mentioned[:6], 2):
                if a.lower() != b.lower():
                    relations.add(Relation(
                        source=a,
                        target=b,
                        relation=rel_type,
                        evidence=sent[:300],
                        source_type=entity_type_map.get(a.lower(), "UNKNOWN"),
                        target_type=entity_type_map.get(b.lower(), "UNKNOWN"),
                        extractor="rule",
                    ))
                    if len(relations) >= max_pairs:
                        return list(relations)
        return list(relations)

    def extract(self, text: str, use_llm: bool = True) -> tuple[list[Entity], list[Relation], dict]:
        entities = self.extract_entities(text)
        relations = self.extract_relations(text, entities)

        entity_map = {e.name.lower(): e for e in entities}
        relation_map = {(r.source.lower(), r.relation, r.target.lower()): r for r in relations}
        llm_triple_count = 0

        if use_llm and self.settings.enable_llm_relation_extraction and self.llm.enabled:
            triples = self.llm.extract_triples(text)
            llm_triple_count = len(triples)
            for item in triples:
                source = str(item.get("source", "")).strip()
                target = str(item.get("target", "")).strip()
                relation = str(item.get("relation", "related_to")).strip() or "related_to"
                if not source or not target or source.lower() == target.lower():
                    continue
                source_type = str(item.get("source_type", "UNKNOWN")).strip() or "UNKNOWN"
                target_type = str(item.get("target_type", "UNKNOWN")).strip() or "UNKNOWN"
                evidence = str(item.get("evidence", "")).strip()[:300]
                entity_map.setdefault(source.lower(), Entity(source, source_type))
                entity_map.setdefault(target.lower(), Entity(target, target_type))
                key = (source.lower(), relation, target.lower())
                relation_map[key] = Relation(source, target, relation, evidence, source_type, target_type, "llm")

        meta = {
            "rule_entities": len(entities),
            "rule_relations": len(relations),
            "llm_triples": llm_triple_count,
        }
        return sorted(entity_map.values(), key=lambda e: (e.type, e.name.lower())), list(relation_map.values()), meta
