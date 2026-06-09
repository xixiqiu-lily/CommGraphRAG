import itertools
import re
from dataclasses import dataclass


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


class CommunicationEntityExtractor:
    """Rule-first communication-domain entity and relation extractor.

    For MVP stability, this extractor does not depend on an LLM. It catches common
    wireless communication terms from 3GPP specs, textbooks, papers and patents.
    You can later replace or augment this class with an LLM-based extractor.
    """

    TERM_PATTERNS: dict[str, list[str]] = {
        "METRIC": [
            "SINR", "SNR", "RSRP", "RSRQ", "RSSI", "CQI", "BER", "BLER",
            "throughput", "sum rate", "weighted sum rate", "spectral efficiency",
            "latency", "delay", "QoS", "capacity", "Shannon capacity",
        ],
        "RESOURCE": [
            "PRB", "RB", "resource block", "subcarrier", "sub-channel", "subchannel",
            "channel", "time slot", "slot", "bandwidth", "carrier", "frequency band",
            "power allocation", "channel allocation", "resource allocation",
        ],
        "NETWORK_ENTITY": [
            "UE", "user equipment", "user", "base station", "BS", "gNB", "eNB",
            "UAV", "AP", "access point", "cell", "relay", "RIS", "satellite",
        ],
        "TECHNOLOGY": [
            "5G", "NR", "LTE", "OFDM", "OFDMA", "NOMA", "MIMO", "massive MIMO",
            "beamforming", "mmWave", "HetNet", "cognitive radio", "D2D", "URLLC",
            "eMBB", "mMTC", "uplink", "downlink",
        ],
        "ALGORITHM": [
            "optimization", "convex optimization", "MINLP", "NP-hard", "greedy",
            "genetic algorithm", "deep reinforcement learning", "DRL", "DQN", "DDPG",
            "PPO", "GNN", "GCN", "R-GCN", "knowledge graph", "GraphRAG", "PageRank",
        ],
        "CHANNEL_MODEL": [
            "path loss", "shadowing", "Rayleigh fading", "Rician fading", "LoS", "NLoS",
            "interference", "co-channel interference", "noise", "large-scale fading",
            "small-scale fading", "channel gain", "CSI",
        ],
        "STANDARD": [
            "3GPP", "TS 38.211", "TS 38.214", "TS 38.331", "TR 38.901",
            "Release 15", "Release 16", "Release 17", "Release 18",
        ],
    }

    RELATION_HINTS = {
        "affects": ["affect", "influence", "impact", "determine", "limit", "improve", "degrade"],
        "computed_from": ["computed from", "calculated from", "defined as", "given by", "depends on"],
        "allocated_to": ["allocated to", "assigned to", "scheduled to", "mapped to"],
        "interferes_with": ["interfere", "interference", "co-channel"],
        "part_of": ["part of", "consists of", "composed of", "contains", "include"],
        "optimized_by": ["optimized by", "solved by", "trained by", "learned by"],
    }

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
        sentences = re.split(r"(?<=[。.!?])\s+|\n+", text)
        relations: set[Relation] = set()
        entity_names = [e.name for e in entities]

        for sent in sentences:
            lower_sent = sent.lower()
            mentioned = [name for name in entity_names if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", sent, flags=re.IGNORECASE)]
            if len(mentioned) < 2:
                continue
            rel_type = "related_to"
            for candidate, hints in self.RELATION_HINTS.items():
                if any(h in lower_sent for h in hints):
                    rel_type = candidate
                    break
            for a, b in itertools.combinations(mentioned[:6], 2):
                if a.lower() != b.lower():
                    relations.add(Relation(source=a, target=b, relation=rel_type, evidence=sent[:300]))
                    if len(relations) >= max_pairs:
                        return list(relations)
        return list(relations)
