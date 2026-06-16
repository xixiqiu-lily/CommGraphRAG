from __future__ import annotations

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
    """Rule + optional LLM communication-domain entity and relation extractor.

    设计目标：
    1. 规则抽取永远可用，保证本地 MVP 稳定运行；
    2. 支持通信、频谱预测、RAG、GNN、专利说明书中的中英文术语；
    3. 配置 OPENAI_API_KEY 且 enable_llm_relation_extraction=True 时，额外调用 LLM 抽三元组；
    4. 规则结果和 LLM 结果合并去重。
    """

    TERM_PATTERNS: dict[str, list[str]] = {
        "METRIC": [
            # 通信指标
            "SINR", "SNR", "RSRP", "RSRQ", "RSSI", "CQI", "BER", "BLER",
            "throughput", "sum rate", "weighted sum rate", "spectral efficiency",
            "latency", "delay", "QoS", "capacity", "Shannon capacity", "data rate",
            "PSD", "Power Spectral Density", "信号功率谱密度",
            "总时延", "总能耗", "归一化成本", "成本函数",
            "任务完成时间", "CPU周期数", "输入数据大小",
            "边缘节点负载", "链路质量", "干扰热区",
            "采样率", "重构质量", "损失值", "泛化性能",
            # 频谱预测 / 专利说明书指标
            "功率谱密度", "频谱状态", "信道占用状态", "预测精度", "鲁棒性",
            "均方误差", "MSE", "模型参数量", "推理时延", "能耗", "时延",
            "频谱利用效率", "感知准确性", "计算效率",
        ],

        "RESOURCE": [
            # 通信资源
            "PRB", "RB", "resource block", "subcarrier", "sub-channel", "subchannel",
            "channel", "time slot", "slot", "bandwidth", "carrier", "frequency band",
            "power allocation", "channel allocation", "resource allocation", "spectrum",

            # 中文资源类
            "频谱", "频谱资源", "信道", "频带", "频域", "带宽",
            "功率谱密度序列", "历史频谱功率密度序列", "历史功率谱密度序列",
            "频谱数据", "多信道功率谱密度序列",
            "无线电地图", "无线电环境地图", "Radio Environment Map", "REM",
            "稀疏无线电地图", "稀疏采样无线电地图",
            "城市地图", "建筑物分布", "建筑物遮挡",
            "网格单元", "传感器", "稀疏样本", "稀疏观测值",
            "边缘服务器", "计算资源", "通信资源", "任务队列",
        ],

        "NETWORK_ENTITY": [
            # 网络实体
            "UE", "user equipment", "user", "base station", "BS", "gNB", "eNB",
            "UAV", "UAV-BS", "AP", "access point", "cell", "relay", "RIS", "satellite",
            "空天地一体化网络", "SAGIN", "空天地边缘计算网络",
            "移动边缘计算", "MEC", "地面网络", "天基网络", "空基网络",
            "地面用户", "无人机", "低轨卫星", "LEO", "边缘节点",
            "边缘服务器", "智能体", "环境", "Actor网络", "Critic网络",
            # 频谱预测场景
            "认知无线电", "Cognitive Radio", "边缘设备", "电子终端", "监测信道",
            "处理器", "存储器", "计算设备",
        ],

        "TECHNOLOGY": [
            # 通信技术
            "5G", "NR", "LTE", "OFDM", "OFDMA", "NOMA", "MIMO", "massive MIMO",
            "beamforming", "mmWave", "HetNet", "cognitive radio", "D2D", "URLLC",
            "eMBB", "mMTC", "uplink", "downlink", "network slicing", "slice",
            "无线电环境地图", "REM", "生成对抗网络", "GAN",
            "空天地移动边缘计算", "空天地边缘计算",
            "任务调度", "任务卸载", "无人机中继", "OFDMA",
            "跨文档知识图谱", "知识图谱问答", "检索增强生成",
            "Vector RAG", "GraphRAG", "Agentic RAG",
            # 中文技术
            "物联网", "动态频谱接入", "频谱感知", "频谱决策", "频谱共享",
            "频谱切换", "频谱资源管理", "深度学习", "机器学习",
        ],

        "ALGORITHM": [
            # 通信优化 / AI 算法
            "optimization", "convex optimization", "MINLP", "NP-hard", "greedy",
            "genetic algorithm", "deep reinforcement learning", "DRL", "DQN", "DDPG",
            "PPO", "GNN", "GCN", "R-GCN", "knowledge graph", "GraphRAG", "PageRank",
            "生成对抗网络", "GAN", "生成器", "鉴别器", "Generator", "Discriminator",
            "DHR", "Deep High-Resolution", "轻量化深度高分辨率模块",
            "DAMF", "Dual-Attention Multi-Scale Feature Fusion",
            "双重注意力多尺度特征融合模块",
            "图注意网络", "Graph Attention Network", "GAT",
            "近端策略优化", "Proximal Policy Optimization", "PPO",
            "有向无环图", "Directed Acyclic Graph", "DAG",
            "Actor", "Critic", "Actor-Critic", "深度强化学习网络",
            "双输出头", "多尺度特征融合", "零填充", "图像特征增强",
            # 频谱预测 / 深度学习模型
            "图卷积网络", "Graph Convolution Network", "Graph Convlution Network",
            "Transformer", "长短期记忆网络", "LSTM", "卷积神经网络", "CNN",
            "多头注意力", "多头注意力机制", "自注意力", "时间多头注意力",
            "注意力机制", "一维卷积", "Conv1D", "滑动平均", "滑动平均窗",
            "时间序列分解", "趋势-周期分解", "序列分解",

            # 训练优化
            "AdamW", "余弦退火", "学习率预热", "warm-up", "早停",
            "梯度裁剪", "ONNX",

            # 统计 / 传统模型
            "Spearman", "Spearman 秩相关系数", "斯皮尔曼秩相关系数",
            "自回归", "隐马尔可夫模型", "支持向量机",
        ],

        "MODEL_COMPONENT": [
            # 图结构
            "邻接矩阵", "加权邻接矩阵", "度矩阵", "拉普拉斯矩阵",
            "归一化拉普拉斯矩阵", "对称拉普拉斯矩阵", "自环",
            "节点", "节点特征", "节点特征矩阵",
            "生成器模块", "鉴别器", "DHR模块", "DAMF模块",
            "双重注意力模块", "多尺度特征融合模块",
            "稀疏数据", "条件信息", "真实无线电地图", "生成无线电地图",
            "任务DAG", "子任务", "节点特征向量", "状态", "动作",
            "策略网络", "价值网络", "双输出头Actor网络",
            # 特征与张量
            "特征矩阵", "特征张量", "空间嵌入", "融合特征", "融合特征表示",

            # 分解与注意力
            "趋势分量", "周期残差", "残差分量", "周期分量",
            "长期趋势", "短期波动", "短期周期", "查询", "键", "值",
            "Q", "K", "V", "注意力权重矩阵",

            # 模块
            "数据输入模块", "邻接矩阵构建模块", "图卷积模块",
            "时间序列分解模块", "多头注意力模块", "预测输出模块",
            "训练与优化模块", "编码器", "解码器",
        ],

        "CHANNEL_MODEL": [
            # 信道模型
            "path loss", "shadowing", "Rayleigh fading", "Rician fading", "LoS", "NLoS",
            "interference", "co-channel interference", "noise", "large-scale fading",
            "small-scale fading", "channel gain", "CSI", "ICIC", "CoMP",

            # 中文信道 / 相关性
            "路径损耗", "阴影衰落", "瑞利衰落", "莱斯衰落", "信道增益",
            "干扰", "同频干扰", "噪声", "空间相关性", "时间相关性",
            "时空相关性", "非线性关系", "长期依赖", "空间依赖",
            "频率相关性", "时域相关性", "频域相关性",
        ],

        "STANDARD": [
            "3GPP", "TS 38.211", "TS 38.214", "TS 38.331", "TR 38.901",
            "Release 15", "Release 16", "Release 17", "Release 18",
        ],

        "CONSTRAINT": [
            # 英文约束
            "power limit", "QoS constraint", "minimum rate", "latency constraint",
            "single-channel constraint", "reliability constraint",

            # 中文约束
            "阈值", "约束", "功率上限", "时延约束", "可靠性约束",
            "最大训练轮次", "验证集损失", "批量大小", "权重衰减",
        ],

        "OBJECTIVE": [
            # 优化目标
            "objective function", "weighted sum-rate maximization", "sum-rate maximization",
            "energy efficiency maximization", "utility maximization",
            "无线电环境地图估计", "无线电环境地图重构", "REM估计",
            "任务卸载", "任务卸载决策", "资源分配联合优化",
            "联合优化", "最小化总时延", "最小化总能耗",
            "链路质量评估", "干扰热区识别", "跨文档问答", "多跳问答",
            # 中文目标
            "频谱预测", "频谱状态预测", "多步预测", "预测结果",
            "提高预测精度", "降低推理时延", "降低参数量", "提高鲁棒性",
            "提高频谱利用效率", "减少感知能耗", "优化频谱接入决策",
        ],
    }

    RELATION_HINTS: dict[str, list[str]] = {
        "computed_from": [
            "computed from", "calculated from", "defined as", "given by", "depends on",
            "由", "计算", "定义", "得到", "基于", "根据", "按下式", "满足",
        ],
        "allocated_to": [
            "allocated to", "assigned to", "scheduled to", "mapped to",
            "分配", "调度", "映射",
        ],
        "interferes_with": [
            "interfere", "interference", "co-channel",
            "干扰", "同频",
        ],
        "part_of": [
            "part of", "consists of", "composed of", "contains", "include",
            "包含", "组成", "包括", "构成", "模块", "由", "组成",
        ],
        "optimized_by": [
            "optimized by", "solved by", "trained by", "learned by",
            "优化", "求解", "训练", "迭代优化", "学习", "收敛",
        ],
        "constrained_by": [
            "constraint", "bounded by", "limited by",
            "约束", "上限", "下限", "阈值", "不超过", "控制在",
        ],
        "constructs": [
            "construct", "build", "generate", "form",
            "构建", "搭建", "生成", "形成", "获得", "得到",
        ],
        "captures": [
            "capture", "extract", "model", "learn",
            "捕捉", "提取", "建模", "刻画", "学习", "挖掘",
        ],
        "estimates": [
            "estimate", "reconstruct", "restore",
            "估计", "重构", "恢复", "补全"
        ],
        "inputs_to": [
            "input to", "fed into", "输入", "送入", "作为输入"
        ],
        "encodes": [
            "encode", "编码", "表示为", "建模为"
        ],
        "offloads_to": [
            "offload", "卸载", "迁移到", "分配到"
        ],
        "minimizes": [
            "minimize", "最小化", "降低总时延", "降低总能耗"
        ],
        "updates": [
            "update", "更新", "迭代更新"
        ],
        "relays_to": [
            "relay", "中继", "转发"
        ],
        "measures": [
            "measure", "collect", "sample", "采集", "收集", "测量", "采样"
        ],
        "reconstructs": [
            "reconstruct", "重构", "恢复", "生成无线电地图"
        ],
        "decomposes": [
            "decompose", "split",
            "分解", "分离", "划分", "解耦",
        ],
        "outputs": [
            "output", "predict", "export",
            "输出", "预测", "导出",
        ],
        "uses": [
            "use", "adopt", "employ", "based on", "combine",
            "使用", "采用", "引入", "利用", "结合", "基于",
        ],
        "affects": [
            "affect", "influence", "impact", "determine", "limit",
            "improve", "degrade",
            "影响", "决定", "限制", "导致", "降低", "提升", "提高", "减少", "增强",
        ],
    }

    # 归一化别名：把不同写法合并成一个实体，防止图谱里出现很多重复节点
    ALIAS_MAP: dict[str, str] = {
        "Graph Convlution Network": "GCN",
        "Graph Convolution Network": "GCN",
        "图卷积网络": "GCN",

        "多头注意力机制": "多头注意力",
        "时间多头注意力": "多头注意力",
        "自注意力": "多头注意力",

        "斯皮尔曼秩相关系数": "Spearman 秩相关系数",
        "Spearman": "Spearman 秩相关系数",

        "对称拉普拉斯矩阵": "归一化拉普拉斯矩阵",
        "拉普拉斯矩阵": "归一化拉普拉斯矩阵",

        "Radio Environment Map": "REM",
        "无线电环境地图": "REM",
        "无线电地图": "REM",

        "Power Spectral Density": "PSD",
        "信号功率谱密度": "PSD",
        "功率谱密度": "PSD",

        "生成对抗网络": "GAN",
        "Generator": "生成器",
        "Discriminator": "鉴别器",

        "Deep High-Resolution": "DHR",
        "轻量化深度高分辨率模块": "DHR",

        "Dual-Attention Multi-Scale Feature Fusion": "DAMF",
        "双重注意力多尺度特征融合模块": "DAMF",

        "Graph Attention Network": "GAT",
        "图注意网络": "GAT",

        "Proximal Policy Optimization": "PPO",
        "近端策略优化": "PPO",

        "Directed Acyclic Graph": "DAG",
        "有向无环图": "DAG",

        "Space-Air-Ground Integrated Network": "SAGIN",
        "空天地一体化网络": "SAGIN",
        "空天地边缘计算网络": "SAGIN-MEC",

        "Mobile Edge Computing": "MEC",
        "移动边缘计算": "MEC",

        "Low Earth Orbit": "LEO",
        "低轨卫星": "LEO",

        "一维卷积": "Conv1D",
        "卷积神经网络": "CNN",
        "长短期记忆网络": "LSTM",

        "Cognitive Radio": "认知无线电",
        "cognitive radio": "认知无线电",

        "dynamic spectrum access": "动态频谱接入",
        "spectrum": "频谱",
        "channel": "信道",
        "latency": "时延",
        "delay": "时延",
    }

    STOP_ENTITY_NAMES: set[str] = {
        "环境", "系统", "方法", "模型", "节点", "模块", "输入", "输出",
        "状态", "动作", "特征", "数据", "信息", "结果", "设备", "网络",
        "资源", "约束", "阈值", "处理器", "存储器", "计算设备",
        "电子终端", "用户", "智能体",
    }

    RELATION_TYPE_CONSTRAINTS: dict[str, tuple[set[str], set[str]]] = {
        "computed_from": (
            {"METRIC", "OBJECTIVE", "MODEL_COMPONENT"},
            {"METRIC", "RESOURCE", "CHANNEL_MODEL", "MODEL_COMPONENT", "CONSTRAINT"},
        ),
        "allocated_to": (
            {"RESOURCE", "OBJECTIVE", "MODEL_COMPONENT"},
            {"NETWORK_ENTITY", "RESOURCE"},
        ),
        "interferes_with": (
            {"CHANNEL_MODEL", "NETWORK_ENTITY", "RESOURCE"},
            {"CHANNEL_MODEL", "NETWORK_ENTITY", "RESOURCE", "METRIC"},
        ),
        "part_of": (
            {"MODEL_COMPONENT", "ALGORITHM", "RESOURCE", "NETWORK_ENTITY"},
            {"TECHNOLOGY", "ALGORITHM", "NETWORK_ENTITY", "MODEL_COMPONENT"},
        ),
        "optimized_by": (
            {"OBJECTIVE", "METRIC", "MODEL_COMPONENT"},
            {"ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT"},
        ),
        "constrained_by": (
            {"OBJECTIVE", "RESOURCE", "METRIC", "MODEL_COMPONENT"},
            {"CONSTRAINT", "METRIC", "RESOURCE"},
        ),
        "constructs": (
            {"ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT"},
            {"RESOURCE", "MODEL_COMPONENT", "OBJECTIVE", "TECHNOLOGY"},
        ),
        "captures": (
            {"ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT"},
            {"CHANNEL_MODEL", "RESOURCE", "METRIC", "MODEL_COMPONENT"},
        ),
        "estimates": (
            {"ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT"},
            {"METRIC", "RESOURCE", "OBJECTIVE"},
        ),
        "inputs_to": (
            {"RESOURCE", "METRIC", "MODEL_COMPONENT", "CHANNEL_MODEL"},
            {"ALGORITHM", "MODEL_COMPONENT", "TECHNOLOGY"},
        ),
        "encodes": (
            {"ALGORITHM", "MODEL_COMPONENT", "TECHNOLOGY"},
            {"MODEL_COMPONENT", "RESOURCE", "CHANNEL_MODEL"},
        ),
        "minimizes": (
            {"ALGORITHM", "TECHNOLOGY", "OBJECTIVE"},
            {"METRIC", "OBJECTIVE"},
        ),
        "updates": (
            {"ALGORITHM", "MODEL_COMPONENT"},
            {"MODEL_COMPONENT", "METRIC"},
        ),
        "relays_to": (
            {"NETWORK_ENTITY"},
            {"NETWORK_ENTITY"},
        ),
        "measures": (
            {"NETWORK_ENTITY", "RESOURCE", "MODEL_COMPONENT"},
            {"METRIC", "RESOURCE", "CHANNEL_MODEL"},
        ),
        "reconstructs": (
            {"ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT"},
            {"RESOURCE", "OBJECTIVE", "METRIC"},
        ),
        "decomposes": (
            {"ALGORITHM", "MODEL_COMPONENT"},
            {"MODEL_COMPONENT", "RESOURCE", "METRIC"},
        ),
        "outputs": (
            {"ALGORITHM", "MODEL_COMPONENT", "TECHNOLOGY"},
            {"METRIC", "OBJECTIVE", "RESOURCE"},
        ),
        "uses": (
            {"TECHNOLOGY", "ALGORITHM", "MODEL_COMPONENT", "OBJECTIVE"},
            {"TECHNOLOGY", "ALGORITHM", "MODEL_COMPONENT", "RESOURCE", "CHANNEL_MODEL"},
        ),
        "affects": (
            {"CHANNEL_MODEL", "RESOURCE", "ALGORITHM", "TECHNOLOGY", "MODEL_COMPONENT", "CONSTRAINT"},
            {"METRIC", "OBJECTIVE", "CONSTRAINT", "RESOURCE"},
        ),
        "related_to": (
            {"METRIC", "RESOURCE", "NETWORK_ENTITY", "TECHNOLOGY", "ALGORITHM", "MODEL_COMPONENT", "CHANNEL_MODEL", "STANDARD", "CONSTRAINT", "OBJECTIVE"},
            {"METRIC", "RESOURCE", "NETWORK_ENTITY", "TECHNOLOGY", "ALGORITHM", "MODEL_COMPONENT", "CHANNEL_MODEL", "STANDARD", "CONSTRAINT", "OBJECTIVE"},
        ),
    }

    def __init__(self):
        self.settings = get_settings()
        self.llm = LLMClient()
        self._reverse_alias_map = self._build_reverse_alias_map()

    def _build_reverse_alias_map(self) -> dict[str, set[str]]:
        reverse: dict[str, set[str]] = {}

        for entity_type, terms in self.TERM_PATTERNS.items():
            for term in terms:
                canonical = self._normalize_entity_name(term)
                reverse.setdefault(canonical.lower(), set()).add(term)
                reverse.setdefault(canonical.lower(), set()).add(canonical)

        for alias, canonical in self.ALIAS_MAP.items():
            reverse.setdefault(canonical.lower(), set()).add(alias)
            reverse.setdefault(canonical.lower(), set()).add(canonical)

        return reverse

    @staticmethod
    def _has_chinese(s: str) -> bool:
        return any("\u4e00" <= ch <= "\u9fff" for ch in s)

    def _normalize_entity_name(self, term: str) -> str:
        term = term.strip()
        return self.ALIAS_MAP.get(term, term)

    def _term_in_text(self, term: str, text: str) -> bool:
        """中文术语直接子串匹配；英文术语使用边界匹配，减少误匹配。"""
        if not term or not text:
            return False

        if self._has_chinese(term):
            return term in text

        pattern = r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])"
        return re.search(pattern, text, flags=re.IGNORECASE) is not None

    def _entity_mentioned_in_text(self, entity_name: str, text: str) -> bool:
        """判断归一化后的实体是否在文本中出现。

        例如实体名是 GCN，但原文里可能写的是“图卷积网络”或
        Graph Convolution Network，所以要检查它的所有别名。
        """
        aliases = self._reverse_alias_map.get(entity_name.lower(), {entity_name})
        return any(self._term_in_text(alias, text) for alias in aliases)

    def _split_sentences(self, text: str) -> list[str]:
        """中文 PDF 常常没有英文空格，直接按中文/英文标点和换行切句。"""
        if not text:
            return []

        candidates = re.split(r"[。！？!?；;\n]+", text)
        return [s.strip() for s in candidates if len(s.strip()) >= 8]

    def extract_entities(self, text: str) -> list[Entity]:
        found: dict[str, Entity] = {}

        for entity_type, terms in self.TERM_PATTERNS.items():
            for term in terms:
                if self._term_in_text(term, text):
                    canonical = self._normalize_entity_name(term)
                    key = canonical.lower()
                    found[key] = Entity(name=canonical, type=entity_type)

        return sorted(found.values(), key=lambda e: (e.type, e.name.lower()))

    def _is_noise_entity(self, name: str, entity_type: str) -> bool:
        normalized = self._normalize_entity_name(name or "").strip()
        if not normalized:
            return True
        if normalized in self.STOP_ENTITY_NAMES or normalized.lower() in self.STOP_ENTITY_NAMES:
            return True
        return len(normalized) <= 1 and self._has_chinese(normalized)

    def _valid_relation_pair(
        self,
        rel_type: str,
        source: str,
        target: str,
        source_type: str,
        target_type: str,
    ) -> bool:
        if not source or not target or source.lower() == target.lower():
            return False
        if self._is_noise_entity(source, source_type) or self._is_noise_entity(target, target_type):
            return False

        if rel_type == "offloads_to":
            source_terms = ("任务", "子任务", "任务DAG", "计算负载", "负载", "业务", "请求", "task", "load")
            target_terms = (
                "MEC", "边缘服务器", "无人机", "LEO", "边缘节点", "计算节点",
                "边缘设备", "edge server", "UAV", "server", "卫星",
            )
            source_is_task = any(term.lower() in source.lower() for term in source_terms)
            target_is_carrier = (
                any(term.lower() in target.lower() for term in target_terms)
                or target_type in {"NETWORK_ENTITY", "RESOURCE"}
            )
            return source_is_task and target_is_carrier

        constraints = self.RELATION_TYPE_CONSTRAINTS.get(rel_type)
        if not constraints:
            return True
        allowed_sources, allowed_targets = constraints
        return source_type in allowed_sources and target_type in allowed_targets

    def _infer_relation_type(self, sentence: str) -> str:
        lower_sent = sentence.lower()

        for candidate, hints in self.RELATION_HINTS.items():
            for hint in hints:
                if self._has_chinese(hint):
                    if hint in sentence:
                        return candidate
                else:
                    if hint.lower() in lower_sent:
                        return candidate

        return "related_to"

    def extract_relations(
        self,
        text: str,
        entities: list[Entity],
        max_pairs: int = 30,
    ) -> list[Relation]:
        if len(entities) < 2:
            return []

        entity_type_map = {e.name.lower(): e.type for e in entities}
        entity_names = [e.name for e in entities]
        sentences = self._split_sentences(text)

        relations: set[Relation] = set()

        for sent in sentences:
            mentioned = [
                name for name in entity_names
                if self._entity_mentioned_in_text(name, sent)
            ]

            # 去重，保持原顺序
            mentioned = list(dict.fromkeys(mentioned))
            mentioned = [
                name for name in mentioned
                if not self._is_noise_entity(name, entity_type_map.get(name.lower(), "UNKNOWN"))
            ]

            if len(mentioned) < 2:
                continue

            rel_type = self._infer_relation_type(sent)

            # 每句话最多取前 8 个实体，避免一段专利文本生成过密全连接图
            for a, b in itertools.combinations(mentioned[:8], 2):
                if a.lower() == b.lower():
                    continue
                source_type = entity_type_map.get(a.lower(), "UNKNOWN")
                target_type = entity_type_map.get(b.lower(), "UNKNOWN")
                if not self._valid_relation_pair(rel_type, a, b, source_type, target_type):
                    continue

                relations.add(
                    Relation(
                        source=a,
                        target=b,
                        relation=rel_type,
                        evidence=sent[:300],
                        source_type=source_type,
                        target_type=target_type,
                        extractor="rule",
                    )
                )

                if len(relations) >= max_pairs:
                    return list(relations)

        return list(relations)

    def extract(
        self,
        text: str,
        use_llm: bool = True,
    ) -> tuple[list[Entity], list[Relation], dict]:
        rule_entities = self.extract_entities(text)
        rule_relations = self.extract_relations(text, rule_entities)

        entity_map = {e.name.lower(): e for e in rule_entities}
        relation_map = {
            (r.source.lower(), r.relation, r.target.lower()): r
            for r in rule_relations
        }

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

                source = self._normalize_entity_name(source)
                target = self._normalize_entity_name(target)

                entity_map.setdefault(source.lower(), Entity(source, source_type))
                entity_map.setdefault(target.lower(), Entity(target, target_type))

                key = (source.lower(), relation, target.lower())
                relation_map[key] = Relation(
                    source=source,
                    target=target,
                    relation=relation,
                    evidence=evidence,
                    source_type=source_type,
                    target_type=target_type,
                    extractor="llm",
                )

        entities = sorted(entity_map.values(), key=lambda e: (e.type, e.name.lower()))
        relations = list(relation_map.values())

        meta = {
            "rule_entities": len(rule_entities),
            "rule_relations": len(rule_relations),
            "llm_triples": llm_triple_count,
            "final_entities": len(entities),
            "final_relations": len(relations),
        }

        return entities, relations, meta
