from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from comm_graphrag.services.rag import RAGService


class AgentGraphState(TypedDict, total=False):
    question: str
    mode: str
    top_k: int
    conversation_history: list[dict]
    start_time: float
    routed_mode: str
    sources: list[dict]
    graph_context: list[dict]
    graph_paths: list[dict]
    context: str
    answer: str
    trace: list[dict[str, Any]]
    response: dict[str, Any]


class AgentGraphService:
    """Minimal LangGraph Agentic RAG workflow.

    The graph is intentionally small: it plans a retrieval mode, calls existing
    RAGService tools, builds context, asks the LLM, and finalizes a response that
    matches RAGService.ask.
    """

    def __init__(self, rag_service: RAGService | None = None):
        self.rag = rag_service or RAGService()
        self.graph = self._build_graph()

    def ask(self, question: str, mode: str = "agent", top_k: int = 5, conversation_history: list[dict] | None = None) -> dict:
        if mode not in {"agent", "auto"}:
            raise ValueError(f"AgentGraphService only supports agent/auto mode, got: {mode}")

        initial_state: AgentGraphState = {
            "question": question,
            "mode": mode,
            "top_k": top_k,
            "conversation_history": conversation_history or [],
            "start_time": time.perf_counter(),
            "trace": [
                {
                    "step": "agent_graph_start",
                    "detail": "启动 LangGraph Agentic RAG 工作流",
                    "meta": {"requested_mode": mode, "top_k": top_k},
                }
            ],
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["response"]

    def _build_graph(self):
        workflow = StateGraph(AgentGraphState)
        workflow.add_node("route_query_node", self.route_query_node)
        workflow.add_node("retrieve_node", self.retrieve_node)
        workflow.add_node("build_context_node", self.build_context_node)
        workflow.add_node("generate_answer_node", self.generate_answer_node)
        workflow.add_node("finalize_node", self.finalize_node)

        workflow.set_entry_point("route_query_node")
        workflow.add_edge("route_query_node", "retrieve_node")
        workflow.add_edge("retrieve_node", "build_context_node")
        workflow.add_edge("build_context_node", "generate_answer_node")
        workflow.add_edge("generate_answer_node", "finalize_node")
        workflow.add_edge("finalize_node", END)
        return workflow.compile()

    @staticmethod
    def _append_trace(state: AgentGraphState, step: str, detail: str, meta: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return [
            *state.get("trace", []),
            {"step": step, "detail": detail, "meta": meta or {}},
        ]

    def route_query_node(self, state: AgentGraphState) -> AgentGraphState:
        decision = self.rag.router.route(state["question"])
        return {
            "routed_mode": decision.routed_mode,
            "trace": self._append_trace(
                state,
                "route_query_node",
                decision.reason,
                {
                    "requested_mode": state["mode"],
                    "routed_mode": decision.routed_mode,
                    "keywords": decision.keywords,
                },
            ),
        }

    def retrieve_node(self, state: AgentGraphState) -> AgentGraphState:
        question = state["question"]
        top_k = state["top_k"]
        routed_mode = state["routed_mode"]
        trace = state.get("trace", [])

        if routed_mode == "vector":
            hits = self.rag.vector_search_tool(question, top_k=top_k)
            graph_context: list[dict] = []
            graph_paths: list[dict] = []
            trace = [
                *trace,
                {
                    "step": "retrieve_node",
                    "detail": "调用 vector_search_tool 完成纯向量召回",
                    "meta": {"tool": "vector_search_tool", "top_k": top_k, "hit_count": len(hits)},
                },
            ]
        elif routed_mode == "graph":
            hits = self.rag.vector_search_tool(question, top_k=top_k)
            graph_context = self.rag.graph_search_tool([h["chunk_id"] for h in hits], limit=50)
            graph_paths = self.rag.graph_path_search_tool(question, max_hops=3, limit=20)
            trace = [
                *trace,
                {
                    "step": "retrieve_node",
                    "detail": "调用 vector_search_tool 获取图扩展入口 chunk",
                    "meta": {"tool": "vector_search_tool", "top_k": top_k, "hit_count": len(hits)},
                },
                {
                    "step": "retrieve_node",
                    "detail": "调用 graph_search_tool 扩展一跳图谱证据",
                    "meta": {"tool": "graph_search_tool", "context_count": len(graph_context)},
                },
                {
                    "step": "retrieve_node",
                    "detail": "调用 graph_path_search_tool 查找多跳实体路径",
                    "meta": {"tool": "graph_path_search_tool", "path_count": len(graph_paths)},
                },
            ]
        elif routed_mode == "hybrid":
            hits, graph_context = self.rag.hybrid_search_tool(question, top_k=top_k)
            graph_paths = self.rag.graph_path_search_tool(question, max_hops=3, limit=20)
            trace = [
                *trace,
                {
                    "step": "retrieve_node",
                    "detail": "调用 hybrid_search_tool 完成向量、关键词和图谱加权召回",
                    "meta": {"tool": "hybrid_search_tool", "top_k": top_k, "hit_count": len(hits), "context_count": len(graph_context)},
                },
                {
                    "step": "retrieve_node",
                    "detail": "调用 graph_path_search_tool 补充多跳实体路径",
                    "meta": {"tool": "graph_path_search_tool", "path_count": len(graph_paths)},
                },
            ]
        else:
            raise ValueError(f"Unsupported routed mode: {routed_mode}")

        return {
            "sources": hits,
            "graph_context": graph_context,
            "graph_paths": graph_paths,
            "trace": trace,
        }

    def build_context_node(self, state: AgentGraphState) -> AgentGraphState:
        context = self.rag._build_context(
            state.get("sources", []),
            state.get("graph_context", []),
            state.get("graph_paths", []),
            conversation_history=state.get("conversation_history", []),
        )
        return {
            "context": context,
            "trace": self._append_trace(
                state,
                "build_context_node",
                "拼接文档片段、一跳图谱证据和多跳路径为 LLM 上下文",
                {
                    "source_count": len(state.get("sources", [])),
                    "graph_context_count": len(state.get("graph_context", [])),
                    "graph_path_count": len(state.get("graph_paths", [])),
                    "context_chars": len(context),
                },
            ),
        }

    def generate_answer_node(self, state: AgentGraphState) -> AgentGraphState:
        answer = self.rag.llm.answer(state["question"], state.get("context", ""))
        return {
            "answer": answer,
            "trace": self._append_trace(
                state,
                "generate_answer_node",
                "调用 LLMClient.answer 基于 Agent 上下文生成答案",
                {"answer_chars": len(answer), "context_chars": len(state.get("context", ""))},
            ),
        }

    def finalize_node(self, state: AgentGraphState) -> AgentGraphState:
        latency_ms = round((time.perf_counter() - state["start_time"]) * 1000, 2)
        sources = state.get("sources", [])
        trace = self._append_trace(
            state,
            "finalize_node",
            "整理为兼容 RAGService.ask 的响应结构",
            {"latency_ms": latency_ms, "citation_count": len(sources)},
        )
        response = {
            "question": state["question"],
            "mode": state["mode"],
            "routed_mode": state.get("routed_mode"),
            "answer": state.get("answer", ""),
            "sources": sources,
            "citations": self.rag._build_citations(sources),
            "graph_context": state.get("graph_context", []),
            "graph_paths": state.get("graph_paths", []),
            "trace": trace,
            "latency_ms": latency_ms,
        }
        return {"response": response, "trace": trace}
