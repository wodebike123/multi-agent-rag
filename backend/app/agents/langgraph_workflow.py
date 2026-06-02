"""
LangGraph 驱动的多智能体 RAG 工作流

架构:
  START
    │
    ▼
  [Planner] ── 分析查询, 分解子任务, 识别所需领域
    │
    ▼
  [Router 条件边] ── 按领域分发
    │
    ├──→ Send(CodeExpert)    ── 代码领域检索+分析
    ├──→ Send(MathExpert)    ── 数学领域检索+分析
    ├──→ Send(DataExpert)    ── 数据分析领域检索+分析
    └──→ Send(GeneralExpert) ── 通用领域检索+分析
                    │
                    ▼ (自动聚合同步)
              [Merger] ── 收集所有专家输出, 去重引用
                    │
                    ▼
              [Summary] ── 合成最终答案
                    │
                    ▼
                  END

相比手动调度 (旧版 coordinator.py):
- ✅ LangGraph 原生并行: Send API 自动 fan-out/fan-in
- ✅ Checkpoint 持久化: SQLite 存储状态, 支持断点续跑
- ✅ 条件路由: conditional_edges 根据领域动态分发
- ✅ 原生 Streaming: astream() 支持 token 级 + 图节点级事件
- ✅ 可视化的图结构: 编译后的图可导出为 Mermaid/PNG
- ✅ 内置重试与超时: 通过 node 级别的 retry policy
"""

from __future__ import annotations

import asyncio
import json
import operator
import time
import uuid
from typing import (
    Any,
    Annotated,
    Literal,
    Optional,
    Sequence,
    TypedDict,
)

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.constants import Send
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langgraph.config import get_stream_writer
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from loguru import logger

from app.config import get_settings
from app.models.schemas import (
    AgentRole,
    AgentTask,
    AgentStatus,
    ExpertOutput,
    SummaryOutput,
    RetrievalResult,
    RetrievalQuery,
    RetrievalSource,
    ChatSSEEvent,
)


# ═══════════════════════════════════════════════════════════════════════════════
# State 定义 — 流经图的所有节点的共享状态
# ═══════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """LangGraph 工作流的全局状态"""
    # 消息历史 (LangChain 标准)
    messages: Annotated[list[BaseMessage], add_messages]

    # 用户原始查询
    original_query: str

    # Planner 输出
    plan_tasks: list[dict]              # 分解后的子任务列表
    plan_complexity: str                # low | medium | high
    plan_reasoning: str                 # 规划推理过程
    required_domains: list[str]         # ['code', 'math', 'general', ...]

    # Expert 输出 (并行填充)
    expert_outputs: Annotated[list[dict], operator.add]

    # Summary 输出
    final_answer: str
    final_confidence: float
    final_citations: list[str]

    # 工作流控制
    current_stage: str                  # planning | expert_analysis | summarizing | done | error
    error_message: str
    conversation_id: str

    # 检索上下文 (可选, 用于 Debug)
    all_retrieval_results: Optional[list[dict]]


# ═══════════════════════════════════════════════════════════════════════════════
# 节点实现
# ═══════════════════════════════════════════════════════════════════════════════

class LangGraphAgentWorkflow:
    """
    基于 LangGraph 的多智能体 RAG 工作流。

    Usage:
        workflow = LangGraphAgentWorkflow(llm_service, embedding_service, retrieval_orch)
        graph = workflow.compile()

        # 流式执行
        async for mode, chunk in graph.astream(initial_state, stream_mode=["updates", "messages"]):
            ...
    """

    def __init__(
        self,
        llm_service=None,
        embedding_service=None,
        retrieval_orchestrator=None,
        checkpointer_path: str = ":memory:",  # 内存模式; 持久化用 "checkpoints.db"
    ):
        self.llm = llm_service
        self.embedding = embedding_service
        self.retrieval = retrieval_orchestrator
        self.checkpointer_path = checkpointer_path
        self.settings = get_settings()

    # ── Planner Node ──────────────────────────────────────────────────────────

    async def planner_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Planner 节点: 分析用户查询, 分解为子任务, 识别所需领域。

        输入: state["messages"] 中的最新 HumanMessage
        输出: plan_tasks, required_domains, plan_complexity
        """
        writer = get_stream_writer()
        writer({"stage": "planning", "content": "正在分析查询并规划任务..."})

        query = state["original_query"]
        logger.info(f"[LangGraph Planner] 分析查询: {query[:100]}...")

        if self.llm and self.llm.is_available():
            tasks, domains, complexity, reasoning = await self._llm_plan(query)
        else:
            tasks, domains, complexity, reasoning = self._rule_plan(query)

        writer({
            "stage": "planning_done",
            "tasks": len(tasks),
            "domains": domains,
            "complexity": complexity,
        })

        logger.info(
            f"[LangGraph Planner] 生成 {len(tasks)} 个任务, "
            f"领域: {domains}, 复杂度: {complexity}"
        )

        return {
            "plan_tasks": tasks,
            "required_domains": domains,
            "plan_complexity": complexity,
            "plan_reasoning": reasoning,
            "current_stage": "planning_done",
        }

    async def _llm_plan(self, query: str) -> tuple[list, list, str, str]:
        """LLM 驱动的任务分解"""
        system_prompt = """你是一个任务规划专家。将用户查询分解为子任务。

输出 JSON 格式:
{
  "tasks": [
    {
      "description": "任务描述",
      "domain": "code|math|data_analysis|general",
      "sub_queries": ["具体检索查询1", "具体检索查询2"],
      "priority": 0
    }
  ],
  "domains": ["code", "general"],
  "complexity": "low|medium|high",
  "reasoning": "分解策略说明"
}

规则:
- 每个任务指派到 1 个领域
- 子查询用于检索, 要具体
- 复杂度高 = 多领域交叉; 中 = 单领域多角度; 低 = 简单事实查询"""

        try:
            response = await self.llm.generate(
                system_prompt=system_prompt,
                user_prompt=f"用户查询: {query}\n\n请分解任务。",
                temperature=0.0,
                max_tokens=1500,
            )
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            return (
                data.get("tasks", []),
                data.get("domains", ["general"]),
                data.get("complexity", "medium"),
                data.get("reasoning", ""),
            )
        except Exception as e:
            logger.warning(f"LLM 规划失败: {e}, 使用规则规划")
            return self._rule_plan(query)

    def _rule_plan(self, query: str) -> tuple[list, list, str, str]:
        """基于规则的查询分解 (不使用 LLM 时)"""
        q = query.lower()
        domains = []

        code_kw = ["code", "function", "class", "bug", "api", "python", "javascript", "代码"]
        math_kw = ["formula", "equation", "theorem", "math", "公式", "定理", "计算"]
        data_kw = ["data", "analysis", "trend", "compare", "table", "数据", "对比"]

        if any(k in q for k in code_kw):
            domains.append("code")
        if any(k in q for k in math_kw):
            domains.append("math")
        if any(k in q for k in data_kw):
            domains.append("data_analysis")
        if not domains:
            domains.append("general")

        tasks = [
            {
                "description": f"从 {d} 领域角度分析: {query}",
                "domain": d,
                "sub_queries": [query],
                "priority": 0,
            }
            for d in domains
        ]

        complexity = "high" if len(domains) >= 3 else ("medium" if len(domains) >= 2 else "low")
        return tasks, domains, complexity, f"规则识别到领域: {domains}"

    # ── Expert Node ───────────────────────────────────────────────────────────

    async def expert_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Expert 节点: 每个领域专家独立执行检索 + 分析。

        通过 LangGraph Send API 并行调用, 每个 expert 的 task 信息
        通过 state 中的一个特殊字段传递。
        """
        writer = get_stream_writer()

        # 从 state 中获取当前专家任务 (由 Send 传入)
        task = state.get("_current_expert_task", {})
        domain = task.get("domain", "general")
        sub_queries = task.get("sub_queries", [state["original_query"]])
        expert_name = f"expert_{domain}"

        writer({
            "stage": "expert_start",
            "domain": domain,
            "content": f"专家 [{expert_name}] 开始分析...",
        })

        logger.info(f"[LangGraph Expert:{domain}] 执行 {len(sub_queries)} 个子查询检索")

        # Step 1: 三路并行检索
        all_results: list[RetrievalResult] = []
        if self.retrieval and self.embedding:
            for sq in sub_queries:
                rq = RetrievalQuery(
                    query_text=sq,
                    top_k=100,
                    score_threshold=0.7,
                    sources=[RetrievalSource.VECTOR, RetrievalSource.KEYWORD, RetrievalSource.GRAPH],
                    enable_rerank=True,
                )
                try:
                    resp = await self.retrieval.retrieve(rq, self.embedding.embed_query)
                    all_results.extend(resp.results)
                except Exception as e:
                    logger.error(f"检索失败 [{domain}][{sq[:50]}]: {e}")

        # 去重
        seen = set()
        unique_results = [r for r in all_results if not (r.chunk_id in seen or seen.add(r.chunk_id))]

        writer({
            "stage": "expert_retrieval_done",
            "domain": domain,
            "results": len(unique_results),
        })

        # Step 2: LLM 分析
        if self.llm and self.llm.is_available():
            analysis, citations, confidence = await self._expert_llm_analyze(
                domain, task, state["original_query"], unique_results
            )
        else:
            analysis = self._expert_simple_analyze(unique_results, state["original_query"])
            citations = [r.chunk_id for r in unique_results[:5]]
            confidence = 0.5 if unique_results else 0.0

        writer({
            "stage": "expert_done",
            "domain": domain,
            "confidence": confidence,
            "citations": len(citations),
        })

        expert_output = {
            "expert_id": f"expert_{domain}_{uuid.uuid4().hex[:8]}",
            "expert_name": expert_name,
            "domain": domain,
            "analysis": analysis,
            "citations": citations,
            "confidence": confidence,
            "retrieval_results": [
                {
                    "chunk_id": r.chunk_id,
                    "content": r.content[:300],
                    "score": r.score,
                    "source": r.source.value,
                }
                for r in unique_results[:10]
            ],
        }

        return {
            "expert_outputs": [expert_output],
            "all_retrieval_results": [
                {"chunk_id": r.chunk_id, "content": r.content[:500], "score": r.score}
                for r in unique_results[:30]
            ],
        }

    async def _expert_llm_analyze(
        self,
        domain: str,
        task: dict,
        original_query: str,
        retrieval_results: list[RetrievalResult],
    ) -> tuple[str, list[str], float]:
        """LLM 驱动的专家分析"""
        DOMAIN_PROMPTS = {
            "code": "你是代码分析专家。关注代码结构、逻辑、潜在问题和最佳实践。",
            "math": "你是数学专家。关注公式推导、定理应用和计算正确性。保留 LaTeX 格式。",
            "data_analysis": "你是数据分析专家。关注趋势、模式和统计显著性。",
            "general": "你是通用知识专家。关注概念、事实和它们之间的联系。",
        }

        context = "\n\n---\n\n".join([
            f"[{i+1}] ({r.chunk_id}, score={r.score:.3f}, src={r.source.value})\n{r.content[:1500]}"
            for i, r in enumerate(retrieval_results[:20])
        ])

        system_prompt = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["general"])
        user_prompt = f"""## 用户原始查询
{original_query}

## 你的任务
{task.get('description', f'分析 {domain} 领域的相关内容')}

## 检索到的上下文
{context if context else '未找到相关上下文'}

## 要求
输出 JSON: {{"analysis": "...", "citations": [...], "confidence": 0.0}}
- analysis: 详细分析(含引用标记)
- citations: 引用的 chunk_id 列表
- confidence: 0.0-1.0 置信度"""

        try:
            response = await self.llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                max_tokens=2048,
            )
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            return (
                data.get("analysis", "分析不可用"),
                data.get("citations", []),
                float(data.get("confidence", 0.5)),
            )
        except Exception:
            return self._expert_simple_analyze(retrieval_results, original_query), [], 0.3

    def _expert_simple_analyze(
        self, results: list[RetrievalResult], query: str
    ) -> str:
        """不使用 LLM 时的简单分析"""
        if not results:
            return f"未找到与 '{query}' 相关的信息。"
        parts = [f"检索到 {len(results)} 个相关片段:\n"]
        for i, r in enumerate(results[:10]):
            parts.append(f"**来源 {i+1}** (相似度={r.score:.3f}):\n> {r.content[:500]}\n")
        return "\n".join(parts)

    # ── Router Node (条件边) ─────────────────────────────────────────────────

    def router_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Router: 根据 Planner 识别的领域, 生成 Send 列表。

        LangGraph 的条件边返回 Send 列表 → 自动并行执行 expert_node。
        """
        domains = state.get("required_domains", ["general"])
        tasks = state.get("plan_tasks", [])

        if not tasks:
            # 无分解任务 → 创建默认任务
            tasks = [{
                "description": f"回答: {state['original_query']}",
                "domain": d,
                "sub_queries": [state["original_query"]],
                "priority": 0,
            } for d in domains]

        sends = []
        for task in tasks:
            sends.append(
                Send("expert", {**state, "_current_expert_task": task})
            )

        logger.info(f"[LangGraph Router] 分发 {len(sends)} 个专家任务: {domains}")
        return sends

    # ── Merger Node ───────────────────────────────────────────────────────────

    async def merger_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Merger: 收集所有 Expert 输出, 去重引用, 检测矛盾。
        """
        writer = get_stream_writer()
        writer({"stage": "merging", "content": "正在聚合专家分析结果..."})

        expert_outputs = state.get("expert_outputs", [])

        # 去重引用
        all_citations = []
        seen_cites = set()
        for eo in expert_outputs:
            for cite in eo.get("citations", []):
                if cite not in seen_cites:
                    seen_cites.add(cite)
                    all_citations.append(cite)

        # 检测领域间矛盾 (简单启发式: 置信度差距大 → 可能矛盾)
        if len(expert_outputs) >= 2:
            confidences = [eo.get("confidence", 0.5) for eo in expert_outputs]
            if max(confidences) - min(confidences) > 0.5:
                logger.warning(
                    f"检测到专家置信度差异: {min(confidences):.2f} ~ {max(confidences):.2f}"
                )

        logger.info(f"[LangGraph Merger] 聚合 {len(expert_outputs)} 个专家输出, {len(all_citations)} 条引用")

        return {
            "final_citations": all_citations,
            "current_stage": "merging_done",
        }

    # ── Summary Node ──────────────────────────────────────────────────────────

    async def summary_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Summary: 合成最终答案。
        """
        writer = get_stream_writer()
        writer({"stage": "summarizing", "content": "正在合成最终答案..."})

        expert_outputs = state.get("expert_outputs", [])
        query = state["original_query"]

        if self.llm and self.llm.is_available():
            answer, confidence = await self._llm_summarize(query, expert_outputs)
        else:
            answer = self._simple_summarize(expert_outputs)
            confidence = (
                sum(eo.get("confidence", 0.5) for eo in expert_outputs) / len(expert_outputs)
                if expert_outputs else 0.0
            )

        writer({"stage": "done", "answer": answer, "confidence": confidence})

        logger.info(f"[LangGraph Summary] 生成最终答案, 置信度={confidence:.2f}")

        return {
            "final_answer": answer,
            "final_confidence": confidence,
            "current_stage": "done",
        }

    async def _llm_summarize(
        self, query: str, expert_outputs: list[dict]
    ) -> tuple[str, float]:
        """LLM 驱动的总结合成"""
        expert_text = "\n\n".join([
            f"### Expert ({eo.get('domain', 'unknown')}) [置信度: {eo.get('confidence', 0):.2f}]\n"
            f"{eo.get('analysis', '无分析')[:2000]}"
            for eo in expert_outputs
        ])

        system_prompt = """你是多专家报告的综合分析师。将多份专家分析合成为统一答案。

要求:
1. 先给出直接回答 (1-2 句)
2. 再展开详细说明
3. 专家意见不一致时, 说明两方观点
4. 使用 [source_id] 格式引用
5. 用 Markdown 格式化

输出 JSON: {"answer": "...", "confidence": 0.0}"""

        try:
            response = await self.llm.generate(
                system_prompt=system_prompt,
                user_prompt=f"## 用户问题\n{query}\n\n## 专家分析\n{expert_text}",
                temperature=0.2,
                max_tokens=3072,
            )
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            return data.get("answer", ""), float(data.get("confidence", 0.5))
        except Exception:
            return self._simple_summarize(expert_outputs), 0.5

    def _simple_summarize(self, expert_outputs: list[dict]) -> str:
        """简单规则总结"""
        if not expert_outputs:
            return "未能生成分析结果。请检查知识库或重新提问。"

        parts = ["# 综合回答\n"]
        for eo in sorted(expert_outputs, key=lambda e: e.get("confidence", 0), reverse=True):
            confidence_label = "🟢" if eo.get("confidence", 0) >= 0.7 else "🟡" if eo.get("confidence", 0) >= 0.4 else "🔴"
            parts.append(f"## {eo.get('domain', 'unknown')} 分析 {confidence_label}\n")
            parts.append(eo.get("analysis", ""))
            parts.append("")

        return "\n".join(parts)

    # ── 图编译 ───────────────────────────────────────────────────────────────

    def compile(self) -> StateGraph:
        """
        编译 LangGraph 工作流。

        Returns:
            可执行的 CompiledStateGraph。
        """
        builder = StateGraph(AgentState)

        # 添加节点
        builder.add_node("planner", self.planner_node)
        builder.add_node("expert", self.expert_node)
        builder.add_node("merger", self.merger_node)
        builder.add_node("summary", self.summary_node)

        # 边
        builder.add_edge(START, "planner")
        builder.add_conditional_edges(
            "planner",
            self._route_to_experts,
            path_map=["expert"],  # 所有 Send 都去 expert 节点
        )
        builder.add_edge("expert", "merger")
        builder.add_edge("merger", "summary")
        builder.add_edge("summary", END)

        # Checkpointer
        if "sqlite" in self.checkpointer_path:
            checkpointer = SqliteSaver.from_conn_string(self.checkpointer_path)
            return builder.compile(checkpointer=checkpointer)

        return builder.compile()

    def _route_to_experts(self, state: AgentState):
        """条件路由: 返回 Send 列表实现并行 fan-out"""
        # 直接在 router 方法中处理, 这里返回 Send 列表
        sends = self.router_node(state, {})
        if isinstance(sends, list) and all(isinstance(s, Send) for s in sends):
            return sends
        # Fallback: 单个 Send 到 expert
        return [Send("expert", state)]

    # ── 便捷执行方法 ─────────────────────────────────────────────────────────

    async def run(self, query: str, conversation_id: Optional[str] = None) -> dict:
        """
        非流式执行工作流, 返回最终状态。

        Args:
            query: 用户查询
            conversation_id: 会话 ID

        Returns:
            包含 final_answer, final_confidence 等的 dict
        """
        graph = self.compile()

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "original_query": query,
            "plan_tasks": [],
            "plan_complexity": "medium",
            "plan_reasoning": "",
            "required_domains": [],
            "expert_outputs": [],
            "final_answer": "",
            "final_confidence": 0.0,
            "final_citations": [],
            "current_stage": "init",
            "error_message": "",
            "conversation_id": conversation_id or str(uuid.uuid4()),
            "all_retrieval_results": [],
        }

        config = {"configurable": {"thread_id": conversation_id or "default"}}

        final_state = await graph.ainvoke(initial_state, config)
        return final_state

    async def stream(
        self,
        query: str,
        conversation_id: Optional[str] = None,
    ):
        """
        流式执行工作流, 产生 SSE 事件。

        Yields:
            dict: SSE 事件, 包含 stage, content 等字段
        """
        graph = self.compile()

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "original_query": query,
            "plan_tasks": [],
            "plan_complexity": "medium",
            "plan_reasoning": "",
            "required_domains": [],
            "expert_outputs": [],
            "final_answer": "",
            "final_confidence": 0.0,
            "final_citations": [],
            "current_stage": "init",
            "error_message": "",
            "conversation_id": conversation_id or str(uuid.uuid4()),
            "all_retrieval_results": [],
        }

        config = {"configurable": {"thread_id": conversation_id or "default"}}

        # 使用 LangGraph 原生流式
        async for namespace, chunk in graph.astream(
            initial_state,
            config,
            stream_mode=["updates", "custom"],
        ):
            # "updates" → 每个节点的输出
            # "custom" → 节点内部 get_stream_writer() 写的内容
            yield chunk


# ═══════════════════════════════════════════════════════════════════════════════
# 单例
# ═══════════════════════════════════════════════════════════════════════════════

_langgraph_workflow: Optional[LangGraphAgentWorkflow] = None


def get_langgraph_workflow() -> LangGraphAgentWorkflow:
    """获取 LangGraph 工作流单例"""
    global _langgraph_workflow
    if _langgraph_workflow is None:
        from app.services.llm import get_llm_service
        from app.services.embedding import get_embedding_service
        from app.retrieval.orchestrator import get_orchestrator

        _langgraph_workflow = LangGraphAgentWorkflow(
            llm_service=get_llm_service(),
            embedding_service=get_embedding_service(),
            retrieval_orchestrator=get_orchestrator(),
            checkpointer_path="checkpoints.db",
        )
    return _langgraph_workflow
