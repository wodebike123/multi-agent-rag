"""
Chat API with SSE streaming for real-time agent workflow updates.

Endpoints:
- POST /api/v1/chat/stream — SSE streaming chat
- POST /api/v1/chat — Non-streaming chat
- GET /api/v1/chat/conversations — List conversations
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse
from loguru import logger

from app.models.schemas import (
    ChatRequest,
    ChatSSEEvent,
    SummaryOutput,
)
from app.agents.workflow import get_workflow, AgentWorkflow

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

# In-memory conversation store
_conversations: dict[str, list[dict]] = {}


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """
    SSE streaming chat endpoint.

    Returns Server-Sent Events for each stage of the agent workflow:
    - planning: Planner is analyzing the query
    - planning_complete: Research plan ready
    - expert_start: An expert agent begins analysis
    - expert_complete: Expert analysis finished
    - summarizing: Summary agent synthesizing
    - done: Final answer with metadata
    - error: Error information

    Usage (frontend):
        const eventSource = new EventSource('/api/v1/chat/stream');
        eventSource.onmessage = (event) => {
            const data = JSON.parse(event.data);
            // Update UI based on data.event_type
        };
    """
    if not request.conversation_id:
        request.conversation_id = str(uuid.uuid4())

    workflow = get_workflow()

    async def event_generator():
        try:
            async for event in workflow.stream(request):
                # Store in conversation history
                if request.conversation_id not in _conversations:
                    _conversations[request.conversation_id] = []
                _conversations[request.conversation_id].append({
                    "event_type": event.event_type,
                    "content": event.content,
                    "timestamp": event.timestamp.isoformat(),
                })

                # Yield SSE
                yield {
                    "event": event.event_type,
                    "data": event.model_dump_json(),
                }
        except asyncio.CancelledError:
            logger.info(f"SSE stream cancelled for conversation {request.conversation_id}")
            yield {
                "event": "error",
                "data": json.dumps({"event_type": "error", "content": "Stream cancelled"}),
            }
        except Exception as e:
            logger.exception(f"SSE stream error: {e}")
            yield {
                "event": "error",
                "data": json.dumps({
                    "event_type": "error",
                    "content": f"Internal error: {str(e)}",
                }),
            }

    return EventSourceResponse(event_generator())


@router.post("/")
async def chat(request: ChatRequest) -> dict:
    """
    Non-streaming chat endpoint.

    Executes the full workflow and returns the final summary.
    """
    if not request.conversation_id:
        request.conversation_id = str(uuid.uuid4())

    workflow = get_workflow()

    try:
        summary = await workflow.execute(request)

        if summary is None:
            raise HTTPException(status_code=500, detail="Workflow execution failed")

        # Store in conversation history
        if request.conversation_id not in _conversations:
            _conversations[request.conversation_id] = []

        _conversations[request.conversation_id].append({
            "role": "user",
            "content": request.query,
        })
        _conversations[request.conversation_id].append({
            "role": "assistant",
            "content": summary.answer,
            "metadata": {
                "confidence": summary.confidence,
                "citations": summary.citations,
                "latency_ms": summary.workflow_latency_ms,
            },
        })

        return summary.model_dump()

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Workflow timed out")
    except Exception as e:
        logger.exception(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations")
async def list_conversations():
    """List all conversations."""
    return {
        "conversations": {
            conv_id: {
                "message_count": len(msgs),
                "last_message": msgs[-1]["content"][:100] if msgs else "",
            }
            for conv_id, msgs in _conversations.items()
        }
    }


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get a conversation's message history."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "conversation_id": conversation_id,
        "messages": _conversations[conversation_id],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation."""
    if conversation_id in _conversations:
        del _conversations[conversation_id]
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Conversation not found")


# ─── LangGraph 驱动的工作流端点 ───────────────────────────────────────────────

from app.agents.langgraph_workflow import get_langgraph_workflow


@router.post("/stream/langgraph")
async def chat_stream_langgraph(request: ChatRequest):
    """
    LangGraph 驱动的 SSE 流式聊天端点。

    相比 /chat/stream (手动调度版):
    - LangGraph 原生并行: Send API 自动 fan-out
    - Checkpoint 持久化: 中断后可恢复
    - 更丰富的流事件: stage, domain, confidence, results 实时推送
    """
    if not request.conversation_id:
        request.conversation_id = str(uuid.uuid4())

    wf = get_langgraph_workflow()

    async def event_generator():
        try:
            async for chunk in wf.stream(
                query=request.query,
                conversation_id=request.conversation_id,
            ):
                if isinstance(chunk, dict):
                    stage = chunk.get("stage", "unknown")
                    yield {
                        "event": stage,
                        "data": json.dumps({
                            "event_type": stage,
                            "content": chunk.get("content", ""),
                            "metadata": {
                                k: v for k, v in chunk.items() if k != "content"
                            },
                        }),
                    }
        except asyncio.CancelledError:
            yield {
                "event": "error",
                "data": json.dumps({"event_type": "error", "content": "流已取消"}),
            }
        except Exception as e:
            logger.exception(f"LangGraph 流错误: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"event_type": "error", "content": str(e)}),
            }

    return EventSourceResponse(event_generator())


@router.post("/langgraph")
async def chat_langgraph(request: ChatRequest) -> dict:
    """
    非流式 LangGraph 聊天端点。

    执行完整工作流并返回最终状态。
    """
    if not request.conversation_id:
        request.conversation_id = str(uuid.uuid4())

    wf = get_langgraph_workflow()

    try:
        final_state = await wf.run(
            query=request.query,
            conversation_id=request.conversation_id,
        )

        return {
            "conversation_id": request.conversation_id,
            "answer": final_state.get("final_answer", ""),
            "confidence": final_state.get("final_confidence", 0.0),
            "citations": final_state.get("final_citations", []),
            "expert_count": len(final_state.get("expert_outputs", [])),
            "domains": final_state.get("required_domains", []),
            "stage": final_state.get("current_stage", "done"),
        }

    except Exception as e:
        logger.exception(f"LangGraph 执行失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
