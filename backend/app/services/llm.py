"""
LLM service — unified interface for LLM API calls.

Supports:
- OpenAI API (GPT-4, GPT-3.5)
- Local models via compatible API
- Prompt caching
- Token counting
- Retry with exponential backoff
"""

from __future__ import annotations

import time
from typing import Any, Optional

from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from loguru import logger

from app.config import get_settings
from app.monitoring.metrics import get_metrics_collector


class LLMService:
    """
    Unified LLM service with retry and metrics.

    Usage:
        llm = get_llm_service()
        response = await llm.generate(prompt="...")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.llm.openai_api_key
        self.model = model or settings.llm.llm_model
        self.temperature = settings.llm.llm_temperature
        self.max_tokens = settings.llm.llm_max_tokens
        self.metrics = get_metrics_collector()

        self._client: Optional[AsyncOpenAI] = None

    @property
    def client(self) -> AsyncOpenAI:
        """Lazy-init OpenAI client."""
        if self._client is None:
            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    def is_available(self) -> bool:
        """Check if LLM service is configured."""
        return bool(self.api_key and self.api_key != "sk-your-key-here")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((Exception,)),
    )
    async def generate(
        self,
        prompt: str = "",
        system_prompt: str = "",
        user_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> str:
        """
        Generate text via LLM.

        Args:
            prompt: Simple prompt (used as user message if system_prompt/user_prompt not set).
            system_prompt: System message.
            user_prompt: User message.
            temperature: Override default temperature.
            max_tokens: Override default max_tokens.
            model: Override default model.

        Returns:
            Generated text response.
        """
        if not self.is_available():
            logger.warning("LLM not available — returning empty response")
            return ""

        t0 = time.perf_counter()
        used_model = model or self.model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        elif prompt and not messages:
            messages.append({"role": "user", "content": prompt})
        elif prompt:
            messages.append({"role": "user", "content": prompt})

        try:
            response = await self.client.chat.completions.create(
                model=used_model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_tokens or self.max_tokens,
            )
        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise

        elapsed = (time.perf_counter() - t0) * 1000

        # Record metrics
        usage = response.usage
        if usage:
            self.metrics.record_llm_tokens("generation", usage.total_tokens)
        self.metrics.record_llm_latency(used_model, elapsed)

        content = response.choices[0].message.content or ""

        logger.debug(
            f"LLM [{used_model}]: {len(content)} chars, "
            f"{usage.total_tokens if usage else '?'} tokens, {elapsed:.0f}ms"
        )

        return content

    async def generate_stream(
        self,
        prompt: str = "",
        system_prompt: str = "",
        user_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ):
        """
        Generate text via LLM with streaming.

        Yields content chunks as they arrive.
        """
        if not self.is_available():
            yield ""
            return

        t0 = time.perf_counter()
        used_model = model or self.model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        elif prompt:
            messages.append({"role": "user", "content": prompt})

        total_tokens = 0
        try:
            stream = await self.client.chat.completions.create(
                model=used_model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                stream=True,
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    total_tokens += 1
                    yield content

        except Exception as e:
            logger.error(f"LLM streaming failed: {e}")
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        self.metrics.record_llm_tokens("generation", total_tokens)
        self.metrics.record_llm_latency(used_model, elapsed)

        logger.debug(f"LLM stream [{used_model}]: {total_tokens} tokens, {elapsed:.0f}ms")


# Singleton
_instance: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    global _instance
    if _instance is None:
        _instance = LLMService()
    return _instance
