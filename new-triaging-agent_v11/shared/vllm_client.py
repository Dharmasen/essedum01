# file: vllm_client.py
"""
LLM client (Gemma via LiteLLM) shared by the Essedum mock agents.

Adapted from LEOSRVC-56483-leo1311/LEOSAGENTSERVICEQUAL-0002/src/vllm_client.py.
Same VLLMClient interface (query_vllm / invoke), but calls the Gemma model through
LiteLLM's OpenAI-compatible chat API and traces every call in Langfuse.

Env vars:
    LITELLM_API_KEY      LiteLLM key for the gemma model (required)
    LITELLM_BASE_URL     OpenAI-compatible base URL (default: http://litellm.aipns.svc.cluster.local:4000/v1)
    LITELLM_MODEL        model name in LiteLLM (default: gemma4)
    LANGFUSE_SECRET_KEY / LANGFUSE_PUBLIC_KEY   Langfuse keys (tracing skipped if unset)
    LANGFUSE_HOST        default: https://essedum-lfn.infosys.com
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

from shared.tracing import start_generation


class VLLMClient:
    """Client for the Gemma model via LiteLLM, with a LangChain-style invoke()."""

    def __init__(
        self,
        url: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 500,
        timeout: int = 120,
        name: str = "llm-call",
    ):
        base = url or os.getenv("LITELLM_BASE_URL", "http://litellm.aipns.svc.cluster.local:4000/v1")
        self.url = base.rstrip("/") + "/chat/completions"
        self.model_name = model_name or os.getenv("LITELLM_MODEL", "gemma4")
        self.api_key = api_key or os.getenv("LITELLM_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.name = name
        logger.info(f"Initialized LLM client: {self.url} with model {self.model_name}")

    def _chat(self, messages: List[Dict[str, str]], max_tokens=None, temperature=None) -> Optional[str]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": 0.9,
            "n": 1,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        gen = start_generation(self.name, self.model_name, messages)

        err = None
        response = None
        text = None
        try:
            start = time.time()
            response = requests.post(self.url, json=payload, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
            logger.info(f"LLM response received in {time.time() - start:.2f}s")
        except requests.exceptions.Timeout:
            err = f"Request timed out after {self.timeout} seconds"
        except requests.exceptions.ConnectionError:
            err = f"Could not connect to LLM at {self.url}"
        except requests.exceptions.RequestException as e:
            err = f"Error querying LLM: {e}"
        except (KeyError, IndexError, ValueError) as e:
            err = f"Error parsing response: {e}"
            logger.debug(f"Response: {response.text if response is not None else 'No response'}")

        gen.end(output=text, error=err)
        if err:
            logger.error(err)
            return None
        return text

    def query_vllm(self, prompt: str, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> Optional[str]:
        """Send a single prompt; returns generated text or None on error."""
        return self._chat([{"role": "user", "content": prompt}], max_tokens, temperature)

    def invoke(self, messages: List[Any]) -> "VLLMResponse":
        """Invoke with LangChain-style messages (or dicts/strings)."""
        text = self._chat(self._to_chat_messages(messages))
        return VLLMResponse(content=text if text is not None else "Error: Failed to get response from LLM")

    @staticmethod
    def _to_chat_messages(messages: List[Any]) -> List[Dict[str, str]]:
        out = []
        for msg in messages:
            if isinstance(msg, dict):
                msg_type = msg.get("role") or msg.get("type", "human")
                content = msg.get("content", "")
            elif hasattr(msg, "content"):
                msg_type = msg.__class__.__name__
                content = msg.content
            else:
                msg_type, content = "human", str(msg)
            if "System" in msg_type or msg_type == "system":
                role = "system"
            elif "AI" in msg_type or msg_type in ("ai", "assistant"):
                role = "assistant"
            else:
                role = "user"
            out.append({"role": role, "content": content})
        return out


class VLLMResponse:
    """Response object compatible with LangChain response format."""

    def __init__(self, content: str):
        self.content = content

    def __str__(self):
        return self.content

    def __repr__(self):
        return f"VLLMResponse(content={self.content[:100]}...)"
