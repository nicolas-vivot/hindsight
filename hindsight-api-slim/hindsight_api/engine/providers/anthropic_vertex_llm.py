"""
Anthropic LLM provider for models hosted on Vertex AI.

Uses the Anthropic SDK's AnthropicVertex client, which authenticates via
GCP credentials (ADC or service account) instead of an Anthropic API key.
The wire interface is identical to AnthropicLLM — all call logic is inherited.
"""

import logging
from typing import Any

from hindsight_api.engine.llm_interface import LLMInterface

from .anthropic_llm import AnthropicLLM

logger = logging.getLogger(__name__)


class AnthropicVertexLLM(AnthropicLLM):
    """
    Anthropic Claude models hosted on Vertex AI.

    Configured with ``provider="vertexai"`` and a model name carrying an
    ``anthropic/`` publisher prefix (e.g. ``anthropic/claude-sonnet-4-6``).
    The prefix is stripped before this class is instantiated; ``self.model``
    holds the bare model name.

    Authentication uses GCP credentials (ADC or an explicit service account),
    not an Anthropic API key.  All call/retry/tracing logic is inherited from
    AnthropicLLM unchanged — only the SDK client differs.
    """

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        reasoning_effort: str = "low",
        vertexai_project_id: str | None = None,
        vertexai_region: str = "us-east5",
        vertexai_credentials: Any = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        """
        Initialize Anthropic-on-Vertex provider.

        Args:
            provider: Provider name (should be "vertexai").
            api_key: Unused — GCP credentials authenticate the call.
            base_url: Unused for Vertex AI.
            model: Bare model name (``anthropic/`` prefix already stripped).
            reasoning_effort: Passed through; not used by Anthropic.
            vertexai_project_id: GCP project ID (required).
            vertexai_region: Vertex AI region.  Defaults to ``us-east5``,
                which is the primary Anthropic-on-Vertex region.
            vertexai_credentials: Optional pre-loaded Google OAuth2 credentials.
                When None, ``AsyncAnthropicVertex`` falls back to ADC.
            extra_body: Extra params merged into every Messages API call.
        """
        if not vertexai_project_id:
            raise ValueError(
                "HINDSIGHT_API_LLM_VERTEXAI_PROJECT_ID is required for Vertex AI provider. "
                "Set it to your GCP project ID."
            )

        # Bypass AnthropicLLM.__init__ (which would reject a missing api_key
        # and create a direct-API client).  Call the base LLMInterface init
        # instead so self.provider / self.model / etc. are set correctly.
        LLMInterface.__init__(self, provider, "", base_url, model, reasoning_effort, **kwargs)

        self._extra_body: dict[str, Any] = extra_body or {}

        try:
            from anthropic import AsyncAnthropicVertex

            client_kwargs: dict[str, Any] = {
                "project_id": vertexai_project_id,
                "region": vertexai_region,
            }
            if vertexai_credentials is not None:
                client_kwargs["credentials"] = vertexai_credentials

            self._client = AsyncAnthropicVertex(**client_kwargs)
            logger.info(
                f"Anthropic-on-Vertex client initialized: project={vertexai_project_id}, "
                f"region={vertexai_region}, model={self.model}, "
                f"auth={'credentials' if vertexai_credentials is not None else 'ADC'}"
            )
        except ImportError as e:
            raise RuntimeError(
                "Anthropic SDK not installed. Run: uv add anthropic or pip install anthropic"
            ) from e
