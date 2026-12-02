import math
from collections.abc import Generator
from typing import Any, Literal

from dify_plugin import Tool
from dify_plugin.entities.model import EmbeddingInputType
from dify_plugin.entities.model.text_embedding import TextEmbeddingModelConfig
from dify_plugin.entities.tool import ToolInvokeMessage

from emeans_tools_lib.batching import BudgetExceeded, EmbeddingError
from emeans_tools_lib.client import EmeansClient, SidecarError
from emeans_tools_lib.cluster_flow import run_cluster
from emeans_tools_lib.dedup_flow import DedupInputError, detect_input

DEFAULT_CLUSTER_SIZE = 10
DEFAULT_R = 3
DEFAULT_UNUSED_THRESHOLD = 0.1
DEFAULT_MAX_CHUNKS = 2000
MAX_CHUNKS_LIMIT = 5000
MODES = ("reorder", "representatives")
REPRESENTATIVES = ("closest", "top_r")

# Tests replace this to inject a mock transport.
_client_factory = EmeansClient.from_credentials


def _clamp(value: Any, default: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value or default)))


def _unit_interval(value: Any, default: float, name: str) -> float:
    """Parse a number in [0, 1). Only None or blank means default; 0 is a real value."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise DedupInputError(f"`{name}` must be a number.") from None
    if math.isnan(parsed) or not 0 <= parsed < 1:
        raise DedupInputError(f"`{name}` must be at least 0 and below 1.")
    return parsed


def _choice(value: Any, default: str, allowed: tuple[str, ...], name: str) -> str:
    value = value or default
    if value not in allowed:
        raise DedupInputError(f"`{name}` must be one of: {', '.join(allowed)}.")
    return value


def run_tool(
    tool: Tool, tool_parameters: dict[str, Any], kind: Literal["general", "parent_child"]
) -> Generator[ToolInvokeMessage]:
    """Shared implementation of both cluster tools (general and parent-child input)."""
    try:
        if kind == "general":
            inp = detect_input(tool_parameters.get("chunks"), None, expect="general")
        else:
            inp = detect_input(
                None, tool_parameters.get("parent_child_chunks"), expect="parent_child"
            )
        model_config = TextEmbeddingModelConfig(**tool_parameters["embedding_model"])
        cluster_size = _clamp(tool_parameters.get("cluster_size"), DEFAULT_CLUSTER_SIZE, 2, 500)
        raw_k = tool_parameters.get("k")
        k = _clamp(raw_k, 1, 1, 5000) if raw_k not in (None, "", 0) else None
        unused_threshold = _unit_interval(
            tool_parameters.get("unused_threshold"), DEFAULT_UNUSED_THRESHOLD, "unused_threshold"
        )
        mode = _choice(tool_parameters.get("mode"), "reorder", MODES, "mode")
        representative = _choice(
            tool_parameters.get("representative"), "closest", REPRESENTATIVES, "representative"
        )
        r = _clamp(tool_parameters.get("r"), DEFAULT_R, 1, 50)
        max_chunks = _clamp(
            tool_parameters.get("max_chunks"), DEFAULT_MAX_CHUNKS, 1, MAX_CHUNKS_LIMIT
        )

        def embed_fn(batch: list[str]) -> list[list[float]]:
            return tool.session.model.text_embedding.invoke(
                model_config=model_config,
                texts=batch,
                input_type=EmbeddingInputType.DOCUMENT,
            ).embeddings

        with _client_factory(tool.runtime.credentials) as client:
            outcome = run_cluster(
                inp,
                embed_fn=embed_fn,
                client=client,
                cluster_size=cluster_size,
                k=k,
                unused_threshold=unused_threshold,
                mode=mode,  # type: ignore[arg-type]
                representative=representative,  # type: ignore[arg-type]
                r=r,
                max_chunks=max_chunks,
            )
    except (SidecarError, DedupInputError, EmbeddingError, BudgetExceeded):
        raise
    except Exception as e:  # noqa: BLE001 - sanitised on purpose so headers/keys cannot leak
        raise RuntimeError(f"emeans_cluster failed: {type(e).__name__}") from None

    yield tool.create_variable_message("result", outcome.result)
    yield tool.create_variable_message("labels", outcome.labels)
    yield tool.create_variable_message("cluster_sizes", outcome.cluster_sizes)
    yield tool.create_variable_message("clusters", outcome.clusters)
    yield tool.create_text_message(outcome.summary)


class EmeansCluster(Tool):
    kind: Literal["general", "parent_child"] = "general"

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        yield from run_tool(self, tool_parameters, self.kind)
