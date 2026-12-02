from collections.abc import Generator
from typing import Any, Literal

from dify_plugin import Tool
from dify_plugin.entities.model import EmbeddingInputType
from dify_plugin.entities.model.text_embedding import TextEmbeddingModelConfig
from dify_plugin.entities.tool import ToolInvokeMessage

from emeans_tools_lib.batching import BudgetExceeded, EmbeddingError
from emeans_tools_lib.client import EmeansClient, SidecarError
from emeans_tools_lib.dedup_flow import DedupInputError, detect_input, run_dedup

DEFAULT_THRESHOLD = 0.95
DEFAULT_MAX_CHUNKS = 2000
MAX_CHUNKS_LIMIT = 5000

# Tests replace this to inject a mock transport.
_client_factory = EmeansClient.from_credentials


def run_tool(
    tool: Tool, tool_parameters: dict[str, Any], kind: Literal["general", "parent_child"]
) -> Generator[ToolInvokeMessage]:
    """Shared implementation of both dedup tools (general and parent-child input)."""
    try:
        if kind == "general":
            inp = detect_input(tool_parameters.get("chunks"), None, expect="general")
        else:
            inp = detect_input(
                None, tool_parameters.get("parent_child_chunks"), expect="parent_child"
            )
        model_config = TextEmbeddingModelConfig(**tool_parameters["embedding_model"])
        threshold = float(tool_parameters.get("threshold") or DEFAULT_THRESHOLD)
        max_chunks = int(tool_parameters.get("max_chunks") or DEFAULT_MAX_CHUNKS)
        max_chunks = max(1, min(MAX_CHUNKS_LIMIT, max_chunks))
        level = tool_parameters.get("dedup_level") or "parent"
        if level not in ("parent", "child"):
            raise DedupInputError("`dedup_level` must be `parent` or `child`.")

        method = tool_parameters.get("method") or "auto"
        if method not in ("auto", "exact", "hybrid"):
            raise DedupInputError("`method` must be auto, exact or hybrid.")

        def embed_fn(batch: list[str]) -> list[list[float]]:
            return tool.session.model.text_embedding.invoke(
                model_config=model_config,
                texts=batch,
                input_type=EmbeddingInputType.DOCUMENT,
            ).embeddings

        with _client_factory(tool.runtime.credentials) as client:
            outcome = run_dedup(
                inp,
                embed_fn=embed_fn,
                client=client,
                threshold=threshold,
                dedup_level=level if kind == "parent_child" else "parent",
                max_chunks=max_chunks,
                method=method,
            )
    except (SidecarError, DedupInputError, EmbeddingError, BudgetExceeded):
        raise
    except Exception as e:  # noqa: BLE001 - sanitised on purpose so headers/keys cannot leak
        raise RuntimeError(f"emeans_dedup failed: {type(e).__name__}") from None

    yield tool.create_variable_message("result", outcome.result)
    yield tool.create_variable_message("report", outcome.report)
    yield tool.create_text_message(outcome.summary)


class EmeansDedup(Tool):
    kind: Literal["general", "parent_child"] = "general"

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        yield from run_tool(self, tool_parameters, self.kind)
