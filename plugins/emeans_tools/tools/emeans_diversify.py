from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.model import EmbeddingInputType
from dify_plugin.entities.model.rerank import RerankModelConfig
from dify_plugin.entities.model.text_embedding import TextEmbeddingModelConfig
from dify_plugin.entities.tool import ToolInvokeMessage

from emeans_tools_lib.batching import BudgetExceeded, EmbeddingError
from emeans_tools_lib.client import EmeansClient, SidecarError
from emeans_tools_lib.dedup_flow import DedupInputError
from emeans_tools_lib.diversify_flow import DiversifyInputError, run_diversify

DEFAULT_TOP_N = 5
METHODS = ("cluster", "mmr")

# The TEI rerank provider keeps only documents with `score >= score_threshold`, and some
# rerankers emit negative logits, so the threshold must sit below any real score.
RERANK_SCORE_FLOOR = -1e9

# Tests replace this to inject a mock transport.
_client_factory = EmeansClient.from_credentials


def _top_n(params: dict[str, Any]) -> int:
    if "top_n" not in params:
        return DEFAULT_TOP_N
    raw = params["top_n"]
    return max(0, min(100, int(raw or 0)))


def _lambda(raw: Any) -> float:
    return 0.5 if raw in (None, "") else max(0.0, min(1.0, float(raw)))


def run_tool(tool: Tool, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
    try:
        method = tool_parameters.get("method") or "cluster"
        if method not in METHODS:
            raise DiversifyInputError(f"`method` must be one of: {', '.join(METHODS)}.")
        raw_k = tool_parameters.get("k")
        k = max(1, min(100, int(raw_k))) if raw_k not in (None, "", 0) else None
        model_config = TextEmbeddingModelConfig(**tool_parameters["embedding_model"])

        def embed(input_type: EmbeddingInputType):
            def fn(batch: list[str]) -> list[list[float]]:
                return tool.session.model.text_embedding.invoke(
                    model_config=model_config, texts=batch, input_type=input_type
                ).embeddings

            return fn

        rerank_params = tool_parameters.get("rerank_model")
        rerank_fn = None
        if isinstance(rerank_params, dict) and rerank_params:

            def rerank_fn(query: str, texts: list[str]) -> list[tuple[int, float]]:
                cfg = RerankModelConfig(
                    **rerank_params, top_n=len(texts), score_threshold=RERANK_SCORE_FLOOR
                )
                res = tool.session.model.rerank.invoke(model_config=cfg, docs=texts, query=query)
                return [(d.index, d.score) for d in res.docs]

        with _client_factory(tool.runtime.credentials) as client:
            outcome = run_diversify(
                tool_parameters.get("retrieval_results"),
                tool_parameters.get("query") or "",
                embed_docs=embed(EmbeddingInputType.DOCUMENT),
                embed_query=embed(EmbeddingInputType.QUERY),
                client=client,
                rerank_fn=rerank_fn,
                top_n=_top_n(tool_parameters),
                method=method,
                k=k,
                lambda_=_lambda(tool_parameters.get("lambda")),
            )
    except (SidecarError, DedupInputError, EmbeddingError, BudgetExceeded):
        raise
    except Exception as e:  # noqa: BLE001 - sanitised on purpose so headers/keys cannot leak
        raise RuntimeError(f"emeans_diversify failed: {type(e).__name__}") from None

    yield tool.create_variable_message("result", outcome.result)
    yield tool.create_variable_message("report", outcome.report)
    yield tool.create_text_message(outcome.summary)


class EmeansDiversify(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        yield from run_tool(self, tool_parameters)
