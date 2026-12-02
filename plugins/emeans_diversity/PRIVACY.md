# Privacy

The e-means Diversity Rerank plugin collects no data.

- The query and chunk text are sent only to the embedding endpoint you configure in the model
  credentials (an OpenAI-compatible or TEI server), and to the optional upstream rerank
  endpoint if you configure one. Those calls follow that service's own privacy terms.
- Only float32 vectors and relevance scores, never query or chunk text, are sent to the
  e-means sidecar URL you configure. You run that sidecar yourself.
- Nothing is sent to the plugin author or to any third party. The plugin has no telemetry,
  analytics or remote logging.
- The sidecar, embedding and optional upstream rerank API keys are stored by Dify as encrypted credentials and are only
  used as bearer tokens for requests to the hosts you configured.
- The plugin author receives nothing: no request, text or key ever reaches the author.
