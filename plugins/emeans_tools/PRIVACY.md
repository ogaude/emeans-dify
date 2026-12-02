# Privacy

The e-means Tools plugin collects no data.

- Chunk text (and, for e-means Diversify, the query) is sent only to the embedding model you
  select in your own Dify workspace, and to the optional workspace rerank model of e-means
  Diversify. Those calls happen inside Dify and follow that model provider's own privacy terms.
- Only float32 vectors (and, for e-means Diversify, relevance scores and the request
  parameters), never chunk text, are sent to the sidecar URL you configure in the plugin
  credentials. You run that sidecar yourself.
- Nothing is sent to the plugin author or to any third party. The plugin has no telemetry,
  analytics or remote logging.
- The sidecar API key is stored by Dify as an encrypted credential and is only used as the
  bearer token for requests to your sidecar.
- The plugin author receives nothing: no request, text or key ever reaches the author.
