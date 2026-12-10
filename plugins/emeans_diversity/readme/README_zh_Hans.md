# e-means 多样性重排

这是一个 Dify 重排模型，让检索结果覆盖不同的子主题，而不是反复出现同一个子主题。它通过您自己的嵌入服务对查询和检索到的文本块进行嵌入，按余弦相似度打分，再请求您自己的 e-means 侧车服务选出一个多样化的子集。所有数据都不会离开您的基础设施。e-means 是 Meta 提出的球面聚类方法。

### 0.1.2 版本更新

- manifest 中新增了支持联系邮箱。
- `dify_plugin` 的依赖写为 `>=0.11.1,<0.12`，`httpx` 写为 `>=0.28.1,<1`，以便 Marketplace 校验器读取版本范围。功能无变化。

### 0.1.1 版本更新

- README 和 PRIVACY.md 现已说明：可选的上游重排服务同样会收到查询和文本块内容，其 API 密钥的存储方式与另外两个密钥相同。
- manifest 中写明了源代码仓库，并附带简体中文 README（`readme/README_zh_Hans.md`）。

## 配置

1. 在源代码仓库的 `emeans-server/` 目录中运行侧车服务，并将其接入 Dify 的 Docker 网络，例如 `http://emeans-server:8000`。设置 `EMEANS_API_KEY`。
2. 运行一个插件守护进程（plugin daemon）可访问的嵌入服务：OpenAI 兼容服务器或 Text Embeddings Inference（TEI）。
3. 从 [Dify 插件市场页面](https://marketplace.dify.ai/plugin/ogaude/emeans_diversity?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_marketplace) 安装 **e-means 多样性重排**（e-means Diversity Rerank）。
4. 在 Dify 中打开 设置 > 模型供应商 > **e-means 多样性重排**（e-means Diversity Rerank），添加一个模型并填写以下字段（这些设置的位置可参见 Dify 的[模型供应商指南](https://docs.dify.ai/en/cloud/use-dify/workspace/model-providers?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_dify)）：
   - **侧车服务地址**（Sidecar URL）和 **侧车 API 密钥**（Sidecar API key，即 `EMEANS_API_KEY` 的值）。
   - **嵌入协议**（Embedding protocol）：OpenAI 兼容（基础地址需包含 `/v1`；插件会追加 `/embeddings`，且必须填写嵌入模型名称）或 TEI（服务器根地址；插件会追加 `/embed`）。
   - 可选：嵌入服务 API 密钥、查询前缀和文档前缀（例如 e5 模型使用 `query: ` 和 `passage: `；前缀只影响被嵌入的内容，不会改变返回的文本）、多样性方法（聚类或 MMR）、lambda、聚类数量、补位策略、超时、最大候选数。
5. 保存模型时会检查侧车服务的 `/health` 并嵌入一条测试文本。错误信息会指明失败的步骤（`configuration:`、`sidecar:`、`embedding endpoint:`，或在配置了上游重排模型时为 `upstream rerank endpoint:`），且绝不会回显任何密钥。

## 所需凭据

- **侧车服务地址** 和 **侧车 API 密钥**：您的 e-means 侧车服务及 `EMEANS_API_KEY` 的值。
- **嵌入服务**：OpenAI 兼容或 TEI 服务器地址；如需密钥，还需提供 API 密钥。
- 可选：上游重排服务及其密钥。

## 连接要求

- Dify 1.9.0 或更高版本。
- 侧车服务、嵌入服务以及可选的上游重排服务都必须能被插件守护进程访问。如果启用了 Dify 的 SSRF 代理，请将这些主机添加到 `plugin_daemon` 的 `NO_PROXY` 中（参见“故障排查”）。

## 何时进行多样化

只有当 Dify 请求的结果数少于它传入的候选数时，模型才会返回一个子集。

- 在使用混合检索加重排模型，以及对两个或更多知识库进行知识检索时，请以小于候选数的 `top_n` 调用模型。侧车服务会选出多样化的子集。
- 仅语义检索和单知识库检索不会以更小的 `top_n` 调用重排步骤；当 `top_n` 为空、为 0 或不小于候选数时，模型只按相关性对文本块排序，不会调用侧车服务。

## 串联上游重排模型

您可以保留原有的交叉编码器（cross-encoder），并在其之上增加多样性。将 **上游重排模型（可选）**（Upstream reranker）设置为以下之一：

- **Cohere/Jina 风格**：地址为包含 API 版本的基础地址，例如 `https://api.jina.ai/v1`；插件会追加 `/rerank` 并发送 `model`、`query`、`documents`。必须填写上游模型名称；API 密钥可选。
- **TEI**：地址为服务器根地址，例如 `http://tei-rerank:80`；插件会追加 `/rerank`。

上游重排模型会对请求中的所有文本块打分。其分数既用作多样化时的相关性，也是 Dify 收到的分数，因此插件会原样返回上游分数。如果上游调用失败或未对每个文本块打分，插件会记录一条警告，并在该次请求中改用余弦相关性继续处理。保存模型时会向上游发送一次小规模的测试重排请求。

## 分数

分数是查询与每个文本块之间的原始余弦相似度；串联了上游重排模型时，则为上游重排分数。分数从不重新缩放，因此为其他模型调好的分数阈值需要重新调整。Dify 只保留分数不低于分数阈值（默认 0.0）的结果，然后按分数重新排序并截断到 `top_n`。在多样化之前，插件会自行丢弃低于阈值的候选，使 `top_n` 个名额都分配给 Dify 会保留的文本块。

## 出错时的行为

检索绝不会因为本插件而失败。如果嵌入服务、侧车服务或整体时间预算出现失败：

- 如果已配置上游重排模型且其已返回结果，插件会按上游顺序和上游分数返回，并截断到 `top_n`。
- 否则按输入顺序返回文本块，并使用占位分数 1.0、0.9999、0.9998……，截断到 `top_n`。这些数值只表示顺序，不代表相关性。高于约 0.99 的分数阈值会丢弃这些回退结果。

每次回退都会写入一条 WARNING 日志，指明失败的步骤和错误类别。

## 限制

- **超时**（Timeout）作用于每次 HTTP 调用（1 到 60 秒，默认 10）。整体预算为 min(6 x timeout, 90 s)，覆盖一次请求中的所有调用；预算用完后，后续调用会被跳过并返回上述回退结果。该预算是近似值，并非严格的挂钟时间上限：每次调用的超时会被限制在剩余时间之内，但它们限制的是每次连接和每次套接字读取，而非整个调用，且 DNS 查询不受限制。在预算即将用完时开始的调用可能会超出预算几秒（如果服务器发送回复非常慢，则可能更多）。
- **最大候选数**（Max candidates，1 到 1000，默认 100）：只有前 N 个文本块（串联上游时按上游顺序）会被嵌入和多样化；之后的文本块不会被返回。
- 空白文本块从不被嵌入，也从不被选为多样化结果；当返回全部结果时，它们以 0.0 分排在已打分的文本块之后。
- 嵌入请求以每批 32 条的方式发送。

## 日志

插件写入 stderr，由插件守护进程记录：

```bash
docker logs <plugin_daemon container> 2>&1 | grep "plugin stderr"
```

查找以 `INFO emeans_diversity:` 开头的行（每次调用一条摘要，包含文本块数量、`top_n`、候选数、模式和相关性来源，以及被丢弃的 `(index, score)` 对）和以 `WARNING emeans_diversity:` 开头的行（回退和上游失败）。日志只包含索引、分数、计数和错误类名，绝不包含文本块内容、查询或密钥。

## 故障排查

- 如果为插件守护进程配置了 Dify 的 SSRF 代理，访问私有主机的请求会返回 403。请将侧车服务、嵌入服务和上游服务的主机添加到 `plugin_daemon` 服务的 `NO_PROXY` 中。
- `sidecar: API key rejected`（侧车服务拒绝了 API 密钥）：请使用侧车服务完全一致的 `EMEANS_API_KEY`。
- `embedding endpoint: HTTP 404`（嵌入服务返回 404）：检查协议，以及地址是需要包含 `/v1`（OpenAI）还是必须为服务器根地址（TEI）。
- `upstream rerank endpoint: ...`（上游重排服务出错）：检查上游的协议、地址约定和密钥。
- 结果看起来与输入顺序相同且分数为 1.0、0.9999……：说明发生了回退；请查看 WARNING 日志行。

## 隐私

查询和文本块内容只会发送到您配置的嵌入服务，以及您配置的可选上游重排服务。侧车服务只接收 float32 向量和分数。不会向插件作者或任何第三方发送数据。参见 `PRIVACY.md`。

## 源代码与署名

源代码：https://github.com/ogaude/emeans-dify。e-means (c) Meta, MIT。
