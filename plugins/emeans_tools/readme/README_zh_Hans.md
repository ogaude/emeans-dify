# e-means Tools

为 Dify 提供的五个工具，由您自己的 e-means 侧车服务和您已在使用的工作区模型支撑。任何数据都不会离开您的基础设施。

- **e-means 去重**（e-means Dedup）和 **e-means 去重（父子）**（e-means Dedup (parent-child)）：在知识流水线中删除重复的文本块。
- **e-means 聚类**（e-means Cluster）和 **e-means 聚类（父子）**（e-means Cluster (parent-child)）：按主题对文本块分组，重新排序或只保留代表文本块。
- **e-means 多样化**（e-means Diversify）：在 Chatflow 中保留覆盖不同主题的检索结果。

### 0.1.6 新变化

- manifest 中新增了支持联系邮箱。
- `dify_plugin` 的依赖写为 `>=0.11.1,<0.12`，`httpx` 写为 `>=0.28.1,<1`，以便 Marketplace 校验器读取版本范围。功能无变化。

### 0.1.5 新变化

- 每个工具以及凭据校验在结束时都会主动关闭与侧车服务的连接，而不再交给垃圾回收处理。
- e-means 多样化会检查侧车服务返回的索引（在范围内、无重复、每个索引对应一个分数），不符合时报错 "Sidecar error: /diversify returned an invalid selection"（侧车服务返回了无效的选择结果），而不是笼统的错误。
- manifest 中注明了源代码仓库，并附带简体中文 README（`readme/README_zh_Hans.md`）。

### 0.1.4 新变化

- 两个聚类工具新增可选参数 `unused_threshold`（簇复活阈值，取值 0 到小于 1，默认 0.1）。0 表示关闭 e-means 的簇复活。该值会发送给侧车服务，并在聚类报告中回显；需要侧车服务支持 `unused_threshold`。
- 聚类报告现在包含 `trained`（布尔值）。当 k 大于或等于不重复文本块的数量时，它为 false：侧车服务跳过 e-means，让每个文本块单独成簇（引擎 "none"），摘要随后以 "k >= distinct chunk count (N): one per cluster, no clustering" 结尾（父子工具中为 "parent"）。N 统计的是不重复的文本块：完全重复的文本块不会发送给侧车服务，并与其原始文本块共享同一个簇，因此即使 k 小于文本块总数也可能出现这种情况。旧版侧车服务不返回该字段，此时报告显示 true。对于 `full_doc` 输入，以及不重复的非空文本块少于两个时，它也为 false，因为此时不会向侧车服务发送任何内容。

### 0.1.3 新变化

- 当侧车服务把 `method: auto` 解析为 exact 时，去重报告现在包含 `auto_reason`（例如 `cpu_backend`），用于说明 `method` 为何与 `method_requested` 不同。这需要侧车服务发送该字段；旧版侧车服务不会返回它。

### 0.1.2 新变化

- 无空格文本块警告不再对中文或日文文本、长 URL、base64 字符串或十六进制哈希触发；现在只针对连在一起的 ASCII 单词。

### 0.1.1 新变化

- 当文本块不含空白字符，或许多不同文本具有完全相同的嵌入向量时，去重会发出警告（写入报告的 `warnings` 和摘要）；这是 Dify 通用分块器（General Chunker）删除空格的症状。

### 0.1.0 新变化

- 新工具：e-means 聚类、e-means 聚类（父子）和 e-means 多样化。
- 去重新增 `method` 参数（auto、exact、hybrid），并报告实际运行的方法。
- 插件请求工作区的重排序（rerank）权限，仅用于 e-means 多样化中可选的重排序步骤。

## 设置

1. 从源代码仓库的 `emeans-server/` 目录运行侧车服务（参见其 README）。如果与 Dify 在同一 Docker 主机上，请将其接入 Dify 的网络，使其可通过 `http://emeans-server:8000` 访问。将 `EMEANS_API_KEY` 设置为您自选的密钥。
2. 在 Dify 中打开“插件”，安装本插件，然后打开其凭据并设置：
   - **侧车服务地址**（Sidecar URL）：例如 `http://emeans-server:8000`
   - **API 密钥**（API key）：`EMEANS_API_KEY` 的值
3. 保存凭据时会调用侧车服务需要认证的 `/health` 端点。密钥错误或侧车服务不可达时会报错，且不会回显密钥。

## 凭据问题排查

保存凭据时会显示以下消息之一。开头几个词说明了错误类别。

| 消息开头 | 含义与解决方法 |
|---|---|
| `Invalid sidecar URL` | 使用 `http://` 或 `https://` 加主机名，且不要包含 `user:password@`、`?query` 或 `#fragment`。 |
| `DNS failure` | 插件守护进程（plugin daemon）无法解析该主机名。请使用侧车服务的 Docker 服务名（例如 `http://emeans-server:8000`），并将侧车服务接入 Dify 的 Docker 网络。 |
| `Connection failed` | 主机名可以解析，但没有响应：请检查侧车服务是否在运行、端口是否正确，以及是否在共享的 Docker 网络中。 |
| `API key rejected` | 密钥与侧车服务上的 `EMEANS_API_KEY` 不一致。 |
| `Proxy blocked` | Dify 的 SSRF 代理返回了 403。请在 `plugin_daemon` 上设置 `NO_PROXY=emeans-server`，或在 SSRF 代理中允许私有 IP。参见源代码仓库中 `emeans-server/README.md` 的代理说明。 |
| `Timeout` | 连接超时为 5 秒，响应超时为 60 秒。连接超时通常说明地址错误或有防火墙拦截；响应超时通常说明侧车服务负载过高。 |
| `Redirect refused` | 从不跟随重定向。请填写侧车服务的最终 URL。 |
| `Sidecar error` | 侧车服务（或该 URL 上的其他服务）返回了 HTTP 错误，或者该主机不是 e-means 侧车服务（`did not answer like an e-means sidecar`）。 |

侧车服务地址由工作区管理员设置，按设计可以指向私有地址。

## 使用

在知识流水线中的分块器之后添加两个工具之一，并选择您的嵌入模型。每个工具都返回与输入相同的结构，因此可以放在分块器和知识库（Knowledge Base）节点之间。

| 工具 | 输入（将分块器的 `result` 连接到这里） | 输出 `result` 类型 |
|---|---|---|
| **e-means 去重** | `chunks`：通用分块器输出（字符串列表） | General Structure |
| **e-means 去重（父子）** | `parent_child_chunks`：父子分块器（Parent-child Chunker）输出 | Parent-Child Structure |

Dify 的知识库节点只提供声明了这两种结构之一的变量，因此这里是两个工具而不是一个。

### 参数

| 参数 | 工具 | 默认值 | 含义 |
|---|---|---|---|
| 嵌入模型（Embedding model） | 两者 | 无 | 工作区的文本嵌入模型；文本块按文档（document）方式嵌入。 |
| 相似度阈值（Similarity threshold） | 两者 | 0.95 | 余弦相似度达到或超过该值时，文本块被视为重复。取决于嵌入模型。 |
| 最大文本块数（Maximum chunks） | 两者 | 2000（1 到 5000） | 文本块数超过该值的文档会在任何嵌入之前直接失败。 |
| 去重方法（Method） | 两者 | auto | `auto` 始终使用精确搜索，CPU 和 GPU 侧车服务都一样。选择 `hybrid` 可强制使用 e-means 分桶（blocking，按簇预分组）。`exact` 始终进行精确比较。`hybrid` 使用分桶，除非输入足够小、探测（probe）已覆盖所有簇（在侧车服务默认设置下约为 850 个不重复文本块或更少）；此时侧车服务改为运行 exact，报告中给出 `fallback_reason: probe_covers_all_clusters`。分桶只在大输入上才有收益，可能会保留一个 exact 本会删除的近似重复文本块（从而保留另一个代表文本块），但每个被删除的文本块都是某个保留文本块的已验证重复。 |
| 去重级别（Dedup level） | 父子 | parent | `parent` 删除重复的父块及其子块。`child` 跨所有父块比较子块，并删除没有剩余子块的父块。 |

### 行为

- 首先移除完全重复的文本块（忽略大小写、Unicode 形式和空白字符），无需嵌入。
- 空白或只含空白字符的文本块保持原样，不进行嵌入，也不计为重复。
- 保留的文本块内容原样返回。去重按文档进行（一次工具运行，一个文本块列表）；不会检测跨文档的重复。
- 错误会使运行失败（嵌入失败、侧车服务不可达、文档过大）；不会静默跳过任何内容。
- 很长的父块按嵌入模型实际看到的内容比较（例如使用 TEI 时为前 512 个 token）；对于长父块请使用子级。
- 使用 `full_doc` 父块模式时只有一个父块；请使用子级。
- 嵌入调用按大小分批，确保远低于插件守护进程的消息限制；预计耗时超过插件时间限制的文档会提前失败，并给出预估时间。

### 输出

`result`（去重后的结构）、`report` 和一行摘要，例如
`dropped 7 of 120 chunks at 0.95 (3 exact, 4 semantic); 2 blank chunks kept untouched; method exact`。

`report` 字段：`threshold`、`level`、`n_input`、`n_kept`、`n_dropped`、`n_exact`、`n_semantic`、`n_blank`、`method`（侧车服务实际使用的方法，无需调用侧车服务时为 `none`）、`method_requested`、`fallback_reason`（仅在侧车服务回退时出现）、`auto_reason`（仅在 `method` 为 `auto` 且侧车服务出于明确原因选择 exact 时出现；`cpu_backend` 表示侧车服务以 EMEANS_DEVICE=cpu 运行；`hybrid_not_faster` 表示侧车服务以 EMEANS_DEVICE=auto 运行（允许使用 GPU，无论是否存在 GPU），此时 auto 也是 exact，因为 hybrid 并不更快；如需强制 hybrid，请显式请求 `hybrid`）、`dropped`（每项包含：`index`、`kept_index`、`similarity`、`reason`（exact 或 semantic）、80 个字符的 `preview`，在子级时还有 `parent_index`）、`dropped_parents`（仅父子工具，原因为 `duplicate_parent` 或 `no_children_left`）以及 `truncated`。`dropped` 最多 200 项；`truncated` 统计被省略的项数，摘要中的计数始终完整。

### 数据质量警告

两个去重工具都会在 `report` 中添加 `warnings` 列表（没有需要警告的内容时不出现），并在摘要末尾追加 `; warning: ...`。警告仅供参考：它们不会改变哪些文本块被删除。

每条警告包含 `code`、`count`、`share`（0 到 1）和 `message`。当至少 3 个文本块受影响，且它们占相关文本块的至少 10% 或数量至少为 20 个时，会触发警告。

| 代码 | 统计内容 | 占比基数 |
|---|---|---|
| `spaceless_chunks` | 长度超过 100 个字符、不含空白字符、至少 95% 为 ASCII 字母且不含 `://` 的文本块（中日韩文本、URL、base64 和十六进制哈希不计入） | 非空文本块 |
| `identical_embeddings` | 不重复的文本（经过精确预处理之后）中，其嵌入向量与之前某个文本逐字节完全相同的文本 | 已嵌入的文本 |

可能原因：Dify 通用分块器（`langgenius/general_chunker`，0.0.16 中仍存在此问题）会把超过最大块长度的段落按空格重新切分，再用空分隔符把各部分拼接回去，从而产生没有空格的文本块。BERT 类分词器会把任何超过 100 个字符的单词变成未知 token，因此许多这样的文本块会得到相同的嵌入向量，去重随后会把它们当作重复删除。解决办法：让段落长度不超过最大块长度，或者选择合适的分隔符和最大长度，使重新切分不会发生。出现 `identical_embeddings` 警告而没有 `spaceless_chunks` 时，说明存在嵌入模型无法区分的其他输入。

嵌入模型必须适合知识库的语言。像 bge-small-en 这样的纯英文模型会把中文或日文文本压缩成几乎相同的向量，去重随后会把这些文本块当作重复删除。非英文知识库请使用多语言嵌入模型。

## 聚类

另外两个工具使用您的工作区嵌入模型和侧车服务，通过 e-means 聚类按主题对单个文档的文本块进行分组。与去重工具一样，它们位于分块器和知识库节点之间，并返回与输入相同的结构。

| 工具 | 输入 | 输出 `result` 类型 |
|---|---|---|
| **e-means 聚类** | `chunks`：通用分块器输出 | General Structure |
| **e-means 聚类（父子）** | `parent_child_chunks`：父子分块器输出 | Parent-Child Structure |

### 聚类参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| 嵌入模型（Embedding model） | 无 | 工作区的文本嵌入模型；文本块按文档（document）方式嵌入。 |
| 模式（Mode） | reorder | `reorder` 保留所有文本块，并按簇依次返回。`representatives` 只保留每个簇的代表文本块。 |
| 代表选择方式（Representative choice） | closest | `closest` 保留最接近簇中心的一个文本块；`top_r` 保留最接近的 `r` 个。仅在 representatives 模式下使用。 |
| 每簇代表数（r）（Representatives per cluster (r)） | 3（1 到 50） | 由 `top_r` 使用；小于 `r` 的簇保留全部成员。 |
| 目标簇大小（Target cluster size） | 10（2 到 500） | 每个簇的平均文本块数；簇数为不重复非空文本块数除以该值后向上取整（至少 1，至多为文本块数）。 |
| 簇数（k）（Number of clusters (k)） | 空 | 可选；固定簇数，并覆盖目标簇大小（两者中只有一个会发送给侧车服务）。 |
| 簇复活阈值（Cluster revival threshold） | 0.1（0 到 0.99） | e-means 的 `unused_threshold`：e-means 会复活最终几乎为空的簇；`0` 表示关闭复活。 |
| 最大文本块数（Maximum chunks） | 2000（1 到 5000） | 文本块数超过该值的文档会在任何嵌入之前直接失败。 |

### 聚类行为

- reorder：簇按在文档中首次出现的顺序编号，簇内的文本块保持原有顺序。representatives：保留下来的文本块保持文档顺序。
- 空白或只含空白字符的文本块不进行嵌入或聚类。它们的标签为 `-1`；reorder 把它们放在所有簇之后，representatives 始终保留它们。
- 完全重复的文本块（忽略大小写、Unicode 形式和空白字符）只嵌入一次，并共享同一个标签。
- 聚类按文档进行（一次工具运行，一个文本块列表）。标签是额外的输出，从不写入文本块内容或元数据。
- 父子工具在父级（基于 `parent_content`）聚类，移动或删除整个父子条目；子块不受影响。很长的父块按嵌入模型实际看到的内容比较。使用 `full_doc` 父块模式时只有一个父块，无需聚类。

### 聚类输出

`result`、`labels`（每个输出文本块的簇标签，与输出顺序对齐）、`cluster_sizes`（每个簇的输入文本块数）、`clusters` 和一行摘要，例如
`120 chunks -> 12 clusters (reorder)`。

`clusters` 字段：`mode`、`order`（`cluster` 或 `document`）、`k_requested`、`target_cluster_size`、`unused_threshold`、`trained`（没有运行 e-means 聚类时为 false：k >= 不重复文本块数、`full_doc`，或不重复文本块少于两个）、`k_used`（非空簇数）、`n_input`、`n_output`、`n_blank`、`clusters`（每项包含：`label`、`size`、`members`（原始索引，最多 50 个，并附 `members_truncated`）、`representative_index`、80 个字符的 `preview`，`top_r` 时还有 `representative_indices`）、`clusters_truncated`、`dropped`（representatives 模式；每项包含：`index`、`cluster`、`representative_index`、`preview`）以及 `truncated`。簇条目和 `dropped` 各自最多 200 项；扁平的 `labels` 和 `cluster_sizes` 输出始终完整。

### 界面中的凭据错误排查

保存凭据失败时，Dify 会显示包含 Python traceback 的完整错误。可读的那句话（例如 `API key rejected by the e-means sidecar (401)`）在该消息的最后一行。

## 多样化

**e-means 多样化**用于 Chatflow：知识检索（Knowledge Retrieval）-> e-means 多样化 -> LLM 上下文。它最多保留 `top_n` 个覆盖不同主题的结果，并以知识检索的结果格式返回（每个条目的所有键都会保留），按相关性从高到低排序。Dify 重排序位置上的重新排序不适用于此工具；它的输出顺序即为最终顺序。

| 参数 | 默认值 | 含义 |
|---|---|---|
| 检索结果（Retrieval results） | 无 | 知识检索的 `result` 输出。 |
| 查询（Query） | 无 | 用户查询，例如 `sys.query`。按查询（query）方式嵌入。 |
| 嵌入模型（Embedding model） | 无 | 工作区的文本嵌入模型。 |
| 重排序模型（可选）（Rerank model (optional)） | 无 | 工作区的重排序模型；设置后先进行重排序。 |
| 返回数量（Top N） | 5（0 到 100） | 要保留的结果数。0 表示返回全部，按相关性排序。 |
| 方法（Method） | cluster | `cluster` 保留每个 e-means 簇中最相关的结果；`mmr` 为贪心的最大边际相关性（MMR）。 |
| MMR lambda | 0.5 | 仅 MMR：基于归一化相关性，在相关性与冗余之间权衡。 |
| 聚类数（Clusters） | top N | cluster 方法使用的簇数。 |

分数规则：设置了重排序模型时，以其分数作为相关性。未设置时，如果每个文档都有检索分数，则使用传入的检索分数；否则对所有文档使用 cosine(query, document)（如果只有部分文档有分数，报告中会给出 `partial_scores: true`）。每个输出条目的 `metadata.score` 是实际使用的相关性；如果与之前的分数不同，之前的分数保留为 `metadata.original_score`；报告中的 `score_source` 为 `rerank`、`retrieval` 或 `cosine`。不同来源的分数从不混用。

空输入返回空列表，不进行任何嵌入或侧车服务调用。嵌入、重排序和侧车服务的错误会使节点失败；如需回退方案，请使用 Dify 的节点级错误处理。没有 `content` 或 `summary` 文本的条目会被跳过，并在报告中列出。每次运行最多处理 2000 个检索结果。

## 所需凭据

一个可访问的 e-means 侧车服务地址及其 API 密钥。插件需要调用您工作区中文本嵌入模型的权限，以及用于多样化可选重排序步骤的重排序模型权限。

## 连接要求

- Dify 1.9.0 或更高版本。
- 侧车服务必须能被插件守护进程访问（同一 Docker 网络，或守护进程可以解析的 URL）。如果启用了 Dify 的 SSRF 代理，请在 `plugin_daemon` 的 `NO_PROXY` 中加入侧车服务主机。
- 侧车服务地址使用 `http://` 或 `https://`；从不跟随重定向。

## 隐私

本插件不收集任何数据。文本块内容只发送到您在自己的 Dify 工作区中选择的嵌入模型；您运行的侧车服务只接收 float32 向量（多样化还会接收相关性分数）。不会向插件作者发送任何内容。参见 `PRIVACY.md`。

## 源代码

https://github.com/ogaude/emeans-dify

e-means (c) Meta, MIT.
