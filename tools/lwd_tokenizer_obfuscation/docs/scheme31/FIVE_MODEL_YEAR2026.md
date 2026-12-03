# 2026 年五系列 tokenizer 家族与工作量边界

核查日期 2026-11-20。这里估计复用范围，不把未跑的型号标为已验收，也不把同品牌 API 别名当成公开 tokenizer。固定 revision、完整文件摘要与算子紧凑快照见 `family-survey/*/PROFILE.json`；强制五模型的最终实测另外保存。

## 目录与取样范围

五个官方 HF 目录分别有 Qwen 469、deepseek-ai 106、zai-org 154、moonshotai 20、MiniMaxAI 24 个公开条目，所取 API 响应无下一页；原始目录在 `catalogs/`。目录包括旧模型、精度副本、专项模型，不能把目录总数当 2026 新模型数。以今年创建的主要对话/代码/Agent 家族为候选，结合官方发布时间选择代表；HF `createdAt` 不充当发布时间。

Qwen 参考[官方 Qwen3.8 仓库 News](https://github.com/QwenLM/Qwen3.8)：Qwen3.5 系列 2—3 月、Qwen3.6 系列 4 月、Qwen3.8 8 月。DeepSeek 参考[官方变更日志](https://api-docs.deepseek.com/updates/)：V4 4 月 24 日，Flash-0731 7 月 31 日、Pro-0813 8 月 13 日、Vision-Exp 8 月 21 日、V4.1-Flash 9 月 10 日、1017 更新 10 月 17 日。API 别名重定向并不改变本次固定模型仓库的身份。

已有三系列 15 个代表中，14 个取得完整解析/摘要，GLM-5.1 只取得可解析的配置前缀。新增 Qwen 10 个、DeepSeek 9 个代表中，15 个取得完整解析/摘要，4 个 Qwen 完整下载因网络 SSL 错误未完成。两组共 34 个代表、29 个完整静态快照、1 个前缀快照、4 个尚未核实；不是全年所有仓库的穷尽验证。统计索引是 `year2026_family_profiles_partial.json` 与 `year2026_qwen_deepseek_profiles.json`。

## 已核实、同构待验与未知

| 系列/代表 | 已核实的静态事实 | 工程归类及剩余验证 |
|---|---|---|
| Qwen3.5-9B、Qwen3.6-35B-A3B、Qwen-AgentWorld-35B-A3B | 完整 tokenizer.json SHA 均 `5f9e4d4901a9…`；248044 基础词项、26 added；NFC + 带 scoped-i 的 Isolated Split + ByteLevel，普通 BPE | 同一文本 tokenizer 文件可复用算子实现；加载后配置、模板、控制 ID 与具体服务组合仍需绑定/回归；不宣称其前向已验收 |
| Qwen3.8-27B | SHA `0997f410c57a…`；248044 基础词项、33 added；NFC + 相同形态 Split/ByteLevel；词表宽度 248320 | 属于本轮强制实测模型；与前一组 added/config 不同，不能直接共用不同身份的制品 |
| Qwen3-Coder-Next、WebWorld-8B | SHA 分别 `19564a48c4f7…`、`aeb13307a71a…`；151643 基础词项、26 added；NFC + Split/ByteLevel；regex 的字母段不含新版 `M` 类 | 已有通用谓词/大小写转译算子能表达，属于同构待验；不同文件、词表及模型宽度须各自产制品，不从算子可表达直接推整体一致 |
| Qwen3.5-27B、Qwen3.6-27B、Qwen3.8-2.4T-A95B、Qwen3.8-Flash-Next | 官方仓库/固定 revision 已核实；完整 tokenizer 响应未成功取得 | 未给全文件一致性结论，不使用邻近型号文件替代。后续先补源文件/原生加载检查，再判断是否仅需重制与回归 |
| DeepSeek-V4-Flash、V4-Pro、Flash-0731、Pro-0813、V4-Flash-DSpark、V4-Pro-DSpark | 完整 tokenizer.json SHA 均 `8f9f37ca37fd…`；128000 基础词项、1283 added；identity Sequence normalizer + 3 个 Isolated Split + ByteLevel | 文本 tokenizer 静态同一；Flash 是本轮强制实测，其他版本的原生 renderer、控制配置、架构和投机逻辑并未由这一文件相同而验收 |
| DeepSeek-V4-Flash-Vision-Exp、V4.1-Flash、V4.1-Flash-1017 | 完整 tokenizer.json SHA 均 `c90dfa01249d…`；同样 128000/1283 与同形态三段 Split | 算子同构待验，但与 V4 文本组文件摘要不同，不能声称全部词项/ID一致；视觉 processor、模板、模型原生 loader/后端可达性单列，不因字节分词同构而自动放行 |
| GLM4.7-Flash、5、5.1、5.2、5.3、5.3-Flash | 完整已取得的 5 份 SHA 相同 `19e773648c…`，ignore_merges=true；5.1 仅前缀同构 | 当前新增普通 BPE 整段直查/Guidance scoped-i 路径对应这一算子族；仅 GLM5.3 属强制实测；模板差异须回归 |
| Kimi K2.5、K2.6、K2.7-Code、K3、K3.1-Pro | rank 文件 SHA 均 `b6c497a746…`；pat_str相同，Python wrappers 和 Jinja/XTML renderer 不同 | K3 原生 XGrammar 可达且参加实测，Guidance 原生不支持；其他型号即使 rank 一样，也须按其原生 loader、allow_special 分段权限和编码入口回归 |
| MiniMax M2.5、M2.7、M3、M3.1-Flash | M2 两者同 SHA `7576221265…`；M3 两者同 SHA `bb1f1626cf…`；NFC + Removed/invert=true Split + BPE | 共同算子实现可复用，added/模板及实际 HF identity postprocessor 需分别绑定；仅 M3 属强制实测 |

Qwen 的 ASR/TTS/ForcedAligner、Embedding/Reranker、Image、Drive、SAE，DeepSeek 的 OCR、独立 drafter/eagle/dflash/dspark 组件，以及前三系列专项图像/语音模型，不属于以上文本/Agent tokenizer 代表覆盖。不能把本轮全词表小模型验证解释为这些专项输入输出处理链、MTP、多模态推理或原权重已验证。API-only 或无公开对应 tokenizer 的档位仍属未知，不能按营销型号估算为零新增工作。

## 工作量估计的正确使用

对已经静态核实为同一文件或同一算子组合的版本，新增工作主要是固定来源/配置绑定、生成制品、原生装配和输入/输出/位图回归，而非逐型号复制算法。新增或变化的算法、processor、渲染/allow_special 权限、tokenizer 类导致的 backend 原生不可达，必须单列。只有算子实现完成、实际原生装配成功、完整词表样本回归均有证据，才能从“同构待验”升级为“已验证范围内支持”；这里不填缺乏依据的人日或全年覆盖率。
