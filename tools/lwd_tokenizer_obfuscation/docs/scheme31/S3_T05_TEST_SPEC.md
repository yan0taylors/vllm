# 方案3.1 T05一致性测试增补规格

本规格针对T05新增适配。原32类160场景及其产物、运行时证据边界继续保留；本轮不能用“有约束请求成功返回”替代完整Token ID、输出还原、停止原因和位图比较。各项实际完成状态、数据量和证据SHA见`T05_RESULTS.json`。

## 验收对象与比较层次

1. 原始A和混淆B：同原生语义入口、编译选项及对应TokenizerInfo；新增工具约束仍必须获得实际编译产物对应证据。DIFF或UNKNOWN不发布准入记录。
2. 原生Manager和Matcher：对相同候选ID、已提交ID和reasoning控制区间比较位图、接受结果及回滚后的状态。局部合成词表测试不冒充全Qwen或模型执行。
3. 原生输出链路：同Token ID及同原生结束事件，比较每次可见文本、输出ID、stop_reason、finish_reason和多ID批次裁剪。输出完整性另列；合法但未完成的长度/stop前缀不执行json.loads。
4. HTTP与模型执行：原生和混淆服务使用同一模型、prompt ID、采样参数和明确parser配置；记录实际草稿数和接受数，均大于0才能称已走模型执行的投机路径。ngram不等同MTP。

## 必测矩阵

| 范围 | 正常场景 | 失败或边界场景 | 对比判据 |
|---|---|---|---|
| 132子群与部署 | 固定尖括号且符合134策略，新profile | 旧制品禁止原地改表；profile/TI/config不同 | 合法组闭合、同ID分词、元数据绑定 |
| thinking | reasoner已配且enable_in_reasoning为false或true | 无reasoner；显式think结束与隐式tool开始；跨请求状态 | thinking和正文的mask区间、控制ID是否进入grammar |
| tools | none、required、指定函数、auto；parameter/function/auto strict | auto未strict没有约束；parallel false；schema优先级 | 原生最终约束、A/B产物、恢复后tool_calls |
| 特殊标记 | 33个added token、正文内完整控制拼写 | `\|im_start\|`不等于`<\|im_start\|>`；skip与EOS角色不同 | prompt ID完全相同；无额外控制ID豁免 |
| max_tokens | 50与多ID批次跨越50 | 末尾半个中文；EOS/stop与长度条件相邻；min_tokens | 原生保留ID数量、原生结束优先级、可见文本 |
| 文本stop | ASCII、中文、emoji、替换字符、多token、单token内部 | 重叠、同位置列表顺序、include、min_tokens、空字符串 | 每帧字符缓冲、最早匹配、完成stop的ID仍保留 |
| 原生Unicode输出 | 有效及无效UTF-8、prompt prime、added相邻 | 真实ID1624空格加半字符；最终未完成字节 | 原生DecodeStream每帧恢复相同，不新增flush替换字符 |
| 投机 | 多候选位图、接受、拒绝、回滚、实际模型ngram | EOS/数字stop/max截断候选尾部；重复回滚 | 只推进真实提交ID；拒绝草稿不污染状态 |
| 配置与准入 | 默认关闭、显式配置、immutable缓存 | 错profile/artifact/commitment、错误3字节像、未知开关值、原文stop、padding ID | 安全拒绝且错误不回显用户文本 |

## 文本stop专项证明与回归

穷举替换字符三个像的448种允许组合，确认σ与σ逆均为256字节双射，且σπ固定EF BF BD、不跨UTF-8/CJK组。使用全Qwen词表验证原生DecodeStream与输出专用视图的逐帧等价，包含可映射到替换字符的原字符和原始替换字符，避免只测试普通中文。

真实ID1624为字节20 c3。首步原生没有可见文本，stop为空格时不能立即停止；后续ID补齐字符才按原生时机停止。单个hello token内stop为ll时输出he，同时保留该ID。50个输出ID最后仅为中文首字节时，原生最终可见文本不补替换字符。分块大小1、3及整批需分别执行，流式累计和非流式输出必须一致。

Guard专项验证TEXT_CONFIG启动绑定registry，不存在或错误绑定时拒绝文本stop；合法profile下只接受π-PUA列表。stop_sequences仅在可信入口归一化；冲突别名、空字符串及非Unicode标量拒绝。不同请求独立DecodeStream，同一不可变输出视图可以复用。

## 测试证据的限制

本地预置ID、固定logits、合成词表与真实HTTP分别列示，不能合并称实际MTP模型验证。目标Qwen27B、910B3、真实MTP网络、长时间异步并发、多模态和跨模型parser均需独立实机证据。已检查前缀相同不意味着任意前缀已获完整证明，入口A/B通过也不独立验证C的全部缓存历史。

长度或文本stop结束时，正文可能只是schema允许的前缀。此时验收原生和混淆输出的ID、文本、原因与前缀合法性相同，不把“未完成JSON”自动判为一致性错误，也不把这样的请求记作完整JSON生成功能通过。
