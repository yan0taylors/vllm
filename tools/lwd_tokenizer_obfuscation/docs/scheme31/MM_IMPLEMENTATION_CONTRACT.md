# 多模态增量实现合同与验证规格

本增量增加“可信原生processor已处理输入”入口。原有文本envelope及混淆BPE入口保持独立；多模态入口明确接收原生processor最终Token ID，不声称云侧再次完成普通文本BPE。可信侧持有原始模板、tokenizer与媒体processor；云侧接收绑定制品身份的ID、张量及位置元数据，不接收原始prompt字段。

## 接口与边界

1. `ProcessedInputBinding`绑定profile、混淆tokenizer摘要、模型配置摘要、processor摘要及资源上限。每次导入都验证，不由请求自行指定预期身份。
2. `ProcessedInputCodec`采用固定版本vLLM Msgpack多buffer张量格式；仅允许已知tensor/field类型，无pickle、动态导入或任意字段工厂。保存并验证dtype、shape、布局、占位范围、模态项目数量与缓存hash。首次版本拒绝依赖另一个实例缓存的空MM项目。
3. 支持原生`token`、`multimodal`、`enc_dec`结构；后者保留独立encoder/decoder部分，不将结构字段`encoder_prompt`误当允许上传的原文。每个单体输入内的`prompt`/`encoder_prompt`字符串均被可信导出器删除、导入器拒绝。`embeds`主prompt入口暂独立于此合同；原生MM字段内预计算embedding仍可传输。
4. 原生`InputProcessor.process_inputs`已经接受带`type`的`EngineInput`，因此适配器直接调用`LLMEngine.add_request`或`AsyncLLM.generate`，不再运行媒体processor、二次扩展占位符。
5. 云侧启动仍需要MM预算及内存profiling。原生registry统一工厂选择处增加可选tokenizer hook；独立模块加载可信原生processor导出的预算与dummy产物，保留原生预算、encoder profiling和encoder执行。v2 manifest 使用原生 `get_mm_max_toks_per_item` 的结果，不能用单项 dummy 的 placeholder 数量代替模型解析上限；同时导出单项和组合 warmup 的实际原生 dummy，绑定完整 MM 配置摘要。未配置hook的原生服务流程不变。
6. 媒体模态名称由原生processor能力确定，不由传输层硬编码图像/视频/音频白名单。传输通用不等于每个模型均支持所有模态。模型worker若自行编码时间戳/控制文本，需要另行ID控制适配，不能绕过校验后声称通用支持。

## 一致性条件

若导入前后所有最终ID、MM tensor元素及dtype、字段批处理策略、placeholder offset/length/is_embed、项目顺序、cache身份以及模型权重/配置均相同，则原生encoder和输入embedding合并收到相同实参。相同运行条件下，后续decoder logits及原有约束采样路径不因该传输而改变。此条件论证不把有限实测或当前产物比较证据升级为任意前缀完整证明。

## 必须验证

- 原生MM tensor、flat/shared/batched字段、布尔is_embed、多个项目和encoder-decoder结构往返保持不变。
- 身份错误、原文字段、越界ID、重叠/越界placeholder、数量不一致、无效tensor维度/dtype、损坏buffer、pickle扩展、未知field工厂、缺失缓存项目均拒绝。
- 原生processor导出的dummy与在线实际产物分别验证；禁止把手写tensor叫作原生媒体处理通过。
- 使用同一份独立随机小模型权重，验证原生CPU视觉encoder、tensor传输及实际vLLM输入/采样。预计算embeds路径须单独标记为encoder旁路。
- 图像优先；视频需保留时间戳及原生位置计算。未实际运行音频模型时仅报告传输结构覆盖，不能声称真实音频推理通过。
- 所有结果记录两个仓库源码摘要、模型/processor制品摘要、实际进入的encoder/模型路径；本轮不commit、不push。

## 已完成验证与明确限制

2026-11-18 最终本地证据为 `report/work/scheme31_mm_20261118/reasoning_run_v2/results.json`。独立随机 Qwen3.5 小模型在 CPU 原生/混淆两侧运行 image、video、image_embeds、video_embeds、原生 chat image_url 五个用例；最终 prompt ID、输出 ID、结束原因及实际视觉 encoder 输出摘要均相等。两个 embeds 用例要求 encoder 调用为零，明确属于预计算特征输入。原生 qwen3 与 scheme31_native 均实际进入 EngineCore；本轮只覆盖 prompt 已闭合 thinking，不据此宣称生成过程中跨 thinking 标签通过。13 项 codec/manifest 回归通过。

视频 pruning=0.5 在原生参考侧遇到 Qwen3.5 的 embedding 宽度37到hidden32合并错误，尚未进入混淆侧对照；该项整链验证未通过，未通过修改模型代码绕过。有限协议查询表可重放已导出的 timestamp 查询，但不等同 pruning 整链通过。

当前输入传输仅覆盖 dense CPU 数值 tensor、列举的 dtype、rank≤8、完整 MM 项目，以及无重叠的 placeholder。原生主 `prompt_embeds`、额外 EngineInput 字段和依赖另一个实例缓存的缺失 tensor 不在此入口范围；存在共享/重叠 placeholder 的多模态模型需继续适配。音频和 encoder-decoder 目前只覆盖传输结构，未运行相应真实模型 encoder。27B 目标模型、910B、MTP与多模态组合均待实机验证。媒体 tensor 本身仍供原生 encoder 计算，本增量不声称保护媒体语义。
