# 五模型增量代码修改清单

本轮待检查未提交。以已发布prototype文档HEAD `391108a9c69e0f1c4a2a0e6298ed4c2e8b7d9131` 为差分基线。vLLM沿用 `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`，本轮新增修改0行；XGrammar和llguidance核心同样0行。

独立模块20个源码文件，新增826行、删除103行。下面是git文本差分行数，不是函数数或新增功能数量；新文件按全部行数计。

| 文件 | 新增 | 删除 | 目的 |
|---|---:|---:|---|
| [bpe.py](../../src/mixed_tokenizer/bpe.py) | 22 | 6 | 整段词表直查及结果token rank合并语义 |
| [build.py](../../src/mixed_tokenizer/build.py) | 10 | 1 | 按非默认BPE选项导出v2，默认v1保持兼容 |
| [frontend.py](../../src/mixed_tokenizer/frontend.py) | 76 | 13 | 复用实际原生输入与tokenized chat权限，保持片段边界 |
| [reference.py](../../src/mixed_tokenizer/reference.py) | 55 | 3 | 有效配置、identity后处理器及tiktoken来源导入 |
| [runtime.py](../../src/mixed_tokenizer/runtime.py) | 36 | 4 | 校验与执行绑定的BPE rank语义 |
| [scheme31_backend_artifacts.py](../../src/mixed_tokenizer/scheme31_backend_artifacts.py) | 22 | 0 | 原生Guidance可达性与auto候选声明 |
| [scheme31_backend_route.py](../../src/mixed_tokenizer/scheme31_backend_route.py) | 2 | 0 | 拒绝原生不可用后端路由 |
| [scheme31_backend_router.py](../../src/mixed_tokenizer/scheme31_backend_router.py) | 9 | 0 | 按实际算法加载可信原生tokenizer，保持单后端选择 |
| [scheme31_config.py](../../src/mixed_tokenizer/scheme31_config.py) | 13 | 0 | 独立EOS角色按原生规则派生有效停止集合 |
| [scheme31_detokenizer.py](../../src/mixed_tokenizer/scheme31_detokenizer.py) | 167 | 19 | 导出原生Slow小配置并统一文本配置解析；复用Fast或Slow状态机 |
| [scheme31_guidance_tokenization.py](../../src/mixed_tokenizer/scheme31_guidance_tokenization.py) | 101 | 19 | 原生大小写集合和Split behavior/invert等价导出 |
| [scheme31_native_session.py](../../src/mixed_tokenizer/scheme31_native_session.py) | 30 | 15 | 原生tiktoken语义绑定与实际算法分派 |
| [scheme31_prepare_startup.py](../../src/mixed_tokenizer/scheme31_prepare_startup.py) | 3 | 1 | 可信导出时传入绑定来源以决定输出模式 |
| [scheme31_registration.py](../../src/mixed_tokenizer/scheme31_registration.py) | 2 | 2 | debug参考侧保持原生EOS停止上下文 |
| [scheme31_requests.py](../../src/mixed_tokenizer/scheme31_requests.py) | 13 | 1 | 保留原生tokenized-chat分段权限 |
| [scheme31_rewriter.py](../../src/mixed_tokenizer/scheme31_rewriter.py) | 2 | 4 | 默认改写侧保持原生EOS停止上下文 |
| [scheme31_startup.py](../../src/mixed_tokenizer/scheme31_startup.py) | 17 | 2 | 校验auto原生不可用候选，不要求不存在的Guidance制品 |
| [scheme31_tiktoken_source.py](../../src/mixed_tokenizer/scheme31_tiktoken_source.py) | 237 | 0 | 可信绑定源码、依赖、rank和特殊权限；普通段转混淆字节 |
| [service_guard.py](../../src/mixed_tokenizer/service_guard.py) | 2 | 12 | 复用统一输出配置解析，保持HTTP stop绑定 |
| [vllm_tokenizer.py](../../src/mixed_tokenizer/vllm_tokenizer.py) | 7 | 1 | 继承布尔trust配置但仅加载本地绑定混淆JSON |

测试和脚本的逐文件行数及全部文件SHA256见 `results/five-models/static-changes.json`。新增矩阵、位图及Kimi auto验证脚本与设计/部署指南一起提供。运行制品、私有π、原词表、模型权重及缓存均不纳入提交。
