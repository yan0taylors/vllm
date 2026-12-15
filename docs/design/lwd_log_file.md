# LWD 文件日志

本文说明 `vllm/lwd_log_file.py`：它怎样为每个 engine core 进程和 worker 进程写一份日志文件，怎样按大小轮转、压缩旧文件、删除最老的，以及失败时进程为什么还能继续跑。

## 一、要解决的问题

LWD 的日志现在全部输出到 stdout。控制台日志有两个问题：

1. 进程停住不动之后，容器里只剩已经写到 stdout 的那部分。出问题前最近的一段常常没有写出去。
2. 日志没有人保存，事后只能翻终端的历史，更早的记录看不到。

文件日志做三件事：每个进程写自己的文件；文件有总量上限，超了删最老的；每次写之前刷新，进程失去响应时最多丢最后一秒。

本次只做机制，不决定哪些业务日志要记。参数全部在模块常量里，接 `lwd_config` 留到机制验证之后。

## 二、做法总览

```mermaid
flowchart LR
    A["业务代码<br/>lwd_file_logger.info(...)"] --> B["vllm.lwd.file 的 Logger<br/>级别 = 两个 handler 中较低的一个"]
    B --> C["控制台 handler<br/>固定 INFO 起"]
    B --> D["文件 handler<br/>级别 LWD_FILE_LOGGER_LEVEL，默认 INFO"]
    E["业务代码<br/>lwd_logger.info/warning(...)"] --> F["vllm.lwd 的 Logger"]
    F --> G["控制台 handler<br/>级别 VLLM_LWD_LOG_LEVEL"]
    F --> H["文件 handler<br/>级别 LWD_FILE_LEVEL，默认 WARNING"]
    I["vllm 的 Logger<br/>只接 WARNING 以上"] --> J["文件 handler<br/>级别 VLLM_FILE_LEVEL，默认 WARNING"]
    D --> K["有界队列<br/>8192 条，满了丢弃并计数"]
    H --> K
    J --> K
    K --> L["写线程<br/>按大小判断轮转、空闲 1 秒刷新"]
    L --> M["当前文件<br/>engine_core/lwd-edge-i0-host-1234.log"]
    L -->|轮转| N["压缩线程"]
    N --> O["engine_core/lwd-edge-i0-host-1234.0007.log.gz"]
    N --> P["超过 max_files 时删除序号最小的"]
```

业务线程只做三件事：判断级别、把记录格式化成一行文本、把这一行放进队列。写文件、判断轮转、压缩、删除都在后台线程里做，业务线程不接触磁盘。

记录格式化在业务线程里完成，队列里只放字符串，不放业务对象的引用。这样写线程忙的时候，业务线程不会因为持有记录而多占内存。

## 三、文件与进程

### 目录

根目录是常量 `LOG_DIR`，默认 `/tmp/lwd_logs`。下面最先按启动时间分目录，一次服务拉起一个；每个启动目录里面按进程类型分（`engine_core`、`worker`，和 `vllm/tracing` 里的 `process_kind` 一致）；worker 再按 rank 分一层：

```
/tmp/lwd_logs/
├── 20261215T144932/                 ← 这一次启动
│   ├── engine_core/
│   └── worker/
│       ├── rank0/
│       └── rank{T-1}/
└── 20261215T120015/                 ← 上一次启动，保留着
    ├── engine_core/
    └── worker/
        ├── rank0/
        └── rank{T-1}/
```

启动目录的名字是启动时刻，格式 `%Y%m%dT%H%M%S`，按名字排序就是按时间排序。

这个名字由前端进程生成一次（`init_lwd_run_stamp()`），写进环境变量 `LWD_LOG_RUN_STAMP`；engine core 和各个 worker 都是前端拉起后代的子进程，从环境变量里读到同一个值，所以一次服务拉起的全部进程都落在同一个目录。生成点在 `CoreEngineProcManager` 构造时，早于它 `spawn` engine core。没有经过前端的情况（Ray actor、直接调 `run_engine_core`）读不到这个变量，回退成各进程自己的启动时刻，可能重新出现多个目录。

进程启动时只建自己需要的那几层目录（`mkdir -p`）。建不出来就打一条控制台警告，关掉文件日志，进程照常启动。

engine core 不传 rank，目录是 `<启动时间>/engine_core/`；worker 必须传 rank，目录是 `<启动时间>/worker/rank{N}/`。`configure_lwd_log_file` 收到不带 rank 的 worker 会直接报错。rank 是 vLLM 给 worker 的编号（executor 里 `rank` 参数，按 TP、PP、PCP 的顺序编号）；LWD 里 PP 和 PCP 固定为 1，所以 rank 就是 TP 序号，`rank3` 就是 TP3。

### 文件名

`lwd-{role}-i{instance_id}-{hostname}-{pid}.log`

- `role` 取 `edge` 或 `cloud`，`instance_id` 取 `lwd_config.instance_id`。
- `hostname` 和 `pid` 区分同一台机器上的多个进程，以及多台机器共用同一个目录的情况。
- 子目录已经分了进程类型和 rank，文件名里仍保留 role 和实例号：同一个目录里可能同时有边端和云端的进程（同机混部），也可能有多个实例。rank 只放在目录名里，文件名不再重复。

一个进程一个文件。两个进程写同一个文件会让行交错，轮转也会互相干扰，所以文件名里带 pid。

### fork

fork 出来的子进程继承了父进程打开的文件和线程对象。handler 记住打开文件时的 pid，`write_line` 发现 pid 变了，就关掉继承来的文件，丢弃继承来的队列，按新 pid 重新建文件、队列和线程。父进程队列里剩下的记录不给子进程重复写。

### 重启与旧日志

每次启动用一个新的顶层目录（启动时间），所以同一个 docker 里停掉再启动：

- 新进程写进新目录，不会往上一轮的文件里追加，序号从 `0001` 开始，`max_files` 配额也从零算；
- 上一轮的 `.log` 和 `.gz` 一律保留，包括进程崩掉前最后几行，这些正是排查重启原因要看的；
- 启动时只删本轮目录里的 `.gz.tmp`（压了一半的文件，读不回来），`.pending` 是完整的轮转文件，留着。

旧目录不能无限增长，所以 `LOG_DIR` 下只保留最新的 `MAX_RUN_DIRS` 个启动目录，多出来的从最老的开始整目录删掉。删之前会看目录里的文件：只要还有一个 pid 在本机活着（另一次启动的进程还在写），这个目录就跳过，不删。

一次部署的进程是先后启动的，从 engine core 到最后一个 worker 可能相差几十秒（模型加载、逐个 spawn worker）。目录名是前端写下的同一个时间戳，所以这些进程仍落在同一个目录里：看目录就能完整看到这一轮谁在写、谁没起来。

### 文件数量

一个部署产生的文件数按进程数算，每侧是 DP ×（1 个 engine core + TP × PP 个 worker），PP 固定为 1。TP=1 时 world size 为 1，vLLM 选单进程 executor，worker 跑在 engine core 进程里，这一侧就只有 1 个文件：

| 进程 | 目录 | 边端 docker（TP=1） | 云端 docker（TP=4） |
| --- | --- | --- | --- |
| engine core | `<启动时间>/engine_core/` | 1 | 1 |
| worker | `<启动时间>/worker/rank{N}/` | 0（与 engine core 同进程） | 4 |
| 小计 | | 1 | 5 |

按边端 TP=1、云端 TP=4 的常规配置，一边一云一共 6 个进程在写。云端 TP=8 时是 9 个，加边端 1 个共 10 个；云端 DP=2、TP=8 时是 2 × 9 = 18 个，加边端 1 个共 19 个。

单个进程最多保留 5 个旧文件，单个目录层面还保留最多 2 次启动，所以文件总数上限是「进程数 × 5 × 2」再加正在写的那些：边端 TP=1、云端 TP=8 的一边一云是 10 个进程，理论上限 100 个旧文件加 10 个正在写的文件。

## 四、轮转、压缩、删除

文件只有三种状态：

| 名字 | 含义 |
| --- | --- |
| `lwd-edge-i0-host-1234.log` | 正在写的文件 |
| `lwd-edge-i0-host-1234.0007.log.pending` | 刚轮转出来，等着压缩线程处理 |
| `lwd-edge-i0-host-1234.0007.log.gz` | 压缩完成的旧文件，序号越大越新 |
| `lwd-edge-i0-host-1234.0007.log` | 关掉压缩时的旧文件，内容就是轮转时的原文 |

写线程里的轮转步骤：

1. 累计写入的字节数，超过 `max_file_bytes` 就轮转。
2. 刷新并关闭当前文件。
3. 取下一个序号。启动时已经扫描过自己的目录，从现有最大序号继续；轮转一次加一。
4. 把当前文件改名成 `<base>.<seq>.log.pending`，马上建新的 `<base>.log`，写一行文件头（进程类型、role、pid、主机名、打开时间、本次参数）。
5. 把 `.pending` 交给压缩线程，写线程继续写新文件。

压缩线程里的步骤：

1. `COMPRESS` 打开时，把 `.pending` 压缩成 `<base>.<seq>.log.gz.tmp`，压完改名成 `.log.gz`，删掉 `.pending`；关掉时只把 `.pending` 改名成 `<base>.<seq>.log`，也就是上表最后一行。
2. 统计本进程在本目录里的旧文件个数。`.log.gz` 和关闭压缩时留下的 `.log` 都算，`.pending` 和 `.gz.tmp` 是处理中的中间状态，不参与计数。超过 `max_files` 的，按序号从小到大删。
3. 压缩失败（例如磁盘满）只打一条控制台警告，`.pending` 留在本轮目录里，随这个启动目录一起被淘汰。

两种模式下 `max_files` 都生效，所以无论开不开压缩，每个进程的旧文件个数都有上限，不会一直增长。

删除靠序号加计数，不靠逐个改名：状态少，进程中途退出也不会留下改错名字的中间文件。

## 五、队列、级别与丢弃

- 队列长度固定，默认 8192 条，实现在 `LwdLogFileQueue`。
- 队列满了就丢这条记录并加计数，业务线程不等。写线程下一次取到记录时，先把「本轮丢了 N 条」写成一条 WARNING 行，再写这条记录。丢日志这件事本身有记录。
- 选择走哪条路：
  - `lwd_file_logger`（logger 名 `vllm.lwd.file`）是显式入口：调用它的记录控制台和文件都写，两边门槛都是 INFO。控制台级别固定为 INFO，不跟随 `VLLM_LWD_LOG_LEVEL`。
  - `vllm.lwd` 的控制台 handler 保持 `VLLM_LWD_LOG_LEVEL`，默认 `DISABLE`，行为不变。
  - `vllm.lwd` 的文件 handler 用 `LWD_FILE_LEVEL`（默认 WARNING），没有标记的 INFO 不进文件。
  - `vllm` 这个 logger 再加一个文件 handler，级别是 `VLLM_FILE_LEVEL`（默认 WARNING）。engine 自己的报错也会进文件，INFO 级别的刷屏不会。
- `lwd_file_logger` 的 `propagate=False`，控制台和文件各有一个自己的 handler，一条记录每个目的地只写一次，不会经过 `vllm.lwd` 再写一遍。
- 前缀 `[lwd] ` 从 filter 移到格式串里。文件 handler 有两个实例，给 `vllm.lwd` 和 `vllm.lwd.file` 用的格式串带前缀，给 `vllm` 用的不带，所以同一条记录不会加两次前缀。

```mermaid
flowchart TB
    A["lwd_file_logger 记录"] --> B["控制台 handler<br/>固定 INFO 起"]
    A --> C["文件 handler<br/>INFO 起"]
    D["vllm.lwd 记录"] --> E["控制台 handler<br/>VLLM_LWD_LOG_LEVEL"]
    D --> F["文件 handler<br/>只接 WARNING 以上"]
    G["vllm 记录"] --> H["文件 handler<br/>不加前缀，只接 WARNING 以上"]
```

## 六、记录格式

```
2026-12-15 10:00:00.123 WARNING [edge-i0 pid=1234 thread=EngineCore] [lwd] ...  scheduler.py:1298
```

- 时间取 `record.created`，也就是业务线程调用日志的那一刻，不是写线程写文件的时刻。写文件是异步的，不影响时间和顺序。
- 时间用本地时间，带日期和毫秒。不用 `%m-%d` 那种跨年看不出年份的写法。
- 带进程角色、pid、线程名、文件名和行号。线程名在查进程停住不动的原因时有用，能看出停在哪个线程。
- 文件里不写颜色转义符，控制台照旧带颜色。
- 每个新文件的第一行是文件头，以 `#` 开头，记录本次运行的参数。

## 七、参数

参数全部是模块常量，代码在 `vllm/lwd_log_file.py` 顶部。

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `LOG_FILE_ENABLED` | `True` | engine core 和 worker 进程启用；前端进程不启用 |
| `LOG_DIR` | `/tmp/lwd_logs` | 根目录，下面分 `engine_core/`、`worker/` |
| `MAX_FILE_SIZE_MB` | 16 | 单个文件上限 |
| `MAX_FILES` | 5 | 每个进程保留的旧文件个数 |
| `COMPRESS` | `True` | 是否压缩旧文件；关掉时旧文件保留原文，个数上限不变 |
| `LWD_FILE_LEVEL` | `WARNING` | 未标记的 LWD 日志写进文件的级别 |
| `LWD_FILE_LOGGER_LEVEL` | `INFO` | `lwd_file_logger` 记录写进文件的级别 |
| `VLLM_FILE_LEVEL` | `WARNING` | vLLM 日志写进文件的级别 |
| `QUEUE_SIZE` | 8192 | 队列长度 |
| `FLUSH_INTERVAL_S` | 1.0 | 空闲多久刷新一次 |
| `GZIP_LEVEL` | 3 | 压缩级别，速度优先 |
| `JOIN_TIMEOUT_S` | 5.0 | 关闭时等后台线程的时间 |
| `MAX_RUN_DIRS` | 2 | `LOG_DIR` 下保留几次启动的目录 |

磁盘上限：一个进程一次启动最坏 16 MiB × (5 + 1) ≈ 96 MiB 未压缩，压缩后一般 10 MiB 到 20 MiB。再乘上 `MAX_RUN_DIRS`（默认 2）就是一边一云的总量：云端 TP=4 时 6 个进程约 1.1 GiB，云端 TP=8 时 10 个进程约 1.9 GiB。这是全部写满的上限，实际日志量远低于此。

几个值在机制验证阶段会反复调，做成配置项要同时改校验、默认值、文档和拓扑兼容，与「先看机制能不能用」的目标无关。验证通过后把常量换成 `LwdLogFileConfig` 的字段，函数接口不变。

## 八、接口

想在文件里留下一条日志，就在那个调用点用 `lwd_file_logger`；其余继续用 `lwd_logger`：

```python
from vllm.lwd_logger import lwd_file_logger, lwd_logger

lwd_logger.info("...")  # 只到控制台（默认静默）
lwd_file_logger.info("...")  # 控制台和文件都写
```

`lwd_file_logger` 是普通 `logging.Logger`，`debug/info/warning/error/exception/critical` 都有。控制台和文件的默认门槛都是 INFO；要放开 debug，把 `_FILE_LOGGER_CONSOLE_LEVEL` 和 `LWD_FILE_LOGGER_LEVEL` 一起调到 DEBUG。前端进程没有文件 sink，`lwd_file_logger` 在那边只输出控制台。

模块对外暴露三个函数：

```python
def configure_lwd_log_file(
    lwd_config: LwdConfig | None, process_kind: str, rank: int | None = None
) -> None:
    """按进程类型和 worker rank 选目录，按 lwd 配置里的角色和实例号拼文件名，
    其余参数用模块常量。process_kind 取 "engine_core" 或 "worker"；
    worker 必须给 rank，engine core 传 None。重复调用无副作用。"""

def lwd_log_file_path() -> str | None:
    """返回当前进程的日志文件路径，没启用时返回 None。"""

def shutdown_lwd_log_file() -> None:
    """把队列里的记录写完、刷新、关文件，并停掉后台线程。"""
```

`lwd_log_file_path()` 留给后续的 DFX 手段：崩溃时打印线程栈、写状态快照，都能放在同一个目录里。

## 九、初始化与关闭

初始化放在两个进程入口，都在现有的 `configure_logging` 后面，不新增隐式调用：

| 进程 | 位置 | `process_kind` | rank |
| --- | --- | --- | --- |
| engine core | `vllm/v1/engine/core.py` 的 `run_engine_core` | `engine_core` | 不传 |
| worker | `vllm/v1/executor/multiproc_executor.py` 的 `worker_main` | `worker` | 该进程的 `rank` |

两个入口传的是 `vllm_config.lwd_config`。不是 LWD 部署时它是 `None`，函数直接返回，不写文件。

worker 传的 `rank` 来自进程启动参数（`kwargs["rank"]`），不用另外算，也不用和拓扑对号：executor 起进程时按 rank 递增，同一个 rank 每次重启都落到同一个 `worker/rankN` 目录。

前端进程不调用这个初始化，继续只输出到控制台。单进程调试模式（`VLLM_ENABLE_V1_MULTIPROCESSING=0`）下 engine core 跑在前端进程里，不经过 `run_engine_core`，这种模式也不写文件日志；调试时看控制台就够了。TP=1 时 worker 与 engine core 同进程，同样不经过 `worker_main`，worker 的日志混在 `engine_core/` 里。

关闭由 `atexit` 触发：先停队列，把剩下的记录写完，刷新并关文件，最后等压缩线程结束。进程收到 SIGTERM 走正常退出时也会经过这里。

进程停住不动时的行为：写线程空闲超过 `FLUSH_INTERVAL_S` 会刷新一次，WARNING 及以上写完立即刷新。所以进程完全失去响应时，最多丢最近一秒的记录。刷新不调用 `fsync`：数据已经交给内核，别的进程能读到；只有整机掉电才需要 `fsync`，那种情况不靠这份日志。

## 十、实测开销

环境：Python 3.12，Windows 开发机，单线程调用 20 万次，`tools/lwd_log_file_bench.py`。Linux 上日志框架本身一般更低，合并前在 NPU 机器上再测一遍。

| 场景 | 单次调用 |
| --- | --- |
| 级别关闭（`VLLM_LWD_LOG_LEVEL=DISABLE`） | 0.17 µs |
| 级别打开，没有文件 handler（日志框架自身） | 9.3 µs |
| 只做入队 | 1.0 µs |
| 队列已满，走丢弃分支 | 1.4 µs |
| 写线程格式化一条记录 | 6.0 µs |
| 全路径：格式化加记录、入队 | 23.2 µs |
| 压缩 56 MiB 文本（gzip 3） | 0.15 s，压后约 1/114（内容是重复文本） |

怎么读这些数：

- 业务线程的开销是最后两行的和，大约每条 23 µs。磁盘写入、轮转、压缩都在后台线程，不在这条路径上。
- 每条 23 µs 意味着一个核每秒最多处理约 4.3 万条。日志量到每秒一万条时，占掉约 23% 的一个核。开销取决于打了多少条日志，不取决于跑了多少请求。
- 压缩耗时与文本可压缩程度有关，真实日志一般压缩到原来的五分之一左右，56 MiB 的压缩时间在 0.5 秒以内，占一个核。

## 十一、功能不会被日志影响

| 风险 | 处理 |
| --- | --- |
| 磁盘慢拖住业务线程 | 业务线程只入队，不接触磁盘；队列满直接丢，不等 |
| 写文件抛异常冒到业务代码 | 写线程捕获 `OSError`，关掉文件日志，打一条控制台警告，进程继续 |
| 磁盘写满 | 同上；`.pending` 留在本轮目录里，随启动目录一起被淘汰 |
| 目录建不出来 | 打一条控制台警告，不启用文件日志，启动照常 |
| fork 后父子进程抢同一个文件 | 按 pid 重开文件，丢弃继承来的队列 |
| 退出时丢尾巴 | `atexit` 里先把队列写完再关文件，等待时间有上限 |
| 日志顺序和时间 | 时间取调用时刻，单线程按入队顺序写文件，顺序不变 |
| 控制台输出变化 | 级别、格式、颜色都不动，只是把前缀从 filter 移到格式串 |
| 队列积压占内存 | 队列长度固定，里面只放格式化后的字符串，最坏几 MB |
| 跨主机共享目录（NFS） | 能写，但改名和目录扫描在 NFS 上变慢，不建议把 `LOG_DIR` 指到跨主机的共享盘 |

热路径上的 `lwd_logger.info` 从「几乎不花钱」变成「每条 23 µs」。合并机制时要把按请求打的调试日志降到 `debug`，让文件级别停在 INFO 时不受影响。

## 十二、本次不做

- 配置项。参数全是模块常量，接 `lwd_config` 留到机制验证之后。
- 前端进程的文件日志。
- 具体记哪些业务日志。
- 把 vLLM 全量 INFO 日志写进文件（只接 WARNING 以上）。
- 崩溃时自动打印线程栈（`faulthandler`）、写调度器状态快照。
- 日志上传、日志解析工具。

## 十三、验证

- 单元测试在 `tests/test_lwd_log_file.py`：轮转、文件个数上限（开压缩和关压缩各一个用例）、压缩产物、队列满丢弃计数、fork 后按新 pid 重开文件、按进程类型和 worker rank 分目录、每次启动一个新目录、旧启动目录只留 `MAX_RUN_DIRS` 个且跳过在用的、目录不可写时只报警告。
- `tools/lwd_log_file_demo.py`：不起模型，循环写假日志，两种进程类型各跑一遍，几秒钟就能看到子目录、轮转、压缩、删除。
- `tools/lwd_log_file_bench.py`：跑第十节的调用开销和压缩耗时。
