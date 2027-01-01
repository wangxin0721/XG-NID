# CIC-IDS2017 独立数据准备启动器

目标是为[第六阶段预处理](../README.md)提供五对同名的 PCAP 和修正版 CSV。此处到排序与文件完整性验证为止。程序没有训练、构图、标签匹配、划分或读取现有测试集的入口，不安装依赖。当前训练结束或另有独立的空闲资源窗口后，才手动执行正式步骤。

## 来源和完整性

- [UNB 数据说明](https://www.unb.ca/cic/datasets/ids-2017.html)。实际 PCAP 使用 [bvsam](https://huggingface.co/datasets/bvsam/cic-ids-2017/tree/main/pcap) 与 [Ariasyah](https://huggingface.co/datasets/Ariasyah/cic-ids-2017/tree/main/pcap) 两个第三方镜像。[sources.json](sources.json) 锁定两个仓库版本、五个文件名、字节数及两端一致的 SHA256。周三文件名中的 working 为小写。哈希来自镜像元数据，未取得 UNB 独立签发的校验表。五天总计 52,433,389,872 字节。
- [CNS2022 修正版目录](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/) 和[作者处理说明](https://github.com/GintsEngelen/CNS2022_Code)。锁定 ZIP 长度 343,549,013 字节和 Last-Modified，要求五个预期成员、各自 CRC、91 列和当前标签必需字段。仅抽取白名单中的 CSV，限制总解压体积。未核实到作者公布的 SHA256。默认首次校验完成后保存 ZIP 和五个 CSV 的 SHA256，后续逐次复验。首次本地摘要只能用于后续一致性检查。若另有可信 ZIP 哈希，在第一次预检前设置 `export C17_LABEL_SHA256=<64位小写十六进制>`，正式运行及恢复时保持相同配置。
- [pcapfix 源码](https://github.com/Rup0rt/pcapfix/blob/master/pcapfix.c)与[部分发行版手册](https://manpages.debian.org/unstable/pcapfix/pcapfix.1.en.html)对成功修复时的退出码描述有差异。结合退出码、成功消息和输出文件判定，失败或含混的结果停止。未修复时直接从已验证的原件读取。修复仅写独立副本。用 [reordercap](https://www.wireshark.org/docs/man-pages/reordercap.html) 按时序输出。仅接受当前接口支持的 Ethernet classic PCAP 2.4，逐帧检查时间不倒退，比较排序前后帧数、捕获字节总数以及包含纳秒时间、长度和报文内容的逐帧 SHA256 模 2^256 累加和。这个和用于检查乱序前后多重集合的一致性，不能充当外部来源认证。修复前后内容允许发生改变。

## 在服务器执行

在 wx 环境的原 XG-NID 仓库中执行。使用交付消息的准确提交号设置 REV。Git 只提取该提交的实验子目录，没有 checkout、pull、合并或对原索引的写入。Python 3.10+ 标准库，另外依赖 Bash、Git、tar、pcapfix、reordercap。默认使用 `$HOME/xgnid_cicids17_v1/acquire_v1`。若需改用大盘，在第一次预检前指定独立的绝对目录 `export C17_BASE=/mnt/data/xgnid_cicids17_v1/acquire_v1`，后续保持一致。为避免误用其他目录，data 子目录应由本启动器首次创建。

### 第一步只预检

```bash
conda activate wx
cd /home/nzxn/下载/WX/load/XG-NID
: "${REV:?设置本次交付的40位提交号}"
git fetch --no-tags origin refs/heads/codex/cicids17-prep-v1
git show "$REV:experiments/cicids17_v1/acquire/run.sh" | bash -s -- "$REV" preflight
```

预检对两个镜像的五天文件及一个 ZIP 共发起 11 个 HEAD 请求，重定向也保持 HEAD。没有 GET 降级，没有样本处理。检查文件类型、长度、ZIP 版本、断点支持、工具可执行文件摘要、磁盘和互斥锁。对每天的 PCAP 至少须有一个镜像通过。仅写专用目录的运行记录、预检标记及 Git 汇总回执。失败会使本次预检无效。首次空目录的空间估算为三份报文容量、ZIP、最多 12 GiB 解压空间及 10 GiB 余量，共约 169 GiB。建议预留 200 GiB 以上，额外构图与缓存另计。

### 第二步正式获取或恢复

仅在预检回执核验通过并安排空闲窗口后手动执行。此命令会下载约 52.78 GB。

```bash
git show "$REV:experiments/cicids17_v1/acquire/run.sh" | bash -s -- "$REV" download --offline-window
```

- 单进程串行，每秒最多约 10 MiB，禁用可见 GPU，限制常用线程池。系统有 nice、ionice 时降低 CPU 和 I/O 优先级。全量哈希、排序仍消耗内存和磁盘，参数表示人工选定空闲窗口，程序不会自动检测正在训练的任务或自动排队。
- 先 ZIP，再周五、周一、周四、周二、周三。每个文件最多尝试六次，PCAP 在两个固定镜像间交替。断点保存在 .part，检查 HTTP 206 与 Content-Range。若收到合法完整响应则隔离原片段并重写，绝不追加完整响应。哈希不符的文件保留为 .rejected-*，不会进入下一步。磁盘减少或源版本变化时先排查再恢复。
- 同一数据目录互斥。大文件按字节续传，修复与排序按阶段恢复。中断的工具步骤会从本步骤开头重做。已经校验的原件和阶段结果先复核哈希再复用。正式阶段同时检查预检的源码、清单、工具、路径和可选 ZIP 摘要绑定。若更换实现、软件或绑定，请使用新的独立目录重新预检。
- 遇到断网、磁盘异常或可捕获中断，解决问题后重新执行第二步。完整性检查不通过的已发布目录保持原样，不自动覆盖。中断后遗留的 .part 和 .rejected-* 只留在本地。回执不含原始文件、报文、CSV 行、签名 URL 或工具原始日志。
- 全部校验完成才将 staging 原子改名为 paired。运行结束会输出 READY 与文件集合摘要。后续预处理请设置 `RAW="${C17_BASE:-$HOME/xgnid_cicids17_v1/acquire_v1}/data/paired"`，再按[原有流程](../README.md)单独执行 inventory、pilot。不要沿用旧示例中的默认 RAW 路径。

## 输出及复核

```text
acquire_v1/
  runs/<运行号>/    归档源码、工具日志、summary.json、receipt.json、retry.sh
  data/
    owner.json       目录归属
    preflight.json   最近预检许可及绑定
    state.json       完成的摘要与阶段
    raw/             ZIP、原始 PCAP、断点及隔离文件
    repaired/        有修复时的副本及排序工作文件
    staging/         未完成时的暂存区
    paired/          成功后五个小写星期名的 .pcap 和五个同名 .csv
```

正常结束、失败或捕获 INT、TERM、HUP 后，尝试将唯一的 receipt.json 上传至 `codex/cicids17-fetch-<运行号>`。终端打印 receipt_branch 和 receipt_commit。退出 75 表示汇总推送失败，在原仓库执行 `bash "<该次run目录>/retry.sh"` 重新推送相同提交。SIGKILL、断电、磁盘耗尽或 Git 失效可能没有回执，重新运行会校验本地状态。预检失败返回 2，普通执行失败返回 1。

从 GitHub 按提交取回回执，分别保存到本地隔离目录。在相同代码提交下运行以下离线核对。提供外部 ZIP 哈希时第二条命令另加 `--label-sha "$C17_LABEL_SHA256"`。

```bash
python -B experiments/cicids17_v1/acquire/verify_receipt.py "$REV" preflight.json
python -B experiments/cicids17_v1/acquire/verify_receipt.py "$REV" download.json --preflight preflight.json
```

核对工具按源码清单复算全量字节数、预检摘要绑定、全部源文件 SHA256 对照、排序前后计数与摘要守恒以及十个文件的集合摘要。聚合回执不允许从 GitHub 逐包重算，报文级核查须在受控数据环境进行。

## 离线检查范围

`python -B experiments/cicids17_v1/acquire/test_offline.py` 使用合成报文、内存 HTTP 响应及替代工具，覆盖预检隔离、异常响应、下载中断、哈希错误、修复退出码差异、排序错误、阶段重用、并发互斥、磁盘变化和回执篡改。本机另在临时 Git 仓库演练启动命令及只含一个汇总文件的推送。没有下载真实数据，真实服务器工具版本、网络和全量资源消耗仍须验证。
