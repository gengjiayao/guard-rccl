# RCCL 接收端拥塞控制与元语优化

本实现保存 AlltoAll 接收准入和轮转、AllReduce 流水线与数据路径优化，以及用于消融的实验开关。核心 `src/` 与构建文件来自实机验证版本 `8e49580eedcc8688d40e0f4535d7761d5cf67634`，其中最后一次算法代码变更为 `f72b68e7ec8cbaf13657ce9bdc36a1590e992f80`。这些标识用于对应离线实验归档；本次整理提交不引入包含大量构建日志的旧研究分支历史。

当前仓库主线此前已包含接收驱动 flow control。本次补齐其低开销处理、gfx936 兼容路径和 RXCC 研究实现。源码保留实测版本的可选实验分支；没有收益证明的选项不会在提供的性能配置中开启。

## 实现范围

| 代码位置 | 功能 |
| --- | --- |
| `src/collectives.cc`、`src/enqueue.cc` | 将 AlltoAll 标记传递到 P2P 任务；对完整、均匀的单次 AlltoAll 进行匹配轮次重排和分批准入；选择 AllReduce 协议、通道和分块策略 |
| `src/transport/net.cc` | 限制未完成接收授权，支持 eager proxy 推进、共享字节预算和独立遥测输入；为符合条件的 collective 连接选择 GDR 路径 |
| `src/proxy.cc`、`src/include/rxcc_semantic.h` | 传递 ReduceScatter/AllGather 或 Tree 阶段信息，提供默认关闭的阶段、尾部与服务顺序实验 |
| `src/include/rxcc_budget.h` | 节点内跨进程字节预算，完成后归还；允许进度保底借用，因此是软预算 |
| `src/include/rxcc_progress.h` | 默认关闭的完成进度反馈；测量包含 GPU、发送方和 proxy 等待，不等同于网络 RTT |
| `src/init.cc` | 默认关闭的 Ring 方向调整，限定单 NIC、8 个 gfx936 GPU 等拓扑条件，并尊重显式 Ring/graph 设置 |
| `ext-tuner/rxcc/` | 实测尺寸调优插件；限定 5 节点、40 ranks，尊重显式算法/协议以及不可用算法掩码 |

AlltoAll 波次限制的是 kernel plan 中的有效通信轮次，不能解释为网卡 QP 数量的硬上限。混合 Send/Recv、多个分组 AlltoAll 或不均匀数据量使用原调度路径。Ring 方向属于 communicator 的图设置，可能影响其他 Ring collective；不能宣称仅影响 AllReduce。

RXCC 总开关默认关闭。早期 BW200 平台策略及 gfx936 GDR 安全回退保留原实测源码行为；这不意味着库在所有平台上的默认行为都与官方 RCCL 相同。提供的性能配置显式关闭早期 BW200 Tree 强制规则和旧 `NCCL_RECV_FC_ENABLE`，避免与 RXCC 配置叠加。

## 使用与检查

RCCL 本体沿用仓库现有构建说明，需要目标 Linux ROCm/DTK 环境。纯主机检查可以独立运行：

```bash
bash scripts/rxcc/check.sh
```

检查覆盖 8 进程共享预算归还、AlltoAll 轮次排列和阶段边界，以及 tuner 的 ABI、拓扑限制、无效规则和算法掩码。它们不能替代多 GPU 正确性和性能回归。

在目标 Linux 主机编译尺寸插件，并载入五节点实验配置：

```bash
make -C ext-tuner/rxcc
export RCCL_RXCC_TUNER_LIBRARY="$PWD/ext-tuner/rxcc/build/librccl-tuner-rxcc.so"
source scripts/rxcc/profile-40rank.sh
```

随后使用该修改版 RCCL 启动 rccl-tests；需要自行设置 MPI 主机列表、每节点 8 ranks、GPU 可见性、网卡/HCA、RoCE GID 和动态库搜索路径。配置中的 AlltoAll 尺寸范围按 40 ranks 计算，不能直接用于其他节点数。配置是历史验证参数的提取，应用前应检查设备拓扑。插件沿用仓库现有独立 v3 插件头文件，以便不依赖本机 HIP 头文件进行主机侧构建与检查。

## 已有结果与反馈限制

2026 年 10 月 29 日的 5 节点、40 GPU 验证中，相对同环境官方 RCCL 基线，AllReduce 64/256 MiB 的配对耗时降幅中位数为 13.75%/15.95%（各 6 轮）；AlltoAll 64/256 MiB 为 54.39%/25.61%（各 3 轮）。这些是历史结果，不是所有消息大小、拓扑或背景负载下的保证。

AlltoAll 收益包含接收准入和 peer 调度；大消息 AllReduce 收益主要来自 Ring 方向、GDR 路径及并行配置，尚未证明接收限流本身有稳定额外收益。AllReduce 的阶段和尾部优先级、完成进度反馈及紧凑通道实验保留为消融选项，性能配置均将它们关闭。

`RCCL_RXCC_STATE_PATH` 可接入节点采样进程发布的共享遥测记录，数据路径本身不读取 sysfs。最新性能配置不接入 CNP/ECN 控制；过去 CNP 控制测试没有稳定超过强固定对照，真实 CE 计数链路仍未确认。仓库不包含关闭网卡 RP 的实现或成功实验结论。

原始数据、动态库、构建缓存、日志和重复源码快照保存在离线归档中。本次代码整理未重新运行 GPU 实验；核心文件与实测版本一致，新增包装和主机检查单独验证。
