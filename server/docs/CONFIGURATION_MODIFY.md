# 本地扩展配置说明（CONFIGURATION_MODIFY）

本文档专门记录本分支相对于上游 `CONFIGURATION.md` / `CONFIGURATION.zh-CN.md` 额外新增的配置项，避免直接修改上游文档并在同步上游时产生冲突。

所有环境变量均在 [sash/config.py](../sash/config.py) 中声明（标记为 `custom=True`），并遵循相同的类型校验和默认值机制。

---

## 1. 服务端扩展环境变量

| 参数 | 类型 | 默认值 | 分组 | 说明 |
| --- | --- | --- | --- | --- |
| `PREFILL_CHUNK` | `int` | `2048` | Model（高级） | 每个预填充分块的最大 token 数；减小此值可降低预填充峰值临时显存占用。 |
| `NVFP4_MODE` | `native` \| `reference` | `native` | Kernels & Hardware | NVFP4 检查点执行模式：`native` 要求 SM120 架构及原生 cuBLASLt/CUTLASS NVFP4 内核；`reference` 显式选择较慢的 W4A16 反量化参考路径（用于调试或非 SM120 验证）。 |
| `NVFP4_DECODE_W4A16` | `bool` | `1` | Kernels & Hardware | **默认开启**。在 `NVFP4_MODE=native` 下，Decode 阶段（`M <= 16`）自动走直接读取 swizzled scale 的高速 Split-K W4A16 GEMV（Prefill 仍保持 SM120 原生 W4A4）。零额外显存、兼容 CUDA Graph，消除解码期 4-bit 激活误差并在 RTX 5070 Ti 上比 W4A4 解码快 **2.6×–3.2×**（可设 `0` 退回纯 W4A4 解码）。 |
| `DYNAMIC_KV_CACHE` | `bool` | `1` | Kernels & Hardware | **默认开启**（仅单卡分页 FP8 生效）。按需动态分配分页 FP8 KV 缓存：启动时仅分配 `DYNAMIC_KV_INIT_TOKENS`（默认 16K ≈ **256 MiB**，相比 128K 静态预分配立省 **~1.75 GiB**），运行中按 `DYNAMIC_KV_CHUNK_TOKENS`（默认 16K）无缝扩容且通过固定地址指针盒保持 **CUDA Graph 零重捕**，会话重置或大幅淘汰时自动缩容归还显存（可设 `0` 恢复全量预分配）。 |
| `DYNAMIC_KV_INIT_TOKENS` | `int` | `16384` | Kernels & Hardware（高级） | 开启 `DYNAMIC_KV_CACHE=1` 时的初始 KV 缓存容量（向上对齐至 128 的倍数）。 |
| `DYNAMIC_KV_CHUNK_TOKENS` | `int` | `16384` | Kernels & Hardware（高级） | 开启 `DYNAMIC_KV_CACHE=1` 时的单次扩容步长（向上对齐至 128 的倍数；缩容采用 2 倍步长迟滞避免抖动）。 |
| `NVFP4_VRAM_BUDGET_GIB` | `float` | `0` | Kernels & Hardware | 可选的 NVFP4 服务端显存预算检查上限（单位 GiB）；`0` 表示关闭限制。仅在预热后校验服务端占用，不会为游戏预留显存。 |
| `PINNED_VIT_OFFLOAD` | `bool` | `0` | Kernels & Hardware（高级） | **默认关闭**。开启（`1`）后，将 ViT 各层及 merger 大权重矩阵驻留在锁页主机内存中，在图像预填充期间通过独立 copy stream 与 2-slot GPU 双缓冲按层流式加载（Qwen3.5-9B 约省 **~400 MiB** 显存，输出比特等价，开启时自动跳过 ViT CUDA Graph）。 |
| `MIXED_LM_HEAD` | `bool` | `0` | Kernels & Hardware（高级） | **默认关闭**。开启（`1`）后，将高频与动作词表（`draft_ids ∪ reason_draft_ids`，9B 默认 65,536 行）保留为精确 **FP8**，其余冷门词表行在加载时分块量化为 **group-16 NVFP4**（9B 默认约省 **~312 MiB**，配合 `REASONING_DRAFT_VOCAB=0` 约省 **~416 MiB**）。单卡 FP8 生效，完整兼容 CUDA Graph 与 `ACTION_GRAMMAR` 稀疏动作头。 |
| `PINNED_COLD_LM_HEAD` | `bool` | `0` | Kernels & Hardware（高级） | **默认关闭**（高级可选项）。配合 `MIXED_LM_HEAD=1` 将冷门词表的 NVFP4 行零拷贝驻留到锁页主机内存（`cudaHostGetDevicePointer`），9B 模型可在 `MIXED_LM_HEAD=1` 基础上额外再省 **~400 MiB** 显存；纯动作步零 PCIe 流量、兼容 CUDA Graph，但思考步每次解码需经 PCIe 读取冷词表（约 +30 ms/步），仅建议极限压显存时手动开启。 |
| `GDN_BF16_ROLLBACK` | `bool` | `1` | Kernels & Hardware（高级） | **默认开启**。将 24 层 GDN 的 3 份投机解码回滚快照（`rec0`/`rec1`/`rec2`）存为 **BF16**，而主循环状态累加器 `rec_in` 仍保持完整 **FP32**，直接节省约 **72 MiB** 常驻显存并将投机回滚快照读写带宽减半（可设 `0` 恢复全 FP32 快照）。 |
| `PREFILL_CUDA_GRAPH` | `bool` | `0` | Kernels & Hardware（高级） | **默认关闭（实验性，Windows WDDM 不建议开启）**。单卡 SM120 上针对 720p（`896`/`960` 定长桶）与 540p（`544`/`576` 定长桶）单帧轮次捕获 32 层 LLM Prefill CUDA Graph；在 Windows WDDM + 思考压缩/动态 KV 扩容缩容时反复销毁重建图池易触发与 ViT CUDA Graph 冲突的 `cudaErrorIllegalAddress` 崩溃，且空载仅快 ~1.3 ms，建议保持关闭。 |

---

## 2. 低显存组合建议（16 GiB 显卡同时运行游戏）

在已启用 NVFP4 模型与 `PINNED_EMBED_OFFLOAD=1` 的基础上，如需进一步压缩服务端常驻显存，可按优先级叠加：

1. **零精度损失优先（约省 ~400–640 MiB）**：
   ```powershell
   $env:PINNED_VIT_OFFLOAD = "1"
   ```
2. **继续压缩（合计约省 ~750–850 MiB，动作与常用词表保持精确 FP8，不影响思考解码速度）**：
   ```powershell
   $env:PINNED_VIT_OFFLOAD = "1"
   $env:MIXED_LM_HEAD = "1"
   ```
3. **如仍需降低预填充峰值、MTP 缓存与分配器碎片**（以上各项已在 `start_server_lowvram.bat` 默认启用）：
   ```powershell
   $env:PREFILL_CHUNK = "1024"
   $env:MTP_KV_LEN = "8192"
   $env:PYTORCH_ALLOC_CONF = "max_split_size_mb:128"
   ```
4. **极限压显存（可选，再省 ~400 MiB，但会拖慢思考步解码）**：
   ```powershell
   $env:PINNED_COLD_LM_HEAD = "1"
   ```

---

## 3. 根目录 Windows 启动配置

- [model_path.txt](../../model_path.txt)：Windows 一键启动脚本 [start_server.bat](../../start_server.bat) 与 [start_server_lowvram.bat](../../start_server_lowvram.bat) 均会从该文件的首个非空、非注释行读取 `MODEL_PATH`（模型本地目录路径）。
- [start_server.bat](../../start_server.bat) 与 [start_server_lowvram.bat](../../start_server_lowvram.bat)：默认启用 `UNIFIED_DECODE_GRAPH=1`、`PREFILL_CHUNK=1024`、`VIT_FP8_OPT=1`、`PYTORCH_ALLOC_CONF=max_split_size_mb:128`（720p 单帧一次完成预填充、合并解码 CUDA Graph，并开启 SM120 融合 FP8 ViT epilogue）。
- [start_server_lowvram.bat](../../start_server_lowvram.bat)：低显存启动脚本，在 `start_nvfp4.ps1` 基础上自动开启 `PINNED_VIT_OFFLOAD=1`、`MIXED_LM_HEAD=1` 与 `MTP_KV_LEN=8192`，同时保留完整默认上下文长度（128K KV / 120 帧 / 15 轮思考历史）。
