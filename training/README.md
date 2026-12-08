# Lumine 2 后训练管线（录制 → 数据清洗与思考合成 → LoRA 训练 → 合并与 V4 量化）

采用 **「训练用 LoRA、部署合并回 BF16 后走 V4 NVFP4/FP8 量化产线导出独立模型」** 路线：
- 单卡 A100 80GB 即可在 30–90 分钟完成微调；
- 多游戏可各自保存轻量 LoRA，按权重混配后合并；
- 推理服务端（`server/sash`）零改动、零速度损失（保持 SM120 NVFP4 Decode ~8.4ms / Prefill ~92ms）。

---

## 1. 本地录制人工游玩数据（独立 CLI）

在 Windows 游戏机上运行（若游戏为管理员权限，请以管理员身份打开终端）：

```powershell
cd D:\Code\Lumine2\client
.\.venv\Scripts\python.exe record.py `
  --game arknights_endfield_cn `
  --instruction "推进游戏主线剧情，探索附近区域" `
  --output-dir ..\datasets
```

- 快捷键：`Ctrl+F12` 暂停/恢复录制、`Ctrl+F9` 标记精彩/脱困关键帧、`Ctrl+C` 停止并自动校验。
- 仅在目标游戏窗口处于前台时采集（切屏自动暂停）；鼠标使用 Win32 Raw Input 采集真实相对位移，键盘 30 Hz 采满 6 时间片。
- 单独校验某次录制：

```powershell
.\.venv\Scripts\python.exe record.py --verify ..\datasets\arknights_endfield_cn\<session_id>
```

---

## 2. 清洗数据、合成稀疏思考链并混入防遗忘回放

```powershell
cd D:\Code\Lumine2\client
.\.venv\Scripts\python.exe ..\training\prepare_dataset.py `
  --datasets-dir ..\datasets `
  --output-dir ..\training\prepared `
  --replay-logs execution_data\general_game_async_20261208_162235_562183.jsonl `
  --replay-ratio 0.30 `
  --synthesize-thoughts `
  --synth-api-url https://api.openai.com/v1/responses `
  --synth-model gpt-5-mini
```

- 不加 `--synthesize-thoughts` 可先离线干跑验证全流程；
- 合成结果实时写入 `thought_cache.jsonl`，中断重跑不会重复计费；
- 同时输出 `train.jsonl`、`val.jsonl`（按 episode 严格切分防泄漏）、`stats.json` 和 `calib_frames.json`（可直接混入 V4 量化校准集）。

---

## 3. Colab A100 训练 LoRA（冻结 ViT 与 MTP 头）

上传 `training/prepared` 及对应帧目录到 Google Drive，在 Colab A100 运行 `colab/Lumine2_Colab_LoRA_SFT.ipynb`，或直接命令行运行：

```bash
pip install -r training/requirements.txt
python training/train_lora.py \
  --base-model ByteDance-Seed/Lumine-2-CN \
  --train-file training/prepared/train.jsonl \
  --val-file training/prepared/val.jsonl \
  --output-dir training/outputs/lora_endfield \
  --lora-r 32 --lora-alpha 64 --epochs 2 --lr 1e-4 --grad-accum 8
```

`train_lora.py` 会自动扫描 `Qwen3_5ForConditionalGeneration` 的 Full-Attention、24 层 GDN 线性注意力及 MLP 线性层注入 LoRA，严格冻结 `visual` 和 `mtp` 头。

---

## 4. 合并 LoRA 并接 V4 量化导出独立模型

单 LoRA 或多游戏加权混配均可：

```bash
python training/merge_lora.py \
  --base-model ByteDance-Seed/Lumine-2-CN \
  --adapter training/outputs/lora_endfield:0.8 \
  --adapter training/outputs/lora_neverness:0.6 \
  --output-dir training/outputs/lumine2_merged_bf16
```

合并完成后，将 `colab/Lumine2_CN_Colab_FP8_NVFP4_Quantize_V4.ipynb` 的基础模型路径指向 `lumine2_merged_bf16`（并可选混入 `calib_frames.json` 帧做量化校准），跑完即得可直接在本地 RTX 5090 / SM120 运行的独立 NVFP4/FP8 模型目录。
