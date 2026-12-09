# 用 Agent 部署闪光灯 Skill

第一次安装时，先用浏览器取一份 DSINE 法线权重，再把文件路径交给 Agent。安装脚本会配置 Python 环境，下载 Apple 深度模型，并逐个校验文件。配好后，两套模型都在本机运行，同一台电脑可以反复给不同照片打光。

## 可以直接发给 Agent 的话

> 帮我在这台 Windows 电脑上安装闪光灯 Skill。请先读 https://github.com/Leipengpeng/flash-photo-skill/blob/main/docs/agent-setup.md ，检查 Python 和已有模型缓存，告诉我需要亲自下载哪个文件。我把文件路径发给你以后，请完成安装，用我指定的一张照片导出原尺寸 PNG，再复用同一张照片的深度和法线打开打光台。最后把成品位置、原图和成品的宽高发给我。

## 1. 部署前准备什么

- **电脑和 Agent**：本指南的命令适用于 Windows x64、64 位 Python 3.13 和 PowerShell。Codex 或 DeepSeek Harness 需要能在这台电脑执行命令、读写 Skill 和照片目录。CPU 即可运行。请在 Agent 实际使用的终端执行下面的检查，预期看到 `3.13.x 64`。需要安装 Python 时，安装后重开终端再检查。[Python 官方 Windows 下载页](https://www.python.org/downloads/windows/)
- **使用范围**：先阅读两款模型各自的非商用研究许可，确认本次用途符合条款。安装包提供工具，权重取自各自作者。需要联网的环节是首次取得代码、权重和 Python 依赖；模型准备完成后，处理照片可在本机离线进行。[模型许可与出处](../licenses/MODELS.md)
- **磁盘和网络**：两份原始权重合计约 389 MB，Python、CPU 版 PyTorch 和其他依赖另占空间。首次安装需能访问 Google Drive、Hugging Face、GitHub 原始文件、PyPI 和 PyTorch 下载站。准备一张能由本机读取的 JPG 或 PNG 用于验收。

```powershell
python -c "import sys, struct; print(sys.version.split()[0], struct.calcsize('P') * 8)"
```

## 2. 下载两套原始模型

| 模型 | 需要的文件 | 怎么取得 |
| --- | --- | --- |
| DSINE 法线模型 | `dsine.pt`，291,298,581 字节 | **用户下载。** 打开[作者的 dsine.pt 文件页](https://drive.google.com/file/d/1Wyiei4a-lVM6izjTNoBLIC5-Rcy4jnaC/view)，点击下载。如果从[作者的共享目录](https://drive.google.com/drive/folders/1t3LMJIIrSnCGwOEf53Cyg0lkSXd3M4Hm)进入，依次打开 `checkpoints → exp001_cvpr2024 → dsine.pt`。只需这一个文件。 |
| Apple Depth Pro 2-S 深度模型 | `model.safetensors`，97,264,508 字节；配套 `config.json`，268 字节 | **安装脚本自动下载。** 两个文件都来自 [Apple 官方固定版本](https://huggingface.co/apple/DepthPro2-S/tree/903a1c1ade918831d138adcc4aedbcc8f4da0078)。如果 Agent 的终端访问较慢，可以用浏览器下载[权重](https://huggingface.co/apple/DepthPro2-S/resolve/903a1c1ade918831d138adcc4aedbcc8f4da0078/model.safetensors)和[配置](https://huggingface.co/apple/DepthPro2-S/resolve/903a1c1ade918831d138adcc4aedbcc8f4da0078/config.json)，按第 3 步放进缓存。 |

DSINE 下好后，把**本机完整路径**发给 Agent，例如 `D:\模型\exp001_cvpr2024\dsine.pt`。也可以直接给它已有的、校验一致的文件路径。下面这一步能在安装 PyTorch 之前发现下错实验版本或误存网盘网页的问题。

```powershell
$dsine = 'D:\模型\exp001_cvpr2024\dsine.pt'  # 换成实际下载位置
$expected = '629472c66ea9ec83bab6ba7c957ad7d983bb9c91063a54ad74ff5b8229cbf22f'
if ((Get-FileHash -LiteralPath $dsine -Algorithm SHA256).Hash -ne $expected) {
    throw 'DSINE 文件不匹配，请重新从 exp001_cvpr2024 下载 dsine.pt。'
}
```

## 3. 让 Agent 安装

1. 下载[发布版 ZIP](https://raw.githubusercontent.com/Leipengpeng/flash-photo-skill/main/flash-photo-skill.zip)。ZIP 内已有 `flash-photo-skill` 文件夹。Codex 解压到 `%USERPROFILE%\.codex\skills\`；DeepSeek Harness 解压到**所选工作区**的 `.dsh\skills\`。最终路径应该只有一层 `flash-photo-skill`，里面可同时看到 `SKILL.md`、`setup.cmd`、`run.cmd`。
2. 在包含这三个文件的目录打开 PowerShell。**默认缓存**是 `%USERPROFILE%\.cache\flash-photo-research`。想把模型放到其他盘，可以先执行 `$env:PHOTO_LIGHT_HOME = 'D:\模型\flash-photo-research'`，并让以后执行打光的 Agent 也使用这个值。手动取得 Apple 文件时，将两份文件放进该缓存的 `weights\` 子目录，保留原名。
3. 将下方命令的路径换成实际的 DSINE 文件。脚本使用当前 `python` 建立 Skill 专用的 `.venv`，安装 CPU 依赖，把 DSINE 复制进缓存，再从上游补齐 Apple 权重、配置和两套模型的推理代码。它会复用校验通过的缓存文件。[安装脚本](../setup.cmd) · [下载地址和 SHA-256 完整清单](../scripts/model-sources.json)

```powershell
.\setup.cmd "D:\模型\exp001_cvpr2024\dsine.pt"
```

终端显示 **“两套研究模型的文件已核验。”** 并打印缓存路径，就可以用照片试一次。缓存的 `weights\` 下应当有 `dsine.pt`、`model.safetensors`、`config.json`，`upstream\` 下应当有 `depth\` 和 `dsine\`。

## 4. 用一张照片验收

把下面的 `$photo` 改为真实照片路径，从 Skill 目录执行。第一条打光命令会推理并生成 PNG；第二条复用同一次推理结果，打开可拖灯的网页。

```powershell
$photo = 'D:\照片\人像.jpg'
$result = Join-Path (Split-Path -LiteralPath $photo) '补光验收'
$png = Join-Path $result '出图'
$web = Join-Path $result '打光台'

.\run.cmd "$photo" --out "$png" --preset cyan-soft --png
if ($LASTEXITCODE -ne 0) { throw '出图失败，请检查上一条命令的输出。' }
.\run.cmd "$photo" --out "$web" --preset cyan-soft --reuse-geometry "$png" --open
```

| 验收项 | 从哪里看 |
| --- | --- |
| 两款原始模型实际参与推理 | 打开 `出图\场景记录.json`。新照片第一次推理应记录 `depth = Depth Pro 2-S`、`normal = DSINE`、`provider = Upstream PyTorch CPU`。同目录可查看 `深度预览.png` 和 `法线.png`。 |
| 交付图保持原片宽高 | 打开 `出图\人像-补光.png`，文件名随照片名变化。对照 PNG 属性中的尺寸与记录里的 `original_size`，手机竖拍按照片实际显示方向核对。 |
| 网页能继续改灯 | 在 `打光台\打光台.html` 中换一个灯位、导出一张 PNG。转移网页时复制整个 `打光台` 文件夹，其中的 `native.js` 用于原尺寸导出。 |

## 已有 ONNX 或遇到安装问题

| 情况 | 操作 |
| --- | --- |
| 已合法取得本 Skill 使用的两份 ONNX | 把 `depth-pro-2-s.onnx`、`dsine.onnx` 放在 Skill 的 `geometry-runtime\models\`，或用 `$env:PHOTO_LIGHT_ONNX_DIR` 指向同时含有这两份文件的目录，再运行 `.\setup.cmd --onnx`。运行第 4 步即可验证，场景记录应为 `ONNX Runtime CPU`。这个安装选项只装运行环境；首次从原始权重部署请走第 2、3 步。 |
| 下载中断或出现 `SHA-256 mismatch` | 对照[清单](../scripts/model-sources.json)定位报错文件；DSINE 核对实验名，Apple 核对固定版本和文件名。修正文件或恢复网络后，用同一条命令重跑安装，已校验的缓存会直接复用。 |
| 安装成功，Agent 却找不到模型 | 比对安装时打印的缓存目录和 Agent 当前的 Windows 用户、`PHOTO_LIGHT_HOME`。若要使用原始权重，检查是否设置了 `PHOTO_LIGHT_ONNX_DIR`，以及 Skill 中是否已有 ONNX 模型。运行器会优先选择成对的 ONNX 文件。 |
| Agent 找不到 Skill 或窗口没有弹出 | 确认当前会话打开了正确的工作区，解压后能在 Skill 根目录找到 `SKILL.md`，必要时重新打开 Agent 会话。网页已经生成时，可在文件管理器中直接双击结果目录里的 `打光台.html`。 |
