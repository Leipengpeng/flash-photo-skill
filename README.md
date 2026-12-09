> Inside, the crimson room bloomed with light.
>
> 屋里，绯红色的房间在灯光中明亮起来。

——F. Scott Fitzgerald，《了不起的盖茨比》第一章

# 闪光灯 Skill

照片已经拍完，灯还可以重新摆。

给攀岩的人从左边补点光，让花园里的人头发边上亮一点。你可以直接拿一张原尺寸 PNG，也可以打开本地三维打光台，自己挪灯、改颜色，再按原片宽高保存。

**使用范围为非商用研究。** 本项目自有代码采用 [PolyForm Noncommercial 1.0.0](LICENSE)。打光用到的 **Apple Depth Pro 2-S 和 DSINE 均为不可商用的研究授权版本**。个人下载者也需要满足模型各自的研究用途条款。商业修图服务、付费产品集成等用途需另行取得相应权利人的许可。[两套模型的完整条款与出处](licenses/MODELS.md)

## 安装

**第一次用 Agent 安装？** 打开[从原始模型权重部署的逐步指南](docs/agent-setup.md)。里面有可以直接发给 Codex 或 DeepSeek Harness 的话、DSINE 单文件下载入口、Apple 权重与配置的取得方法，以及用一张照片验收的命令。

1. 下载 [闪光灯 Skill 安装包](https://raw.githubusercontent.com/Leipengpeng/flash-photo-skill/main/flash-photo-skill.zip)。在 DeepSeek Harness 中选择存放照片的工作区，把 ZIP 解压到工作区的 `.dsh\skills`。Codex 用户可解压到 `%USERPROFILE%\.codex\skills`。解压后从 `flash-photo-skill` 文件夹进入，里面有 `SKILL.md` 和 `run.cmd`。
2. 在 Windows x64 上准备 Python 3.13。阅读两套研究许可，从 [DSINE 作者的下载目录](https://drive.google.com/drive/folders/1t3LMJIIrSnCGwOEf53Cyg0lkSXd3M4Hm) 取 `exp001_cvpr2024/dsine.pt`。在 Skill 文件夹的 PowerShell 里运行下面的命令，把引号内换成刚下载的文件路径。
3. 首次配置会建立本地 Python 环境，从上游下载固定版本的研究代码与 Apple 权重，校验 SHA-256。模型默认缓存在 `%USERPROFILE%\.cache\flash-photo-research`。之后的补光和网页导出都在本机进行。

```powershell
.\setup.cmd "D:\模型\exp001_cvpr2024\dsine.pt"
```

已有合法取得的 A 版 ONNX 文件时，也可以运行 `.\setup.cmd --onnx`，把 `depth-pro-2-s.onnx` 和 `dsine.onnx` 放进 Skill 的 `geometry-runtime\models`。也可用环境变量 `PHOTO_LIGHT_ONNX_DIR` 指向两份模型所在的目录。该路径使用与录屏相同的 ONNX Runtime CPU 推理。首次安装的原始权重路径使用官方网络的 PyTorch CPU 推理。

## 给照片打光

> 攀岩那张脸有点暗，从左边补点光。修好把原来大小的图给我。

> 戴眼镜那张我想自己挪挪灯，帮我打开打光台。

网页有 15 套预设，涵盖直闪、左右硬光、矩形和八角柔光箱、长条轮廓光、环形灯、圆形聚光和双灯。直接出图支持其中 8 套。多图打光台保留每张照片在当前页面里调过的灯位。输出是原像素宽高的 8 位 sRGB PNG。深度默认长边最多 1536 像素，法线在原图网格分块估计。[Skill 调用说明](SKILL.md)

## 版本与许可

本版沿用原片的像素网格、Depth Pro 2-S 深度、DSINE 法线与面光源计算。公开安装包采用标识符混淆和无源码映射的浏览器构建。权利与限制见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和[模型许可](licenses/MODELS.md)。

此前的生成式闪光灯、原尺寸融合与 16 位输入流程仍可按[旧流程说明](references/legacy-skill.md)调用。旧版安装包保存在[历史快照](https://github.com/Leipengpeng/flash-photo-skill/tree/78b2b1faae9f0c4682d0edce8d86f069269e3e7e)。
