---
name: flash-photo-skill
description: 给实拍照片补光，使用 Depth Pro 2-S 深度和 DSINE 法线，直接交付原尺寸 PNG 或打开可拖动灯具的本地打光台。适合面部补光、侧光、轮廓光与双灯布光的非商业研究。
---

# 摄影打光台

本项目自有程序采用 PolyForm Noncommercial 1.0.0。**Depth Pro 2-S 和 DSINE 都是不可商用的研究授权模型**。首次安装前向使用者说明适用范围，参阅[许可与模型来源](licenses/MODELS.md)及[安装说明](README.md)。已有本机可用环境时直接处理照片。

首次部署请按[给 Agent 的部署指南](docs/agent-setup.md)检查本机环境。已有 ONNX 或完整环境时优先复用，通过 `setup.cmd --onnx --from "旧版目录"` 迁移，或设置 `PHOTO_LIGHT_ONNX_DIR`、`PHOTO_LIGHT_PYTHON`。首次使用原始权重时提供 DSINE 官方单文件入口，由脚本补齐 Apple 权重。安装必须以两套模型的小图推理通过为完成依据，然后验证一次出图和网页导出。出现失败时读取 `setup.log`、`setup-pip.log` 中的实际错误，按指南恢复。

从本 Skill 安装目录运行以下命令。用工作区内完整的原片文件，各图使用独立输出目录。

```powershell
.\run.cmd "D:\照片\人像.jpg" --out "D:\照片\补光结果" --preset cyan-soft --png
.\run.cmd "D:\照片\人像.jpg" --out "D:\照片\打光台" --preset cyan-soft --reuse-geometry "D:\照片\补光结果" --open
```

- 用户说“修好发我”，用 `--png`，核对 PNG 宽高与照片呈现方向。回复原尺寸成品文件。
- 用户说“我想挪灯”，使用网页模式。多张照片可依次传给同一命令，得到带选片器的网页。`--open` 在本机默认浏览器打开，或把总页卡片发给用户。转移时保留整个结果文件夹和 `native.js`。实际推理提供方、原片指纹、深度和法线尺寸记录在场景记录里。
- 用户要求不同灯具时按照片逐张处理。左上为原点，`--aim X Y` 是归一化目标位置。口语化回复只写哪张图、光落在哪里、点哪个文件查看。
- 用户明确要求“生成式参考图”“Delta 融合”或原有 16 位 sRGB 融合流程时，使用[旧版工作流](references/legacy-skill.md)。

| 直接出图预设 | 效果 |
| --- | --- |
| `pink` | 玫红正面直闪 |
| `cyan-hard` / `cyan-right` | 青色左 / 右侧硬光 |
| `cyan-soft` | 青色左侧大柔光箱 |
| `rear-strip` | 蓝紫右后条形轮廓灯 |
| `top-octa` | 金黄顶部八角柔光箱 |
| `pink-ring` | 玫红正面环形灯 |
| `dual` | 橙色主灯与蓝紫轮廓灯 |

网页提供 15 套预设，支持调方向、距离、灯面面积、颜色与亮度。正常交付使用原片像素网格，法线按原像素分块，深度默认长边上限 1536。
