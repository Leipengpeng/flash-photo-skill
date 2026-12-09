# 两个模型的非商用研究许可

| 模型 | 用途 | 许可范围与来源 |
| --- | --- | --- |
| Apple Depth Pro 2-S | 估算场景深度 | 模型及权重适用 Apple Machine Learning Research Model License Agreement，限非商业科学研究和学术开发。许可范围见 [Apple 原文](Apple-LICENSE_MODEL.txt)、[上游 LICENSE_MODEL](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) 和 [官方权重](https://huggingface.co/apple/DepthPro2-S)。 |
| DSINE，exp001_cvpr2024 | 估算表面法线 | Imperial College London 的 DSINE 许可仅授权许可约定的非商业、内部或学术研究用途，明确限制商业集成、产品研发、收费服务和转交。商业授权请联系 researchcontracts.engineering@imperial.ac.uk。见 [DSINE 许可原文](DSINE-LICENSE.txt)、[上游 LICENSE](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE) 和 [作者的权重下载说明](https://github.com/baegwangbin/DSINE#readme)。 |

使用完整打光流程需要同时满足项目和两款模型的许可。模型转为 ONNX 后仍受原许可约束。DSINE 许可第 2(f) 条另规定了研究成果发表时的来源标注及提供发表物副本的要求，第 2(a) 条规定了安装与访问范围。

研究引用：Gwangbin Bae、Andrew J. Davison，*Rethinking Inductive Biases for Surface Normal Estimation*，CVPR 2024。DSINE has been made available for use under licence from Imperial College London. 上游各组件的版权标注依各自文件。Apple 代码与模型的许可分别见[代码许可](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE)及上表模型许可。

本仓库分发项目自有程序、安装脚本与许可文本。两款模型的原始权重、ONNX 权重和上游模型实现由使用者自行从上游获取或使用其已有的获许可副本。
