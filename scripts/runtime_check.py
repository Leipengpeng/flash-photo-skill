import argparse
import gc
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MODEL_NAMES = ("depth-pro-2-s.onnx", "dsine.onnx")


def model_directory():
    return Path(os.environ.get("PHOTO_LIGHT_ONNX_DIR", ROOT / "geometry-runtime" / "models"))


def check(onnx_only=False, smoke=False, libraries_only=False):
    folder = model_directory()
    use_onnx = onnx_only or bool(os.environ.get("PHOTO_LIGHT_ONNX_DIR")) or any((folder / name).exists() for name in MODEL_NAMES)
    if use_onnx and not libraries_only:
        missing = [name for name in MODEL_NAMES if not (folder / name).is_file()]
        if missing:
            raise RuntimeError("缺少 ONNX 模型 " + ", ".join(missing) + "。请放入 " + str(folder) + "，或用 setup.cmd --onnx --from 旧版目录迁移。")
    elif not use_onnx and not libraries_only:
        cache = Path(os.environ.get("PHOTO_LIGHT_HOME", Path.home() / ".cache" / "flash-photo-research"))
        required = ("weights/dsine.pt", "weights/model.safetensors", "weights/config.json", "upstream/depth/src/depth_pro_2/model.py", "upstream/dsine/models/dsine/v02.py")
        missing = [name for name in required if not (cache / name).is_file()]
        if missing:
            raise RuntimeError("模型尚未准备好。请运行 setup.cmd --onnx，或 setup.cmd \"原始 dsine.pt 路径\"。缓存位置 " + str(cache))
    import numpy as np
    from PIL import Image, ImageCms
    sample = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 80, 40)).save(sample, format="PNG")
    sample.seek(0)
    with Image.open(sample) as image:
        image.load()
        if image.getpixel((0, 0)) != (120, 80, 40):
            raise RuntimeError("Pillow PNG 读写校验失败。")
    ImageCms.createProfile("sRGB")
    if use_onnx:
        import onnxruntime
    else:
        import torch
        import timm
        import geffnet
        import safetensors
        import huggingface_hub
        import av
        import pillow_heif
    if smoke:
        from research_models import network
        for name in ("depth-pro-2-s", "dsine"):
            print("校验模型并执行小图推理 " + name, flush=True)
            session = network(name, 2)
            inputs = {"image": np.ones((1, 3, 128, 128), dtype=np.float32)}
            if name == "dsine":
                inputs["intrinsics"] = np.array([[[110, 0, 63.5], [0, 110, 63.5], [0, 0, 1]]], dtype=np.float32)
            result = session.run(None, inputs)[0]
            expected = (1, 3 if name == "dsine" else 1, 128, 128)
            if result.shape != expected or not np.isfinite(result).all():
                raise RuntimeError(name + " 输出尺寸或数值异常。")
            if name == "depth-pro-2-s" and not np.any(result > 0):
                raise RuntimeError("深度模型未返回正值。")
            if name == "dsine" and np.min(np.linalg.norm(result, axis=1)) < .5:
                raise RuntimeError("法线模型未返回有效方向。")
            del session, result
            gc.collect()
    return "ONNX Runtime CPU" if use_onnx else "Upstream PyTorch CPU"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dependencies", action="store_true")
    parser.add_argument("--libraries", action="store_true")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        backend = check(args.onnx, args.smoke, args.libraries)
        print("环境可用 " + sys.executable + " (" + backend + ")", flush=True)
    except Exception as error:
        print("环境检查失败 " + sys.executable + "\n" + str(error) + "\n请重跑 setup.cmd 修复依赖，或设置 PHOTO_LIGHT_PYTHON 指向已有可用环境。", flush=True)
        sys.exit(2)
