import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_models import copy_verified, digest, file_lock, import_locations
from runtime_check import ROOT, MODEL_NAMES, model_directory

SCRIPT = Path(__file__).resolve().parent
LOG = ROOT / "setup.log"


def say(message):
    text = str(message)
    print(text, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(datetime.now().isoformat(timespec="seconds") + " " + text + "\n")


def run_logged(command, timeout=1200, env=None):
    say("执行 " + subprocess.list2cmdline([str(value) for value in command]))
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    lines = queue.Queue()
    def read_output():
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = time.monotonic()
    heartbeat = started
    finished = False
    while not finished:
        if time.monotonic() - started > timeout:
            say("此阶段已达到总时限，终止本次子进程。检查 setup.log、setup-pip.log 后重试。")
            subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"), "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            process.wait()
            reader.join(timeout=3)
            process.stdout.close()
            return 124
        try:
            line = lines.get(timeout=1)
            if line is None:
                finished = True
            else:
                say(line)
        except queue.Empty:
            pass
        if time.monotonic() - heartbeat >= 10:
            say(f"  此阶段仍在运行，已用 {int(time.monotonic() - started)} 秒。")
            heartbeat = time.monotonic()
    code = process.wait()
    reader.join(timeout=3)
    process.stdout.close()
    return code


def healthy(python, onnx):
    if not Path(python).is_file():
        return False
    command = [str(python), "-B", "-X", "utf8", str(SCRIPT / "runtime_check.py"), "--libraries"]
    if onnx:
        command.append("--onnx")
    try:
        reply = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
        if reply.returncode:
            say(reply.stdout.strip() or reply.stderr.strip())
        return reply.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as error:
        say("环境探测失败 " + str(error))
        return False


def onnx_files(args):
    destination = model_directory()
    specs = json.loads((SCRIPT / "onnx-models.json").read_text(encoding="utf-8"))
    sources = {}
    for name in MODEL_NAMES:
        candidates = [destination / name]
        if args.source:
            candidates.extend([args.source / name, args.source / "models" / name, args.source / "geometry-runtime/models" / name, args.source / "flash-photo-skill/geometry-runtime/models" / name])
        sources[name] = next((p for p in candidates if p.is_file() and p.stat().st_size == specs[name]["bytes"] and digest(p) == specs[name]["sha256"]), None)
        if sources[name] is None:
            raise RuntimeError("缺少或损坏的模型 " + name + "。目标目录 " + str(destination) + "\n用 --from 指定旧 Skill 或旧 models 目录，或设置 PHOTO_LIGHT_ONNX_DIR。")
    for name, source in sources.items():
        copy_verified(source, destination / name, specs[name]["sha256"])
        say("ONNX 文件校验通过 " + name)


def install(python, requirements, args, packages=None, cpu_torch=False, repair=False):
    pip = [str(python), "-u", "-X", "utf8", "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-cache-dir", "--progress-bar", "off", "--log", str(ROOT / "setup-pip.log"), "--timeout", "30", "--retries", "2", "--only-binary", ":all:"]
    if repair:
        pip.append("--force-reinstall")
    targets = list(packages) if packages else ["-r", str(requirements)]
    wheels = args.wheels or ROOT / "wheels"
    if wheels.is_dir():
        say("优先从本地 wheels 安装 " + str(wheels))
        code = run_logged(pip + ["--no-index", "--find-links", str(wheels)] + targets, args.timeout)
        if code == 0:
            return
        if args.offline or code == 124:
            raise RuntimeError("本地 wheels 安装未完成。检查 wheel 版本与 setup-pip.log。")
        say("本地 wheels 不完整，继续从已配置的包索引下载。")
    elif args.offline:
        raise RuntimeError("离线模式需要可用环境或完整 wheels。请使用已有完整包，或通过 --wheels 指定目录。")
    if cpu_torch:
        pip += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if run_logged(pip + targets, args.timeout):
        raise RuntimeError("pip 安装失败。详细输出见 setup.log 和 setup-pip.log。修正网络或 wheel 来源后重跑同一条命令。")


def setup(args):
    if sys.version_info[:2] != (3, 13) or struct.calcsize("P") != 8:
        raise RuntimeError("需要 Python 3.13 x64，当前为 " + sys.version + "。用 where python 检查。")
    say("[1/4] 检查 Python、模型来源和已有环境")
    say(sys.executable)
    if args.onnx:
        onnx_files(args)
    elif not args.checkpoint and not args.source:
        raise RuntimeError("请提供原始 dsine.pt 路径，或使用 --from 指定完整原始模型缓存。")
    else:
        records = json.loads((SCRIPT / "model-sources.json").read_text(encoding="utf-8"))
        record = next(r for r in records if r["path"] == "weights/dsine.pt")
        candidates = ([args.checkpoint] if args.checkpoint else []) + import_locations(args.source, record["path"])
        if args.checkpoint and (not args.checkpoint.is_file() or digest(args.checkpoint) != record["sha256"]):
            raise RuntimeError("DSINE 原始权重 SHA-256 不符，请下载 exp001_cvpr2024/dsine.pt。")
        cache = Path(os.environ.get("PHOTO_LIGHT_HOME", Path.home() / ".cache/flash-photo-research"))
        candidates.append(cache / record["path"])
        if not any(p.is_file() and digest(p) == record["sha256"] for p in candidates):
            raise RuntimeError("未找到正确的 DSINE 原始权重。下载入口见 docs/agent-setup.md。")
        if os.environ.get("PHOTO_LIGHT_ONNX_DIR") or any((model_directory() / name).exists() for name in MODEL_NAMES):
            raise RuntimeError("此目录当前选择 ONNX。原始权重安装请在独立解压的核心版目录中进行，并清除 PHOTO_LIGHT_ONNX_DIR。")
    portable = ROOT / "geometry-runtime/python.exe"
    virtual = ROOT / ".venv/Scripts/python.exe"
    candidates = [Path(os.environ["PHOTO_LIGHT_PYTHON"])] if os.environ.get("PHOTO_LIGHT_PYTHON") else []
    candidates += [virtual, portable]
    python = next((p for p in candidates if healthy(p, args.onnx)), None)
    if python and not args.repair:
        say("[2/4] 复用已有可用环境 " + str(python))
    else:
        say("[2/4] 创建或修复 Skill 专用环境")
        free = shutil.disk_usage(ROOT).free
        say(f"安装盘剩余 {free / 2**30:.1f} GiB。ONNX 环境约需 0.2 GiB；原始权重环境需额外数 GiB。")
        if free < 200 * 1024**2:
            raise RuntimeError("安装盘空间不足，请先腾出至少 200 MiB 安装环境。")
        executable_ok = False
        if virtual.is_file():
            try:
                check = subprocess.run([str(virtual), "-c", "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                executable_ok = check.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                pass
        if not executable_ok:
            old = ROOT / ".venv"
            if old.exists():
                if old.is_symlink() or old.resolve().parent != ROOT.resolve():
                    raise RuntimeError("请为 .venv 选择本 Skill 目录内的普通文件夹。")
                backup = ROOT / (".venv.incomplete-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
                old.rename(backup)
                say("原环境已保留到 " + str(backup))
            base = getattr(sys, "_base_executable", sys.executable)
            if run_logged([base, "-u", "-m", "venv", str(old)], args.timeout):
                raise RuntimeError("创建 venv 失败。请使用 PATH 中的完整 Python 3.13 x64，或用完整包运行 ONNX。")
        python = virtual
        pip_ok = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, timeout=30).returncode == 0
        if not pip_ok and run_logged([str(python), "-u", "-m", "ensurepip"], args.timeout):
            raise RuntimeError("恢复 pip 失败。详情见 setup.log。")
        install(python, SCRIPT / "requirements-studio.txt", args, repair=executable_ok)
        if not args.onnx:
            install(python, None, args, packages=["torch==2.11.0", "torchvision==0.26.0"], cpu_torch=True)
            install(python, SCRIPT / "requirements-models.txt", args)
    say("[3/4] 准备模型文件")
    if not args.onnx:
        command = [str(python), "-u", "-X", "utf8", str(SCRIPT / "prepare_models.py")]
        if args.checkpoint:
            command.append(str(args.checkpoint))
        if args.source:
            command += ["--from", str(args.source)]
        if args.offline:
            command.append("--offline")
        if run_logged(command, args.timeout):
            raise RuntimeError("原始模型准备失败，重跑安装可复用校验过的文件及下载断点。")
    say("[4/4] 检查依赖、PNG 读写及两套模型的小图推理")
    command = [str(python), "-u", "-X", "utf8", str(SCRIPT / "runtime_check.py"), "--smoke"]
    if args.onnx:
        command.append("--onnx")
    if run_logged(command, args.timeout):
        raise RuntimeError("模型验收未通过。请查看上方信息，安装尚未完成。")
    say("ONNX 模型已就绪（ONNX Runtime CPU），可以出图。" if args.onnx else "原始模型已就绪（Upstream PyTorch CPU），可以出图。")
    say("调用入口 run.cmd；部署和排错见 docs/agent-setup.md。")


def main():
    parser = argparse.ArgumentParser(description="配置闪光灯 Skill 并验证模型可运行。")
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--from", dest="source", type=Path)
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--timeout", type=int, default=1200, help="每个安装子进程的总时限，单位秒")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout 需要大于 0")
    with file_lock(ROOT / ".setup.lock"):
        say("开始配置闪光灯 Skill")
        setup(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        say("安装未完成 " + str(error))
        sys.exit(2)
