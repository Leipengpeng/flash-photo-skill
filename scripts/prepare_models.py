import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def file_lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if path.stat().st_size == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("已有安装或下载进程正在使用 " + str(path.parent)) from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def copy_verified(source, target, expected):
    actual = digest(source)
    if actual != expected:
        raise ValueError("SHA-256 mismatch " + str(source) + "\n期望 " + expected + "\n实际 " + actual)
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        partial = Path(handle.name)
    try:
        shutil.copyfile(source, partial)
        if digest(partial) != expected:
            raise ValueError("复制后校验失败 " + str(target))
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def download(record, target, attempts=3, timeout=30):
    partial = target.with_name(target.name + ".part")
    url = record["url"]
    expected = record["sha256"]
    for attempt in range(1, attempts + 1):
        print(f"下载 {record['path']}，第 {attempt}/{attempts} 次\n来源 {url}", flush=True)
        try:
            if partial.is_file() and digest(partial) == expected:
                partial.replace(target)
                return
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "flash-photo-skill", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urlopen(Request(url, headers=headers), timeout=timeout) as response:
                status = response.status
                append = status == 206
                total = None
                if append:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or int(match[2]) < offset or int(match[2]) >= int(match[3]):
                        raise ValueError("服务器返回的续传范围不匹配。")
                    total = int(match[3])
                elif status == 200:
                    offset = 0
                    length = response.headers.get("Content-Length")
                    total = int(length) if length else None
                else:
                    raise ValueError("下载返回异常状态 " + str(status))
                done = offset
                reported = time.monotonic() - 10
                read_chunk = getattr(response, "read1", response.read)
                with partial.open("ab" if append else "wb") as output:
                    while True:
                        data = read_chunk(256 * 1024)
                        if not data:
                            break
                        output.write(data)
                        done += len(data)
                        if time.monotonic() - reported >= 5:
                            suffix = f" / {total / 1e6:.1f} MB ({done / total:.0%})" if total else " MB"
                            print(f"  {done / 1e6:.1f}{suffix}", flush=True)
                            reported = time.monotonic()
                if total is not None and done != total:
                    raise OSError(f"下载中断，已保存 {done}/{total} 字节，下次将续传。")
            actual = digest(partial)
            if actual != expected:
                raise ValueError("SHA-256 mismatch " + record["path"] + "\n期望 " + expected + "\n实际 " + actual + "\n来源 " + url)
            partial.replace(target)
            return
        except (OSError, ValueError) as error:
            print("下载失败 " + str(error), flush=True)
            if isinstance(error, ValueError) or isinstance(error, HTTPError) and error.code == 416:
                partial.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError("下载未完成 " + record["path"] + "。检查来源链接或使用 --from 导入文件后重试。") from error
            time.sleep(min(attempt, 2))


def import_locations(source, relative):
    if source is None:
        return []
    return [source / relative, source / "original-models" / relative, source / "flash-photo-skill" / "original-models" / relative]


def prepare(record, root, checkpoint=None, import_root=None, offline=False):
    target = root / record["path"]
    print("检查 " + record["path"], flush=True)
    if target.is_file() and digest(target) == record["sha256"]:
        print("  已有文件校验通过", flush=True)
        return
    candidates = import_locations(import_root, record["path"])
    if record["path"] == "weights/dsine.pt" and checkpoint is not None:
        candidates.insert(0, checkpoint)
    source = next((path for path in candidates if path.is_file()), None)
    if source:
        copy_verified(source, target, record["sha256"])
        print("  本地导入并校验通过", flush=True)
        return
    if record.get("download") == "manual" or record["path"] == "weights/dsine.pt":
        raise FileNotFoundError("请提供 DSINE 官方 exp001_cvpr2024/dsine.pt，来源 " + record.get("source_page", record.get("url", "")))
    if offline:
        raise FileNotFoundError("离线模式缺少 " + record["path"] + "，请通过 --from 指定完整模型缓存。")
    target.parent.mkdir(parents=True, exist_ok=True)
    download(record, target)
    print("  下载和 SHA-256 校验通过", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--from", dest="import_root", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    records = json.loads(Path(__file__).with_name("model-sources.json").read_text(encoding="utf8"))
    expected = next(record["sha256"] for record in records if record["path"] == "weights/dsine.pt")
    if args.checkpoint is not None and (not args.checkpoint.is_file() or digest(args.checkpoint) != expected):
        parser.error("请提供 DSINE 官方 exp001_cvpr2024/dsine.pt 原权重。")
    root = Path(os.environ.get("PHOTO_LIGHT_HOME", Path.home() / ".cache" / "flash-photo-research"))
    with file_lock(root / ".prepare.lock"):
        for record in records:
            prepare(record, root, args.checkpoint, args.import_root, args.offline)
    print("两套研究模型的文件已核验。", root, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("模型准备失败 " + str(error), flush=True)
        sys.exit(2)
