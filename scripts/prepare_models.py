import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def prepare(record,root,checkpoint):
    target=root/record["path"]
    if target.is_file() and digest(target)==record["sha256"]:
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as temp:
        partial=Path(temp.name)
    try:
        if record["path"]=="weights/dsine.pt":
            shutil.copyfile(checkpoint,partial)
        else:
            request=Request(record["url"],headers={"User-Agent":"flash-photo-skill"})
            with urlopen(request,timeout=120) as response,partial.open("wb") as output:
                shutil.copyfileobj(response,output,1024*1024)
        if digest(partial)!=record["sha256"]:
            raise ValueError("SHA-256 mismatch: "+record["path"])
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    args=parser.parse_args()
    records=json.loads(Path(__file__).with_name("model-sources.json").read_text(encoding="utf8"))
    expected=next(r["sha256"] for r in records if r["path"]=="weights/dsine.pt")
    if not args.checkpoint.is_file() or digest(args.checkpoint)!=expected:
        parser.error("请提供 DSINE 官方 exp001_cvpr2024/dsine.pt 原权重。")
    root=Path(os.environ.get("PHOTO_LIGHT_HOME",Path.home()/".cache"/"flash-photo-research"))
    for record in records:
        prepare(record,root,args.checkpoint)
    print("两套研究模型的文件已核验。",root)
