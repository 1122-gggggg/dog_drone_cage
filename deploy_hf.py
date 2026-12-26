#!/usr/bin/env python3
"""Publish the viewer as a static Hugging Face Space: the page and its data, no server needed.

Usage: HF_TOKEN=... python deploy_hf.py USER/NAME    (needs stream_viewer/ and huggingface_hub)
Creates a public Space, or updates it; everyone with the address can see the videos and download
the files.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from stream_viewer import ROUTES

CARD = """---
title: 箱網雙相機串流定位
sdk: static
app_file: index.html
---
箱網養殖的空拍機＋機器狗定位、水花偵測與投料判斷。程式：https://github.com/1122-gggggg/dog_drone_cage
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space", help="USER/NAME")
    args = parser.parse_args()
    api = HfApi()
    with tempfile.TemporaryDirectory() as folder:
        # the page asks for its data at these paths
        for route, (path, _) in ROUTES.items():
            shutil.copy(path, Path(folder) / ("index.html" if route == "/" else route[1:]))
        (Path(folder) / "README.md").write_text(CARD)
        api.create_repo(args.space, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(repo_id=args.space, repo_type="space", folder_path=folder, commit_message="Update viewer",
                          delete_patterns=["*.ply", "*.json", "*.gz"])  # data files no longer used
    print(f"https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
