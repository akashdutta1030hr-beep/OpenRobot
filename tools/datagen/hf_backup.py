"""Back up the generated dataset + fine-tune recipe to a private HF dataset repo.

Runs in the lingbot venv. Token from HF_TOKEN env (never stored in files).

  python hf_backup.py --repo SniperMinion/Lingbot            # full backup:
    1) staging.tar (raw successful episodes — source of truth)
    2) recipe/ (OPTIMIZATION.md, king recipe, FT template, pins, patches)
    3) waits for finetune_corpus/.prep_done, then uploads the converted
       LeRobot dataset to lerobot/king_selfplay_v1/ + train_tasks.txt + MANIFEST.
"""

import argparse
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/root/OpenRobot")
STAGING = ROOT / "data/king_selfplay_v1/staging"
CORPUS = ROOT / "data/finetune_corpus"
TMP = ROOT / "tmp/hf_backup"


def api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def upload_staging(repo):
    TMP.mkdir(parents=True, exist_ok=True)
    tar = TMP / "staging.tar"
    if not tar.exists():
        print("[backup] tarring staging ...")
        subprocess.run(
            ["tar", "-cf", str(tar), "-C", str(STAGING.parent), "staging"],
            check=True,
        )
    print(f"[backup] uploading staging.tar ({tar.stat().st_size/1e9:.2f} GB)")
    api().upload_file(
        path_or_fileobj=str(tar), path_in_repo="staging.tar",
        repo_id=repo, repo_type="dataset",
        commit_message="raw self-play staging (successful king rollouts)",
    )
    print("[backup] staging.tar uploaded")


def upload_recipe(repo):
    a = api()
    a.upload_folder(
        folder_path=str(ROOT / "tools/finetune"), path_in_repo="recipe/finetune",
        repo_id=repo, repo_type="dataset", commit_message="finetune recipe",
    )
    a.upload_folder(
        folder_path=str(ROOT / "migration"), path_in_repo="recipe/migration",
        repo_id=repo, repo_type="dataset", commit_message="migration overlays",
    )
    for f in ["OPTIMIZATION.md"]:
        a.upload_file(
            path_or_fileobj=str(ROOT / f), path_in_repo=f"recipe/{f}",
            repo_id=repo, repo_type="dataset", commit_message=f,
        )
    for f in ["tools/datagen/collect_rollouts.py", "tools/datagen/convert_to_lerobot.py"]:
        a.upload_file(
            path_or_fileobj=str(ROOT / f),
            path_in_repo=f"recipe/{pathlib.Path(f).name}",
            repo_id=repo, repo_type="dataset", commit_message=f,
        )
    print("[backup] recipe uploaded")


def upload_converted(repo):
    marker = CORPUS / ".prep_done"
    while not marker.exists():
        print("[backup] waiting for .prep_done (conversion still running) ...")
        time.sleep(300)
    a = api()
    print("[backup] uploading converted LeRobot dataset ...")
    a.upload_folder(
        folder_path=str(CORPUS / "king_selfplay_v1"),
        path_in_repo="lerobot/king_selfplay_v1",
        repo_id=repo, repo_type="dataset",
        commit_message="converted LeRobot v3 self-play dataset",
    )
    for f in ["train_tasks.txt", "MANIFEST.md"]:
        p = CORPUS / f
        if p.exists():
            a.upload_file(path_or_fileobj=str(p), path_in_repo=f,
                          repo_id=repo, repo_type="dataset", commit_message=f)
    print("[backup] converted dataset uploaded — BACKUP COMPLETE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="SniperMinion/Lingbot")
    p.add_argument("--skip-staging", action="store_true")
    args = p.parse_args()
    if not args.skip_staging:
        upload_staging(args.repo)
    upload_recipe(args.repo)
    upload_converted(args.repo)


if __name__ == "__main__":
    main()
