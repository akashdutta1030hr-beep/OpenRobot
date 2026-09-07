#!/usr/bin/env python3
"""
download_models.py — Download edward56's challenger and current king checkpoints.
"""

import os
import sys
import json
from datetime import datetime, timezone

ROOT = "/root/OpenRobot"
sys.path.insert(0, os.path.join(ROOT, "openrobot-local-tester"))

from king_sync import download_hf_model, download_king_model, fetch_live_king

def main():
    print("=" * 60)
    print("📥 DOWNLOADING EDWARD56 CHALLENGER & CURRENT KING")
    print("=" * 60)

    # 1. Download current king
    print("\n👑 Step 1: Fetching live king metadata...")
    try:
        king_meta = fetch_live_king()
        print(f"   -> King Repo: {king_meta.get('hf_repo')}")
        print(f"   -> King Score: {king_meta.get('official_score')}")
        
        print("\n👑 Step 2: Downloading current king weights...")
        king_info = download_king_model(king_meta)
        print(f"   -> King downloaded successfully: {king_info.get('local_ready')}")
        print(f"   -> Path: {king_info.get('local_dir')}")
    except Exception as e:
        print(f"❌ Error downloading king: {e}")

    # 2. Download edward56 challenger
    print("\n⚔️ Step 3: Downloading edward56 challenger weights...")
    hf_repo = "edward56/pi05-sn80-CqAkpFWmxR1X"
    revision = "3c0e278c20cbb81bb490ba4425aeff34c020e99a"
    
    try:
        chall_info = download_hf_model(
            hf_repo=hf_repo,
            revision=revision,
            display_name="edward56-challenger",
            official_score=0.8311,
            role="peer"
        )
        print(f"   -> Challenger downloaded successfully: {chall_info.get('local_ready')}")
        print(f"   -> Path: {chall_info.get('local_dir')}")
    except Exception as e:
        print(f"❌ Error downloading edward56 challenger: {e}")

    print("\n" + "=" * 60)
    print("🎉 DOWNLOAD PROCESS COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
