#!/usr/bin/env python3
"""
download_king_8xh100.py — Automatically fetch and download the current live king model from Hugging Face.
"""

import os
import sys
import json

ROOT = "/root/OpenRobot"
sys.path.insert(0, os.path.join(ROOT, "openrobot-local-tester"))

try:
    from king_sync import download_king_model, fetch_live_king
    HAS_DEPS = True
except ImportError as e:
    HAS_DEPS = False
    IMPORT_ERROR = e

def main():
    if not HAS_DEPS:
        print(f"❌ Error: Missing dependencies: {IMPORT_ERROR}")
        print("Please ensure you are running this with the correct python environment.")
        sys.exit(1)

    print("=" * 60)
    print("👑 AUTOMATIC CURRENT KING DOWNLOAD FOR 8x H100")
    print("=" * 60)

    print("\nStep 1: Fetching current live king metadata from API...")
    try:
        king_meta = fetch_live_king()
        print(f"   -> King HF Repo:  {king_meta.get('hf_repo')}")
        print(f"   -> King Revision: {king_meta.get('revision')}")
        print(f"   -> King Score:    {king_meta.get('official_score')}")
        print(f"   -> Local Path:    {king_meta.get('local_dir')}")
        
        print("\nStep 2: Downloading current king weights from Hugging Face...")
        # download_king_model handles the full HF download and places it in cache/pi05_king_current
        king_info = download_king_model(king_meta)
        
        if king_info.get('local_ready'):
            print("\n🎉 SUCCESS: Current King model downloaded and ready!")
            print(f"   -> Location: {king_info.get('local_dir')}")
        else:
            print("\n❌ Error: Download completed but local verification failed.")
            
    except Exception as e:
        print(f"\n❌ Error during download: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
