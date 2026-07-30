"""
CULane downloader — uses hardcoded Google Drive file IDs.
Run: python data/scripts/download_culane.py
"""
import os, subprocess, sys
import gdown

OUT_DIR = "/Users/suhasvenkat/Projects/Lane_detection/data/CULane"

# All CULane files with individual Drive IDs.
# Already-extracted directories are skipped automatically.
FILES = [
    ("list.tar.gz",               "18alVEPAMBA9Hpr3RDAAchqSj5IxZNRKd"),
    ("laneseg_label_w16.tar.gz",  "1MlL1oSiRu6ZRU-62E39OZ7izljagPycH"),
    ("annotations_new.tar.gz",    "1QbB1TOk9Fy6Sk0CoOsR3V8R56_eG6Xnu"),
    ("driver_37_30frame.tar.gz",  "1Z6a463FQ3pfP54HMwF3QS5h9p2Ch3An7"),
    ("driver_23_30frame.tar.gz",  "14Gi1AXbgkqvSysuoLyq1CsjFSypvoLVL"),
    ("driver_161_90frame.tar.gz", "1AQjQZwOAkeBTSG_1I9fYn8KBcxBBbYyk"),
    ("driver_182_30frame.tar.gz", "1PH7UdmtZOK3Qi3SBqtYOkWSH2dpbfmkL"),
    ("driver_100_30frame.tar.gz", "1LTdUXzUWcnHuEEAiMoG42oAGuJggPQs8"),
    ("driver_193_90frame.tar.gz", "1daWl7XVzH06GwcZtF4WD8Xpvci5SZiUV"),
]

KEEP_TAR = {"annotations_new.tar.gz"}  # keep as-is, no extraction needed

os.makedirs(OUT_DIR, exist_ok=True)

def free_gb():
    st = os.statvfs(OUT_DIR)
    return st.f_bavail * st.f_frsize / 1e9

for fname, fid in FILES:
    tar_path  = os.path.join(OUT_DIR, fname)
    dir_path  = os.path.join(OUT_DIR, fname.replace(".tar.gz", ""))

    # Skip if already extracted
    if os.path.isdir(dir_path):
        print(f"[skip]     {fname}  (already extracted)")
        # Clean up leftover tar to free space
        if os.path.exists(tar_path) and fname not in KEEP_TAR:
            os.remove(tar_path)
            print(f"           Removed leftover tar → freed space")
        continue

    # Skip annotations — keep as tar, no dir expected
    if fname in KEEP_TAR and os.path.exists(tar_path):
        print(f"[skip]     {fname}  (already downloaded)")
        continue

    # Download
    if not os.path.exists(tar_path):
        print(f"\n[download] {fname}  ({free_gb():.1f} GB free)")
        url = f"https://drive.google.com/uc?id={fid}"
        gdown.download(url, tar_path, quiet=False, fuzzy=True)

    # Extract (unless in KEEP_TAR)
    if fname not in KEEP_TAR:
        print(f"[extract]  {fname} ...")
        subprocess.run(["tar", "-xzf", tar_path, "-C", OUT_DIR], check=True)
        os.remove(tar_path)
        print(f"           Done  ({free_gb():.1f} GB free)")

print("\nAll done.")
print("CULane contents:", sorted(os.listdir(OUT_DIR)))
