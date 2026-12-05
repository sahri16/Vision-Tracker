
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

REPO_ID = "Morrison1025/MOT17"

SEQUENCE = "MOT17-02-FRCNN"
REMOTE_PATH = f"ablation/{SEQUENCE}"

MAX_FRAMES = 100

# Local dataset folder
ROOT = Path("datasets/MOT17/ablation") / SEQUENCE

IMAGE_DIR = ROOT / "img1"
GT_DIR = ROOT / "gt"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
GT_DIR.mkdir(parents=True, exist_ok=True)

# Download matching ground truth
print("Downloading ground truth...")

gt_file = hf_hub_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    filename=f"{REMOTE_PATH}/gt/gt.txt"
)

shutil.copy2(gt_file, GT_DIR / "gt.txt")

print("Ground truth downloaded successfully")

# Download first 100 images
for i in range(1, MAX_FRAMES + 1):

    filename = f"{i:06d}.jpg"
    destination = IMAGE_DIR / filename

    if destination.exists():
        print(f"Already downloaded: {filename}")
        continue

    image_file = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=f"{REMOTE_PATH}/img1/{filename}"
    )

    shutil.copy2(image_file, destination)

    print(f"Downloaded {i}/{MAX_FRAMES}: {filename}")

print("\nDataset download completed!")
print("Total images:", len(list(IMAGE_DIR.glob("*.jpg"))))
print("Dataset location:", ROOT.resolve())
