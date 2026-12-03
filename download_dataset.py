import argparse
import os
import sys
import tarfile
import time
import urllib.request


def download_resumable_tar(url: str, dest_tar: str, max_retries: int = 30) -> None:
    part_file = dest_tar + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dest_tar)), exist_ok=True)

    head_req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        total_size = int(resp.headers.get("Content-Length", 0))

    print(f"Target URL: {url}")
    print(f"Total size: {total_size / (1024 ** 3):.2f} GB ({total_size:,} bytes)")

    retries = 0
    chunk_size = 4 * 1024 * 1024

    while retries < max_retries:
        downloaded = os.path.getsize(part_file) if os.path.exists(part_file) else 0

        if downloaded >= total_size > 0:
            print("Download completed! Verifying file integrity...")
            break

        print(
            f"Resuming download from byte {downloaded:,} / {total_size:,} "
            f"({(downloaded / total_size * 100) if total_size else 0:.1f}%)..."
        )
        req = urllib.request.Request(url)
        req.headers["Range"] = f"bytes={downloaded}-"

        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                with open(part_file, "ab" if downloaded > 0 else "wb") as f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size and downloaded % (50 * 1024 * 1024) < chunk_size:
                            pct = downloaded / total_size * 100
                            print(
                                f"Progress: {downloaded / (1024 ** 3):.2f} / "
                                f"{total_size / (1024 ** 3):.2f} GB ({pct:.1f}%)"
                            )

            if downloaded >= total_size:
                break
        except Exception as exc:
            retries += 1
            print(f"[Warning] Network interrupted ({exc}). Retry {retries}/{max_retries} in 5s...")
            time.sleep(5)

    if os.path.exists(dest_tar):
        os.remove(dest_tar)
    os.rename(part_file, dest_tar)
    print(f"Saved complete archive to {dest_tar}!")


def extract_tar(tar_path: str, extract_to: str) -> None:
    print(f"Extracting {tar_path} into {extract_to}...")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=extract_to)
    print("Extraction completed successfully!")


def download_msd_task(task_name: str, data_dir: str = "./data") -> str:
    dest_tar = os.path.join(data_dir, f"{task_name}.tar")
    target_dir = os.path.join(data_dir, task_name)
    url = f"https://msd-for-monai.s3-us-west-2.amazonaws.com/{task_name}.tar"

    if os.path.exists(target_dir):
        print(f"Dataset already exists at {target_dir}")
        return target_dir

    if not os.path.exists(dest_tar):
        download_resumable_tar(url, dest_tar)

    extract_tar(dest_tar, data_dir)
    return target_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and extract Medical Segmentation Decathlon (MSD) tasks."
    )
    parser.add_argument(
        "task_pos",
        nargs="?",
        default=None,
        help="Optional positional MSD task name (e.g., Task09_Spleen, Task07_Pancreas, Task01_BrainTumour).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Task09_Spleen",
        help="MSD task name to download (default: Task09_Spleen).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Destination root directory for extracted datasets.",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    task_name = args.task_pos if args.task_pos is not None else args.task
    download_msd_task(task_name, os.path.abspath(args.data_dir))
