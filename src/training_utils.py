import os
import re
import shutil
from typing import Optional

CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")


def remove_path(path: str) -> None:
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
        return
    if os.path.isdir(path):
        shutil.rmtree(path)


def copy_checkpoint_tree(source_dir: str, target_dir: str) -> None:
    tmp_dir = f"{target_dir}.tmp"
    remove_path(tmp_dir)
    shutil.copytree(source_dir, tmp_dir, symlinks=True)
    remove_path(target_dir)
    os.rename(tmp_dir, target_dir)


def refresh_checkpoint_alias(alias_path: str, target_dir: str) -> None:
    parent_dir = os.path.dirname(alias_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    remove_path(alias_path)
    os.symlink(os.path.abspath(target_dir), alias_path)


def find_last_checkpoint(output_dir: str) -> Optional[str]:
    if not os.path.isdir(output_dir):
        return None

    latest_step = -1
    latest_path = None
    for entry in os.listdir(output_dir):
        entry_path = os.path.join(output_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        match = CHECKPOINT_PATTERN.fullmatch(entry)
        if match is None:
            continue
        step = int(match.group(1))
        if step > latest_step:
            latest_step = step
            latest_path = entry_path
    return latest_path


def resolve_resume_checkpoint(output_dir: str) -> Optional[str]:
    # Prefer the highest-numbered checkpoint for DeepSpeed compatibility.
    numbered = find_last_checkpoint(output_dir)
    if numbered is not None:
        return numbered
    # Fall back to checkpoint-latest (kept by CheckpointAliasCallback after
    # numbered checkpoints are cleaned up).
    latest = os.path.join(output_dir, "checkpoint-latest")
    if os.path.isdir(latest):
        return latest
    return None
