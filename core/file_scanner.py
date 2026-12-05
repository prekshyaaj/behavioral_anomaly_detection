from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

SUSPICIOUS_EXTENSIONS = {
    ".exe",
    ".bat",
    ".cmd",
    ".scr",
    ".zip",
    ".rar",
    ".7z",
    ".js",
    ".vbs",
    ".ps1",
    ".dll",
}


@dataclass
class FileEvent:
    file_path: str
    folder: str
    file_name: str
    extension: str
    file_size: int
    created_time: datetime
    modified_time: datetime
    accessed_time: datetime
    hour_of_activity: int
    day_of_week: int
    file_type: str
    suspicious_file_type: int


def _infer_file_type(extension: str) -> str:
    ext = extension.lower()
    if ext in {".pdf", ".doc", ".docx", ".txt", ".rtf"}:
        return "document"
    if ext in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}:
        return "image"
    if ext in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        return "video"
    if ext in {".mp3", ".wav", ".flac", ".aac"}:
        return "audio"
    if ext in {".csv", ".xlsx", ".xls", ".json"}:
        return "data"
    if ext in {".py", ".js", ".java", ".cpp", ".c", ".go", ".rs", ".ts"}:
        return "code"
    if ext in {".zip", ".rar", ".7z", ".tar", ".gz"}:
        return "archive"
    if not ext:
        return "unknown"
    return "other"


def iter_files(base_paths: Iterable[Path]) -> list[FileEvent]:
    events: list[FileEvent] = []
    for base_path in base_paths:
        if not base_path.exists() or not base_path.is_dir():
            continue

        for file_path in base_path.rglob("*"):
            if not file_path.is_file():
                continue
            try:
                stat = file_path.stat()
            except OSError:
                continue

            extension = file_path.suffix.lower()
            accessed_time = datetime.fromtimestamp(stat.st_atime)
            events.append(
                FileEvent(
                    file_path=str(file_path),
                    folder=file_path.parent.name,
                    file_name=file_path.name,
                    extension=extension,
                    file_size=int(stat.st_size),
                    created_time=datetime.fromtimestamp(stat.st_ctime),
                    modified_time=datetime.fromtimestamp(stat.st_mtime),
                    accessed_time=accessed_time,
                    hour_of_activity=accessed_time.hour,
                    day_of_week=accessed_time.weekday(),
                    file_type=_infer_file_type(extension),
                    suspicious_file_type=int(extension in SUSPICIOUS_EXTENSIONS),
                )
            )
    return events


def default_scan_paths() -> list[Path]:
    home = Path.home()
    return [home / "Documents", home / "Downloads"]
