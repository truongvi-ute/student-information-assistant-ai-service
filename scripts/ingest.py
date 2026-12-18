import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

# Đảm bảo in tiếng Việt có dấu không bị lỗi charmap cp1252 trên Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")

# Thêm thư mục gốc dự án vào PYTHONPATH
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.core.config import settings  # noqa: E402
from app.core.logging import logger  # noqa: E402
from app.services.ingestion.pipeline import ingestion_pipeline  # noqa: E402


def load_manifest_metadata(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Đọc file manifest.json thành ánh xạ đường dẫn/tên tệp -> metadata (title, description, folder)."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Manifest phải là một mảng JSON các đối tượng tài liệu.")

    metadata_by_file: dict[str, dict[str, Any]] = {}
    basename_counts: dict[str, int] = {}
    basename_candidates: dict[str, dict[str, Any]] = {}

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_path = str(entry.get("path") or "").strip().replace("\\", "/").lstrip("./")
        if not raw_path:
            continue

        meta: dict[str, Any] = {}
        for field in ("title", "description", "folder"):
            val = entry.get(field)
            if isinstance(val, str) and val.strip():
                meta[field] = val.strip()

        if not meta:
            continue

        metadata_by_file[raw_path] = meta
        basename = Path(raw_path).name
        basename_counts[basename] = basename_counts.get(basename, 0) + 1
        basename_candidates[basename] = meta

    for basename, count in basename_counts.items():
        if count == 1 and basename not in metadata_by_file:
            metadata_by_file[basename] = basename_candidates[basename]

    return metadata_by_file


def main() -> None:
    parser = argparse.ArgumentParser(description="SIA Ingestion CLI - Nạp tài liệu vào Qdrant")
    parser.add_argument(
        "--path",
        type=str,
        default="./data",
        help="Đường dẫn file hoặc thư mục tài liệu cần nạp (mặc định: ./data)",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Đường dẫn tới file manifest.json chứa title và description cho từng tài liệu",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Xoá và tạo mới lại collection trước khi nạp",
    )
    args = parser.parse_args()

    target_path = Path(args.path)
    if not target_path.exists():
        logger.error("Đường dẫn không tồn tại: %s", target_path)
        sys.exit(1)

    metadata_by_file: dict[str, dict[str, Any]] | None = None
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.exists():
            logger.error("File manifest không tồn tại: %s", manifest_path)
            sys.exit(1)
        metadata_by_file = load_manifest_metadata(manifest_path)

    print("=" * 60)
    print(f"BẮT ĐẦU NẠP TÀI LIỆU VÀO QDRANT ({settings.QDRANT_COLLECTION})")
    print(f"Đường dẫn: {target_path.resolve()}")
    if args.manifest:
        print(f"Manifest:  {Path(args.manifest).resolve()}")
    print(f"Tạo lại collection: {args.recreate}")
    print("=" * 60)

    try:
        result = ingestion_pipeline.ingest_path(
            target_path,
            recreate_collection=args.recreate,
            metadata_by_file=metadata_by_file,
        )
        print("\n--- KẾT QUẢ INGESTION ---")
        print(f"Trạng thái:          {result.status}")
        print(f"Tổng số chunks nạp: {result.successful_chunks}/{result.total_chunks}")
        if result.failed_files:
            print(f"Các file gặp lỗi:   {', '.join(result.failed_files)}")
        print("Hoàn tất!")
    except Exception as e:
        logger.error("Quá trình nạp thất bại: %s", str(e), exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
