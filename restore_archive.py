"""Archive validation extracted from the upstream GUI; no GUI dependencies."""
from restore_i18n import tr
import ntpath
import os
import stat
import shutil
import unicodedata
MAX_ARCHIVE_MEMBERS = 20_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 20 * 1024**3
ARCHIVE_FREE_SPACE_RESERVE_BYTES = 512 * 1024**2
WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}

def _path_is_within(path, parent):
    child_path = os.path.normcase(os.path.realpath(path))
    parent_path = os.path.normcase(os.path.realpath(parent))
    try:
        return os.path.commonpath([child_path, parent_path]) == parent_path
    except ValueError:
        return False

def _normalize_archive_member_path(member_name, temp_dir):
    if not isinstance(member_name, str) or not member_name or "\0" in member_name:
        raise ValueError(tr("压缩包包含无效文件名"))

    normalized = member_name.replace("\\", "/")
    while normalized.endswith("/"):
        normalized = normalized[:-1]
    if not normalized:
        raise ValueError(tr("压缩包包含空路径"))

    drive, _ = ntpath.splitdrive(normalized)
    if drive or normalized.startswith("/") or normalized.startswith("//"):
        raise ValueError(tr("压缩包包含绝对路径: {}", member_name))

    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(tr("压缩包包含不安全路径: {}", member_name))

    for part in parts:
        has_win32_invalid_character = any(
            ord(character) < 32 or character in '<>:"|?*'
            for character in part
        )
        if has_win32_invalid_character or part.endswith((" ", ".")):
            raise ValueError(tr("压缩包包含 Windows 不安全文件名: {}", member_name))
        reserved_key = part.rstrip(" .").split(".", 1)[0].upper()
        if reserved_key in WINDOWS_RESERVED_NAMES:
            raise ValueError(tr("压缩包包含 Windows 保留文件名: {}", member_name))

    target_path = os.path.join(temp_dir, *parts)
    if not _path_is_within(target_path, temp_dir):
        raise ValueError(tr("压缩包成员路径越过临时目录: {}", member_name))

    return unicodedata.normalize("NFC", "/".join(parts)).casefold()

def _validate_archive_members(members, temp_dir):
    if len(members) > MAX_ARCHIVE_MEMBERS:
        raise ValueError(tr("压缩包文件数量超过限制: {} > {}", len(members), MAX_ARCHIVE_MEMBERS))

    if any(is_link for _, _, _, is_link in members):
        raise ValueError(tr("压缩包包含符号链接、目录联接或特殊文件，已拒绝解压"))

    seen_paths = set()
    for member_name, _, _, _ in members:
        normalized_key = _normalize_archive_member_path(member_name, temp_dir)
        if normalized_key in seen_paths:
            raise ValueError(tr("压缩包成员路径规范化后冲突: {}", member_name))
        seen_paths.add(normalized_key)

    total_size = sum(
        max(0, int(size or 0))
        for _, is_dir, size, _ in members
        if not is_dir
    )
    if total_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise ValueError(
            tr("压缩包解压后总大小超过限制: {} > {} bytes", total_size, MAX_ARCHIVE_UNCOMPRESSED_BYTES)
        )

    free_space = shutil.disk_usage(temp_dir).free
    if total_size + ARCHIVE_FREE_SPACE_RESERVE_BYTES > free_space:
        raise ValueError(
            tr("临时目录剩余空间不足以安全解压压缩包: 需要 {} bytes，可用 {} bytes", total_size + ARCHIVE_FREE_SPACE_RESERVE_BYTES, free_space)
        )

def _validate_extracted_tree(temp_dir):
    extraction_root = os.path.realpath(temp_dir)
    for current_root, directories, filenames in os.walk(extraction_root, followlinks=False):
        for name in directories + filenames:
            extracted_path = os.path.join(current_root, name)
            file_attributes = getattr(os.lstat(extracted_path), "st_file_attributes", 0)
            is_reparse_point = bool(
                file_attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
            if os.path.islink(extracted_path) or is_reparse_point:
                raise ValueError(tr("压缩包解压结果包含链接或目录联接，已拒绝处理"))
            if not _path_is_within(extracted_path, extraction_root):
                raise ValueError(tr("压缩包解压结果越过临时目录边界，已拒绝处理"))
