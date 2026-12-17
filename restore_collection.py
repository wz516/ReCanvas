"""Ordered comic inputs, bounded extraction, page jobs and verified CBZ export."""
from restore_i18n import tr
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import threading
import uuid
import zipfile
from PIL import Image
import config
from image_formats import is_supported_image
from restore_engine import load_image, save_png, MAX_PIXELS
from restore_archive import (_validate_archive_members, _validate_extracted_tree,
                             _path_is_within, ARCHIVE_FREE_SPACE_RESERVE_BYTES)

ARCHIVES = {".zip", ".cbz", ".rar", ".cbr", ".7z"}
UNSUPPORTED = {".pdf", ".gif", ".apng", ".avif", ".heic", ".jxl", ".psd", ".epub"}


def natural_key(path):
    return tuple(tuple((0, int(p)) if p.isdigit() else (1, p.casefold())
                       for p in re.split(r"(\d+)", part)) for part in Path(path).parts)


@dataclass
class Page:
    path: Path
    relative: str
    status: str = "待处理"
    error: str = ""
    summary: str = ""
    output: str = ""


@dataclass
class Collection:
    source: Path
    pages: list[Page]
    issues: list[str] = field(default_factory=list)
    temporary: object = None

    def close(self):
        if self.temporary:
            self.temporary.cleanup()
            self.temporary = None


def extract_archive(source, destination):
    source, destination = Path(source), Path(destination)
    ext = source.suffix.lower()
    if re.search(r"\.part\d+\.rar$", source.name, re.I):
        raise ValueError(tr("暂不支持分卷压缩包"))
    if ext in {".zip", ".cbz"}:
        if not zipfile.is_zipfile(source):
            raise ValueError(tr("扩展名与 ZIP/CBZ 实际格式不符"))
        with zipfile.ZipFile(source) as archive:
            with source.open("rb") as stream:
                stream.seek(max(0, source.stat().st_size-65557))
                tail = stream.read()
            # Locate the valid end record rather than accepting a signature in a comment.
            for offset in range(len(tail)-22, -1, -1):
                if tail[offset:offset+4] == b"PK\x05\x06" and offset+22+int.from_bytes(tail[offset+20:offset+22],"little") == len(tail):
                    disk, directory_disk, on_disk, total = struct.unpack_from("<4H",tail,offset+4)
                    if disk or directory_disk or on_disk != total:
                        raise ValueError(tr("暂不支持分卷 ZIP"))
                    break
            members = archive.infolist()
            if any(m.flag_bits & 1 for m in members):
                raise ValueError(tr("暂不支持加密压缩包"))
            _validate_archive_members([(m.filename, m.is_dir(), m.file_size,
                                       stat.S_ISLNK(m.external_attr >> 16)) for m in members], destination)
            archive.extractall(destination)
    elif ext == ".7z":
        import py7zr
        if not py7zr.is_7zfile(source):
            raise ValueError(tr("扩展名与 7Z 实际格式不符"))
        with py7zr.SevenZipFile(source) as archive:
            if archive.needs_password():
                raise ValueError(tr("暂不支持加密压缩包"))
            _validate_archive_members([(m.filename, m.is_directory, m.uncompressed,
                                       m.is_symlink or m.is_junction or m.is_socket)
                                      for m in archive.files], destination)
            archive.extractall(destination)
    elif ext in {".rar", ".cbr"}:
        import rarfile
        if not rarfile.is_rarfile(source):
            raise ValueError(tr("扩展名与 RAR/CBR 实际格式不符"))
        rarfile.SEVENZIP_TOOL = config.resource_path("tools/7zip/7z.exe")
        rarfile.tool_setup(force=True)
        with rarfile.RarFile(source) as archive:
            if archive.needs_password():
                raise ValueError(tr("暂不支持加密压缩包"))
            if len(archive.volumelist()) > 1 or any(m.flags & (rarfile.RAR_FILE_SPLIT_BEFORE | rarfile.RAR_FILE_SPLIT_AFTER) for m in archive.infolist()):
                raise ValueError(tr("暂不支持分卷压缩包"))
            _validate_archive_members([(m.filename, m.isdir(), m.file_size,
                                       m.is_symlink() or bool(getattr(m, "file_redir", None)))
                                      for m in archive.infolist()], destination)
            archive.extractall(destination)
    else:
        raise ValueError(tr("不支持的压缩格式"))
    _validate_extracted_tree(destination)


def scan_input(path):
    source = Path(path).resolve()
    temporary = None
    try:
        if source.is_file() and source.suffix.lower() in ARCHIVES:
            temporary = tempfile.TemporaryDirectory(prefix="lens-comic-")
            root = Path(temporary.name)
            extract_archive(source, root)
        elif source.is_dir():
            root = source
        elif source.is_file():
            root = source.parent
        else:
            raise ValueError(tr("输入不存在"))
        paths, issues = [], []
        if source.is_file() and temporary is None:
            paths = [source]
        else:
            for parent, directories, files in os.walk(root, followlinks=False):
                for name in list(directories):
                    item = Path(parent)/name
                    if item.is_symlink() or item.is_junction():
                        issues.append(tr("未读取链接目录：{}", item.relative_to(root)))
                        directories.remove(name)
                for name in files:
                    item = Path(parent)/name
                    if item.is_symlink() or not _path_is_within(item, root):
                        issues.append(tr("未读取链接文件：{}", item.relative_to(root)))
                    else:
                        paths.append(item)
        pages = []
        for item in sorted(paths, key=lambda p: (natural_key(p.relative_to(root)), str(p))):
            relative = item.relative_to(root).as_posix()
            if is_supported_image(item.name):
                page = Page(item, relative)
                try:
                    with Image.open(item) as image:
                        if getattr(image, "n_frames", 1) != 1:
                            raise ValueError(tr("暂不支持动画或多页图片"))
                        if image.width * image.height > MAX_PIXELS:
                            raise ValueError(tr("图片超过 1600 万像素"))
                except Exception as exc:
                    page.status, page.error = "失败", str(exc)
                pages.append(page)
            elif item.suffix.lower() in ARCHIVES | UNSUPPORTED or re.search(r"\.(r\d+|z\d+|\d{3})$", item.name, re.I):
                issues.append(tr("不支持或不展开：{}", relative))
            elif item.name not in {"ComicInfo.xml", ".DS_Store", "Thumbs.db"}:
                issues.append(tr("未处理文件：{}", relative))
        if not pages and not issues:
            issues.append(tr("输入中没有支持的图片"))
        return Collection(source, pages, issues, temporary)
    except BaseException:
        if temporary:
            temporary.cleanup()
        raise


def cbz_names(pages):
    children = {}
    for page in pages:
        parts = Path(page.relative).parts
        for i, part in enumerate(parts):
            children.setdefault(parts[:i], set()).add(part)
    ranks = {parent: {name: index+1 for index, name in enumerate(sorted(names, key=lambda n: (natural_key(n), n)))}
             for parent, names in children.items()}
    result = []
    for page in pages:
        parts = Path(page.relative).parts
        names = [f"{ranks[parts[:i]][part]:05d}_{part}" for i, part in enumerate(parts)]
        names[-1] += ".restored.png"
        result.append("/".join(names))
    return result


class BatchJob:
    def __init__(self, collection, settings, output_parent):
        parent = Path(output_parent).resolve()
        if collection.source.is_dir() and _path_is_within(parent, collection.source):
            raise ValueError(tr("输出目录不能位于输入文件夹内部"))
        if not parent.is_dir():
            raise ValueError(tr("请选择已存在的输出文件夹"))
        self.collection, self.settings = collection, settings
        name = collection.source.stem if collection.source.is_file() else collection.source.name
        self.directory = parent/f"{name}_{tr('修复')}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.directory.mkdir()
        self.images = self.directory/"images"
        self.images.mkdir()
        self.stop = threading.Event()
        self.cbz = None
        self.package_error = ""
        # Job state never changes the source collection or a previous job.
        self.pages = [Page(p.path, p.relative, p.status, p.error) for p in collection.pages]

    def report(self):
        content = {"source": str(self.collection.source), "settings": asdict(self.settings),
                   "issues": self.collection.issues, "package_error": self.package_error,
                   "cbz": str(self.cbz) if self.cbz else None,
                   "pages": [{**asdict(p), "status": tr(p.status), "path": str(p.path)} for p in self.pages]}
        temp = self.directory/"report.json.tmp"
        temp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.directory/"report.json")

    def run(self, engine, progress=lambda index, total, stage, fraction: None, cached=None, retry=False):
        self.stop.clear()
        self.package_error = ""
        for index, page in enumerate(self.pages):
            if self.stop.is_set():
                break
            if page.status == "完成":
                continue
            if page.status == "失败" and not retry:
                continue
            temporary = None
            try:
                progress(index, len(self.pages), tr("读取图片"), 0)
                image = load_image(page.path)
                needed = image.width * image.height * (self.settings.scale if self.settings.mode == "mosaic" else 1)**2 * 5
                if shutil.disk_usage(self.directory).free < needed + ARCHIVE_FREE_SPACE_RESERVE_BYTES:
                    raise OSError(tr("输出磁盘空间不足"))
                if cached and page.relative == cached[0] and self.settings == cached[1]:
                    result = cached[2]
                else:
                    result = engine.automatic(image, self.settings,
                        lambda stage, value: progress(index, len(self.pages), stage, value))
                target = self.images/Path(page.relative + ".restored.png")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+".partial")
                save_png(result.image, temporary)
                # Windows rename refuses existing destinations; task directory is unique.
                if target.exists():
                    raise FileExistsError(tr("结果已存在：{}", target))
                temporary.rename(target)
                page.status, page.error, page.summary, page.output = "完成", "", result.summary, str(target)
            except Exception as exc:
                page.status, page.error = "失败", str(exc)
                if temporary and temporary.exists():
                    temporary.unlink()
            self.report()
            progress(index+1, len(self.pages), tr("完成 {} / 失败 {}", sum(p.status == '完成' for p in self.pages), sum(p.status == '失败' for p in self.pages)), 0)
        if self.pages and all(p.status == "完成" for p in self.pages) and not self.collection.issues and not self.stop.is_set():
            try:
                progress(len(self.pages), len(self.pages), tr("正在打包并校验 CBZ"), 0)
                self.package()
            except Exception as exc:
                self.package_error = str(exc)
        self.report()
        return self

    def package(self):
        if self.cbz and self.cbz.exists():
            return
        required = sum(Path(p.output).stat().st_size for p in self.pages)
        if shutil.disk_usage(self.directory).free < required + ARCHIVE_FREE_SPACE_RESERVE_BYTES:
            raise OSError(tr("空间不足以生成漫画包；图片结果已保留"))
        temporary = self.directory/"comic.cbz.partial"
        try:
            with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED) as archive:
                for page, name in zip(self.pages, cbz_names(self.pages)):
                    archive.write(page.output, name)
            with zipfile.ZipFile(temporary) as archive:
                if archive.namelist() != cbz_names(self.pages) or archive.testzip() is not None:
                    raise ValueError(tr("CBZ 完整性校验失败"))
            target = self.directory/"comic.cbz"
            if target.exists():
                raise FileExistsError(tr("漫画包已存在"))
            temporary.rename(target)
            self.cbz = target
        finally:
            if temporary.exists():
                temporary.unlink()
