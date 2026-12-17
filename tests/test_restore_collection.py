import base64
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import py7zr
from restore_collection import scan_input, BatchJob, extract_archive, cbz_names
from restore_engine import RestoreSettings, RestoreResult


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def automatic(self, image, settings, progress):
        self.calls += 1
        return RestoreResult(image.copy(), np.zeros((image.height,image.width),bool),
                             np.zeros((image.height,image.width),bool), "测试完成")


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root/"漫画 日本語"
        self.source.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def picture(self, relative):
        path = self.source/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20,16), (120,180,210)).save(path)
        return path

    def test_natural_order_and_collision_free_outputs(self):
        for name in ["第10章/1.png", "第2章/10.png", "第2章/2.jpg", "第2章/2.png"]:
            self.picture(name)
        source = scan_input(self.source)
        self.assertEqual([p.relative for p in source.pages], ["第2章/2.jpg","第2章/2.png","第2章/10.png","第10章/1.png"])
        job = BatchJob(source, RestoreSettings(), self.root).run(FakeEngine())
        self.assertTrue(job.cbz.is_file())
        with zipfile.ZipFile(job.cbz) as archive:
            self.assertEqual(archive.namelist(), cbz_names(job.pages))
            self.assertEqual(archive.namelist(), sorted(archive.namelist()))
            for page, member in zip(job.pages, archive.namelist()):
                self.assertEqual(archive.read(member), Path(page.output).read_bytes())
        self.assertEqual(len(list(job.images.rglob("*.png"))),4)
        second = BatchJob(source, RestoreSettings(), self.root)
        self.assertNotEqual(second.directory, job.directory)

    def test_zip_cbz_and_7z(self):
        path = self.picture("第2章/2.png")
        for ext in [".zip", ".cbz", ".7z"]:
            archive = self.root/("comic"+ext)
            if ext == ".7z":
                with py7zr.SevenZipFile(archive,"w") as handle:
                    handle.write(path,"第2章/2.png")
            else:
                with zipfile.ZipFile(archive,"w") as handle:
                    handle.write(path,"第2章/2.png")
            collection = scan_input(archive)
            extracted = collection.pages[0].path
            self.assertEqual(extracted.read_bytes(), path.read_bytes())
            collection.close()
            self.assertFalse(extracted.exists())

    def test_real_rar_and_cbr_extract(self):
        # Original upstream RAR5 subdirectories fixture.
        data = base64.b64decode('UmFyIRoHAQDz4YLrCwEFBwAGAQGAgIAAWyrxsjACAwuGAASGAKSDAsekBMmAAAESc3ViL2RpcjIvZmlsZTIudHh0CgMTCNwVX4XkBhNmaWxlMgokNHkgOAIDC4gABIgApIMCfSS3cYAAARpzdWIvd2l0aCBzcGFjZS9sb25nIGZuLnR4dAoDEyncFV9mv8sdbG9uZyBmbgoOjzxzOAIDC4UABIUApIMCwYnsL4AAARpzdWIvw7zItcSpw7bhuIvDqC9maWxlLnR4dAoDE0TdFV+dEHMIZmlsZQqvrxG4MAIDC4YABIYApIMCBPcp4oAAARJzdWIvZGlyMS9maWxlMS50eHQKAxP92xVfHJEnNGZpbGUxCtVl6Z4kAgMLAAUA7YMBAAAAAIAAAQhzdWIvZGlyMgoDEwjcFV/ICfsT1nxQqSoCAwsABQDtgwEAAAAAgAABDnN1Yi93aXRoIHNwYWNlCgMTKdwVX1vbgh6UOOweJQIDCwAFAO2DAQAAAACAAAEJc3ViL2VtcHR5CgMT5dsVX/bv4ArIG6fPLQIDCwAFAO2DAQAAAACAAAERc3ViL8O8yLXEqcO24biLw6gKAxNE3RVfmSwqCYEdQEkkAgMLAAUA7YMBAAAAAIAAAQhzdWIvZGlyMQoDE/3bFV8Nrd40msCgER8CAwsABQDtgwEAAAAAgAABA3N1YgoDEzLdFV+8OWMOHXdWUQMFBAA=')
        for ext in [".rar", ".cbr"]:
            archive = self.root/("fixture"+ext)
            archive.write_bytes(data)
            target = self.root/("out"+ext)
            target.mkdir()
            extract_archive(archive,target)
            self.assertTrue((target/"sub/dir1/file1.txt").exists())

    def test_wrong_signature_and_unsafe_paths(self):
        bad = self.root/"bad.cbz"
        bad.write_bytes(b"not zip")
        with self.assertRaises(ValueError):
            scan_input(bad)
        for names in [["../escape.png"], ["A.png", "a.png"], ["CON.png"], ["/absolute.png"]]:
            with zipfile.ZipFile(bad,"w") as archive:
                for name in names:
                    archive.writestr(name,b"bad")
            with self.assertRaises(ValueError):
                scan_input(bad)

    def test_symlink_archive_rejected(self):
        path = self.root/"link.zip"
        with zipfile.ZipFile(path,"w") as archive:
            info = zipfile.ZipInfo("linked.png")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            archive.writestr(info,"../elsewhere")
        with self.assertRaises(ValueError):
            scan_input(path)

    def test_encrypted_and_multivolume_rejected(self):
        path=self.picture("1.png")
        encrypted=self.root/"encrypted.7z"
        with py7zr.SevenZipFile(encrypted,"w",password="verification") as archive:
            archive.write(path,"1.png")
        with self.assertRaisesRegex(ValueError,"加密"):
            scan_input(encrypted)
        split=self.root/"split.zip"
        with zipfile.ZipFile(split,"w") as archive:
            archive.write(path,"1.png")
        content=bytearray(split.read_bytes())
        offset=content.rfind(b"PK\x05\x06")
        content[offset+4:offset+6]=(1).to_bytes(2,"little")
        split.write_bytes(content)
        with self.assertRaisesRegex(ValueError,"分卷"):
            scan_input(split)
        rar=self.root/"book.part1.rar"
        rar.write_bytes(b"part")
        with self.assertRaisesRegex(ValueError,"分卷"):
            scan_input(rar)

    def test_cached_preview_not_reused_after_settings_change(self):
        path=self.picture("1.png")
        image=Image.open(path).copy()
        engine=FakeEngine()
        cached=("1.png",RestoreSettings(),engine.automatic(image,None,None))
        engine.calls=0
        job=BatchJob(scan_input(self.source),RestoreSettings(confidence=.95),self.root)
        job.run(engine,cached=cached)
        self.assertEqual(engine.calls,1)

    def test_archive_limits_and_space(self):
        path = self.root/"one.zip"
        with zipfile.ZipFile(path,"w") as archive:
            archive.writestr("one.png",b"1234")
        for name, value in [("MAX_ARCHIVE_MEMBERS",0),("MAX_ARCHIVE_UNCOMPRESSED_BYTES",2)]:
            with patch("restore_archive."+name,value), self.assertRaises(ValueError):
                scan_input(path)
        with patch("restore_archive.shutil.disk_usage", return_value=type("Disk",(),{"free":0})()), self.assertRaises(ValueError):
            scan_input(path)

    def test_unsupported_animation_and_nested_package_block_cbz(self):
        self.picture("good.png")
        Image.new("RGB",(10,10)).save(self.source/"motion.webp", save_all=True,
                                     append_images=[Image.new("RGB",(10,10),"red")],duration=100)
        (self.source/"chapter.zip").write_bytes(b"nested")
        (self.source/"book.pdf").write_bytes(b"pdf")
        collection = scan_input(self.source)
        self.assertEqual(len(collection.issues),2)
        self.assertEqual(collection.pages[1].status,"失败")
        job = BatchJob(collection,RestoreSettings(),self.root).run(FakeEngine())
        self.assertIsNone(job.cbz)
        self.assertTrue((job.directory/"report.json").exists())

    def test_empty_and_output_inside_source(self):
        collection = scan_input(self.source)
        self.assertTrue(collection.issues)
        with self.assertRaises(ValueError):
            BatchJob(collection,RestoreSettings(),self.source)

    def test_failure_retry_stop_and_preview_cache(self):
        for name in ["1.png","2.png","3.png"]:
            self.picture(name)
        (self.source/"2.png").write_bytes(b"broken")
        collection=scan_input(self.source)
        job=BatchJob(collection,RestoreSettings(),self.root)
        engine=FakeEngine()
        image=Image.open(self.source/"1.png").copy()
        cached=("1.png",RestoreSettings(),engine.automatic(image,None,None))
        engine.calls=0
        def progress(index,total,stage,fraction):
            if stage.startswith("完成"):
                job.stop.set()
        job.run(engine,progress,cached)
        self.assertEqual(engine.calls,0)
        self.assertEqual(job.pages[0].status,"完成")
        self.assertEqual(job.pages[2].status,"待处理")
        self.assertIsNone(job.cbz)
        self.picture("2.png")
        job.run(engine,retry=True)
        self.assertEqual(engine.calls,2)
        self.assertIsNotNone(job.cbz)

    def test_package_failure_preserves_pages_and_can_retry(self):
        self.picture("1.png")
        job=BatchJob(scan_input(self.source),RestoreSettings(),self.root)
        with patch.object(job,"package",side_effect=OSError("full")):
            job.run(FakeEngine())
        self.assertEqual(job.pages[0].status,"完成")
        self.assertEqual(job.package_error,"full")
        self.assertIsNone(job.cbz)
        engine=FakeEngine()
        job.run(engine,retry=True)
        self.assertEqual(engine.calls,0)
        self.assertTrue(job.cbz.exists())


if __name__ == "__main__":
    unittest.main()
