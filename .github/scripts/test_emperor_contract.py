"""Offline snapshot fixtures for Models' contract update workflow."""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from emperor_contract import refresh

FILES = {
    "tools/index.json": b'{"tools":[{"name":"example"}]}',
    "tools/example.json": b'{"name":"example","parameters":{}}',
    "prompts/emperor-root.md": b"New prompt\n",
}


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.vendor = root / "vendor"
        (self.vendor / "tools").mkdir(parents=True)
        (self.vendor / "prompts").mkdir()
        (self.vendor / "tools/obsolete.json").write_text("{}")
        self.source = self.vendor / "SOURCE"
        self.source.write_text("old")
        self.archive = root / "contract.tar"

    def _pack(self, files: dict[str, bytes], link: str = "") -> None:
        with tarfile.open(self.archive, "w") as archive:
            for name, data in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
            if link:
                entry = tarfile.TarInfo("prompts/link.md")
                entry.type = tarfile.SYMTYPE
                entry.linkname = link
                archive.addfile(entry)

    def test_changed_export_then_unchanged_commit(self) -> None:
        self._pack(FILES)
        self.assertTrue(refresh(self.archive, "a" * 40, self.vendor))
        for name, data in FILES.items():
            self.assertEqual((self.vendor / name).read_bytes(), data)
        self.assertFalse((self.vendor / "tools/obsolete.json").exists())
        self.assertFalse(refresh(self.archive, "b" * 40, self.vendor))
        self.assertIn("commit: " + "a" * 40, self.source.read_text())

    def test_invalid_exports_do_not_write(self) -> None:
        for files in (
            FILES | {"../escape.md": b"x"},
            FILES | {"tools/extra.json": b"{}"},
            FILES | {"tools/example.json": b'{"name":"other","parameters":{}}'},
            FILES | {"prompts/emperor-root.md": b""},
            FILES | {"tools/index.json": b"{"},
        ):
            with self.subTest(files=files):
                self._pack(files)
                with self.assertRaises(ValueError):
                    refresh(self.archive, "a" * 40, self.vendor)
                self.assertEqual(self.source.read_text(), "old")
                self.assertTrue((self.vendor / "tools/obsolete.json").exists())

    def test_rejects_symbolic_links_and_moving_refs(self) -> None:
        self._pack(FILES, link="../../SOURCE")
        with self.assertRaises(ValueError):
            refresh(self.archive, "a" * 40, self.vendor)
        self._pack(FILES)
        with self.assertRaises(ValueError):
            refresh(self.archive, "experimental", self.vendor)


if __name__ == "__main__":
    unittest.main()
