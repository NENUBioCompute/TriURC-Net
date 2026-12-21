import hashlib
from pathlib import Path
import tempfile
import unittest

from triurc.compat import strict_zip
from triurc.data.cohort import digest


class CompatibilityTests(unittest.TestCase):
    def test_strict_zip(self):
        self.assertEqual(list(strict_zip(iter([1, 2]), "ab")), [(1, "a"), (2, "b")])
        for x, y in [([], [1]), ([1, 2], [3])]:
            with self.assertRaises(ValueError):
                list(strict_zip(x, y))

    def test_chunked_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            for raw in (b"", b"abc" * 500000):
                path.write_bytes(raw)
                self.assertEqual(digest(path), hashlib.sha256(raw).hexdigest())
