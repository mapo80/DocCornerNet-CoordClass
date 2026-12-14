"""
make_calibration.py rebuilds the 500-row calibration set of v2_1/calibration from the dataset: the same rows (the
fingerprint `rows_sha256` of the manifest, which does not depend on how the parquet is encoded) and, with the pyarrow
it was made with, the same parquet file byte for byte. A fingerprint that differs is a hard failure.

    DOCCORNER_DATASET=<dataset_dir> CALIBRATION_REFERENCE=<the local folder dataset/calibrazione_v2_1> \
        python -m unittest splits/test_make_calibration.py

Without the dataset, or without the reference folder (only on the machine that made it), the tests that need them
are skipped with the reason.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SCRIPT = HERE / "make_calibration.py"
CALIBRATION = HERE / "v2_1" / "calibration"
DATASET = os.environ.get("DOCCORNER_DATASET")
REFERENCE = os.environ.get("CALIBRATION_REFERENCE")
needs_dataset = unittest.skipUnless(DATASET and (Path(DATASET) / "train").is_dir(),
                                    "DOCCORNER_DATASET (the dataset folder, with train and val) is not set or not there")
needs_reference = unittest.skipUnless(REFERENCE and (Path(REFERENCE) / "val" / "data-00000.parquet").is_file(),
                                      "CALIBRATION_REFERENCE (dataset/calibrazione_v2_1 of the machine that made it) is not there")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(dataset, out, calibration=None):
    cmd = [sys.executable, str(SCRIPT), str(dataset), str(out)] + (["--calibration", str(calibration)] if calibration else [])
    return subprocess.run(cmd, capture_output=True, text=True)


class MakeCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test_make_calibration_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_the_manifest_has_the_fingerprint(self):
        manifest = json.loads((CALIBRATION / "manifest.json").read_text())
        self.assertRegex(manifest["rows_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["parquet_sha256"][:16], "435d98589f3e64c2")
        names = (CALIBRATION / "names.txt").read_text().split()
        self.assertEqual((len(names), names == sorted(names)), (500, True))
        self.assertEqual(list(manifest["source_folder"]), names)

    @needs_dataset
    @needs_reference
    def test_rebuild_is_the_local_folder(self):
        r = run(DATASET, self.tmp / "out")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rebuilt = self.tmp / "out" / "val" / "data-00000.parquet"
        self.assertEqual(sha256(rebuilt), sha256(Path(REFERENCE) / "val" / "data-00000.parquet"), "parquet bytes differ")
        self.assertEqual(sha256(rebuilt), json.loads((CALIBRATION / "manifest.json").read_text())["parquet_sha256"])
        self.assertIn("parquet sha256: identical to the recorded one", r.stdout)
        # next to it names.txt, as the folder of the machine that made it has it (evaluate_run.py records its sha256)
        self.assertEqual((self.tmp / "out" / "names.txt").read_bytes(), (Path(REFERENCE) / "names.txt").read_bytes())
        self.assertEqual(pq.read_table(rebuilt).column("filename").to_pylist(), (CALIBRATION / "names.txt").read_text().split())

    @needs_reference
    def test_fingerprint_does_not_depend_on_the_encoding(self):
        """The same rows written another way (zstd, small row groups) have the fingerprint
        of the manifest; one row changed (a label by a millionth) has not."""
        import make_calibration
        manifest = json.loads((CALIBRATION / "manifest.json").read_text())
        table = pq.read_table(Path(REFERENCE) / "val" / "data-00000.parquet")
        self.assertEqual(make_calibration.rows_fingerprint(table), manifest["rows_sha256"])
        other = self.tmp / "other.parquet"
        pq.write_table(table, other, compression="zstd", row_group_size=64)
        self.assertNotEqual(sha256(other), manifest["parquet_sha256"])
        self.assertEqual(make_calibration.rows_fingerprint(pq.read_table(other)), manifest["rows_sha256"])
        import pyarrow as pa
        col = table.column("corner_tl_x").to_pylist()
        col[0] += 1e-5
        changed = table.set_column(table.schema.get_field_index("corner_tl_x"), "corner_tl_x", pa.array(col, pa.float32()))
        self.assertNotEqual(make_calibration.rows_fingerprint(changed), manifest["rows_sha256"])

    @needs_dataset
    def test_a_fingerprint_that_differs_is_a_hard_failure(self):
        bad = self.tmp / "calibration"
        shutil.copytree(CALIBRATION, bad)
        manifest = json.loads((bad / "manifest.json").read_text())
        manifest["rows_sha256"] = "0" * 64
        (bad / "manifest.json").write_text(json.dumps(manifest, indent=1))
        r = run(DATASET, self.tmp / "out", bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("rows_sha256", r.stdout + r.stderr)
        self.assertFalse((self.tmp / "out" / "val" / "data-00000.parquet").exists(), "a calibration set that is not the recorded one was written")

    @needs_dataset
    def test_a_name_that_is_not_in_the_dataset_is_named(self):
        bad = self.tmp / "calibration"
        shutil.copytree(CALIBRATION, bad)
        manifest = json.loads((bad / "manifest.json").read_text())
        names = (bad / "names.txt").read_text().split()
        gone = "zzz_no_such_image_000001.jpg"
        manifest["source_folder"][gone] = "train"
        (bad / "manifest.json").write_text(json.dumps(manifest, indent=1))
        (bad / "names.txt").write_text("\n".join(names + [gone]) + "\n")
        r = run(DATASET, self.tmp / "out", bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(gone, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
