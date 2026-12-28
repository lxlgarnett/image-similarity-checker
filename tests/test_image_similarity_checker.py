"""
Tests for scanning, reporting and moving similar images.
"""
import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import image_similarity_checker as checker


def make_image(path, seed):
    """Saves a random blocky image; equal seeds produce identical images."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(pixels).resize((64, 64)).save(path)


def run_cli(*args):
    """Runs the CLI with the given arguments and returns its console output."""
    stdout = io.StringIO()
    argv = ["image_similarity_checker.py", *args]
    with mock.patch("sys.argv", argv), contextlib.redirect_stdout(stdout):
        checker.main()
    return stdout.getvalue()


def list_files(directory):
    """Returns the sorted relative paths of all files under directory."""
    return sorted(
        os.path.relpath(os.path.join(root, name), directory)
        for root, _, names in os.walk(directory)
        for name in names
    )


class CheckerTestCase(unittest.TestCase):
    """Provides a directory with two identical images and one unique image."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(temp_dir.cleanup)
        self.base = os.path.realpath(temp_dir.name)
        self.images = os.path.join(self.base, "images")
        self.originals = [
            os.path.join("a", "same.png"),
            os.path.join("b", "same.png"),
            "unique.png",
        ]
        for name, seed in zip(self.originals, (1, 1, 2)):
            make_image(os.path.join(self.images, name), seed)


class ReportTest(CheckerTestCase):
    """Tests for the report and the scan options."""

    def test_report_lists_sizes_and_moves_nothing_by_default(self):
        """Without --move-to, images are reported with sizes and stay in place."""
        output = run_cli(self.images, "--show-unique")
        self.assertRegex(output, r"100\.00% similar: .*same\.png \([\d.]+ (B|KB)\)")
        self.assertRegex(output, r"- .*unique\.png \([\d.]+ (B|KB)\)")
        self.assertIn("Similar groups found: 1", output)
        self.assertEqual(list_files(self.images), self.originals)

    def test_exclude_skips_directory(self):
        """Images below an excluded directory are not scanned."""
        output = run_cli(self.images, "--exclude", "b")
        self.assertIn("Total images processed: 2", output)
        self.assertIn("Similar groups found: 0", output)

    def test_format_size(self):
        """Sizes use the largest fitting unit; missing files are tolerated."""
        cases = {
            512: "512 B",
            1024: "1.00 KB",
            int(1.25 * 1024**2): "1.25 MB",
            2048 * 1024**3: "2048.00 GB",
        }
        for size, expected in cases.items():
            with mock.patch("os.path.getsize", return_value=size):
                self.assertEqual(checker.format_size("x"), expected)
        self.assertEqual(
            checker.format_size(os.path.join(self.base, "missing")), "unknown size"
        )


class MoveTest(CheckerTestCase):
    """Tests for --move-to."""

    def setUp(self):
        super().setUp()
        self.dest = os.path.join(self.base, "similar")

    def test_moves_groups_and_records_moves_in_report(self):
        """Similar images move without name clashes and the report lists them."""
        report = os.path.join(self.base, "report.txt")
        run_cli(self.images, "--move-to", self.dest, "--output", report)
        self.assertEqual(
            list_files(self.dest),
            [
                os.path.join("group_1", "same.png"),
                os.path.join("group_1", "same_1.png"),
            ],
        )
        self.assertEqual(list_files(self.images), ["unique.png"])
        with open(report, encoding="utf-8") as f:
            self.assertIn("Moved 2 images into 1 folders", f.read())

    def test_numbering_continues_after_existing_groups(self):
        """New groups never mix with folders left by earlier runs."""
        os.makedirs(os.path.join(self.dest, "group_9"))
        os.makedirs(os.path.join(self.dest, "group_other"))
        run_cli(self.images, "--move-to", self.dest)
        self.assertEqual(
            {os.path.dirname(path) for path in list_files(self.dest)}, {"group_10"}
        )

    def test_destination_inside_target_is_not_rescanned(self):
        """Images moved into a subfolder of the target are skipped next time."""
        dest = os.path.join(self.images, "similar")
        run_cli(self.images, "--move-to", dest)
        output = run_cli(self.images, "--move-to", dest)
        self.assertIn("Total images processed: 1", output)

    def test_rejects_invalid_destinations(self):
        """The target, its parents, links to it and files are all rejected."""
        link = os.path.join(self.base, "link")
        os.symlink(self.images, link)
        a_file = os.path.join(self.images, "unique.png")
        for dest in (self.images, self.base, link, a_file):
            with self.subTest(dest=dest):
                self.assertIn("Error: --move-to", run_cli(self.images, "--move-to", dest))
                self.assertEqual(list_files(self.images), self.originals)

    def test_file_system_errors_are_logged_and_report_is_saved(self):
        """A failing file operation keeps the images and the report."""
        os.makedirs(self.dest)
        report = os.path.join(self.base, "report.txt")
        cases = {
            "os.listdir": "Could not read",
            "os.makedirs": "Could not create",
            "shutil.move": "Could not move",
        }
        for function, message in cases.items():
            with self.subTest(function=function):
                with mock.patch(function, side_effect=PermissionError("denied")):
                    run_cli(self.images, "--move-to", self.dest, "--output", report)
                with open(report, encoding="utf-8") as f:
                    self.assertIn(message, f.read())
                self.assertEqual(list_files(self.images), self.originals)


if __name__ == "__main__":
    unittest.main()
