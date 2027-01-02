"""
Tests for scanning, reporting and moving similar images.
"""
import contextlib
import io
import os
import random
import runpy
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from image_similarity_checker import cli as checker


def make_image(path, seed):
    """Saves a random blocky image; equal seeds produce identical images."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(pixels).resize((64, 64)).save(path)


def run_cli(*args):
    """Runs the CLI with the given arguments and returns its console output."""
    stdout = io.StringIO()
    argv = ["image-similarity-checker", *args]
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


class ExactCopyTest(CheckerTestCase):
    """Tests for detecting files with identical content."""

    def test_report_marks_exact_copies_only(self):
        """Re-encoded images are similar but not exact copies."""
        with Image.open(os.path.join(self.images, self.originals[0])) as image:
            image.save(os.path.join(self.images, "same.bmp"))
        output = run_cli(self.images)
        marked = [line for line in output.splitlines() if "[exact copy of " in line]
        self.assertEqual(len(marked), 1)
        self.assertRegex(marked[0], r"same\.png \(.*\) \[exact copy of .*same\.png\]$")
        self.assertRegex(output, r"100\.00% similar: .*same\.bmp \([^)]*\)\n")
        self.assertIn("Exact copies: 1\n", output)

    def test_exact_copies_are_hashed_once(self):
        """Copies reuse the perceptual hash of the first file."""
        with mock.patch.object(
            checker, "phash_hex", wraps=checker.phash_hex
        ) as phash:
            output = run_cli(self.images)
        self.assertEqual(phash.call_count, 2)
        self.assertIn("Total images processed: 3", output)

    def test_flat_copies_stay_grouped(self):
        """Copies of a solid image keep its color for the comparison."""
        for name in ("flat_1.png", "flat_2.png"):
            Image.new("RGB", (50, 50), "red").save(os.path.join(self.images, name))
        output = run_cli(self.images)
        self.assertIn("Similar groups found: 2", output)
        self.assertIn("Exact copies: 2\n", output)

    def test_same_size_with_different_content_is_no_copy(self):
        """The file size alone does not make a copy."""
        paths = [os.path.join(self.base, name) for name in ("x", "y", "z")]
        for path, content in zip(paths, (b"abc", b"abd", b"abc")):
            with open(path, "wb") as f:
                f.write(content)
        copies = checker._find_exact_copies(paths)  # pylint: disable=protected-access
        self.assertEqual(copies, {paths[2]: paths[0]})

    def test_broken_copies_are_all_logged(self):
        """Identical unreadable files are each reported and not counted."""
        for name in ("broken_1.png", "broken_2.png"):
            with open(os.path.join(self.images, name), "wb") as f:
                f.write(b"not an image")
        output = run_cli(self.images)
        for name in ("broken_1.png", "broken_2.png"):
            self.assertRegex(output, rf"Could not process .*{name}: .*{name}")
        self.assertIn("Exact copies: 1\n", output)

    def test_unreadable_files_are_left_out(self):
        """Errors while looking for copies do not stop the scan."""
        paths = [os.path.join(self.images, name) for name in self.originals]
        for function in ("os.path.getsize", "builtins.open"):
            with self.subTest(function=function):
                with mock.patch(function, side_effect=PermissionError("denied")):
                    copies = checker._find_exact_copies(  # pylint: disable=protected-access
                        paths
                    )
                self.assertEqual(copies, {})


class ParallelHashTest(unittest.TestCase):
    """Tests for hashing images in parallel."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(temp_dir.cleanup)
        self.base = os.path.realpath(temp_dir.name)

    def test_results_and_errors_keep_the_scan_order(self):
        """Images that finish early do not overtake slower ones."""
        paths = [os.path.join(self.base, f"{i}.png") for i in range(6)]
        for seed, path in enumerate(paths):
            make_image(path, seed)
        finished = {path: threading.Event() for path in paths}
        original = checker._hash_image  # pylint: disable=protected-access

        def hash_in_reverse(path, *args):
            following = paths.index(path) + 1
            if following < len(paths):
                finished[paths[following]].wait(5)
            result = OSError("broken") if path in paths[1:3] else original(path, *args)
            finished[path].set()
            return result

        lines = []
        with (
            mock.patch.object(checker, "_hash_image", hash_in_reverse),
            mock.patch("os.cpu_count", return_value=6),
        ):
            hashes, _ = checker._calculate_hashes(  # pylint: disable=protected-access
                paths, {}, 8, 4, lines.append
            )
        self.assertEqual(list(hashes), [paths[0], *paths[3:]])
        self.assertEqual(
            lines[1:], [f"Could not process {path}: broken" for path in paths[1:3]]
        )
        for path, value in hashes.items():
            self.assertEqual(value, original(path, 8, 4)[0])

    def test_large_jpeg_is_decoded_at_reduced_size(self):
        """The reduced decoding of a JPEG keeps its hash."""
        source = os.path.join(self.base, "image.png")
        make_image(source, 1)
        jpeg = os.path.join(self.base, "image.jpg")
        with Image.open(source) as image:
            image.resize((2400, 1600)).save(jpeg, quality=95)
        sizes = []
        normalize = checker._normalize_image  # pylint: disable=protected-access

        def record_size(image):
            sizes.append(image.size)
            return normalize(image)

        with mock.patch.object(checker, "_normalize_image", record_size):
            reduced = checker._hash_image(jpeg, 8, 4)  # pylint: disable=protected-access
        self.assertEqual(sizes, [(600, 400)])
        with Image.open(jpeg) as image:
            self.assertEqual(reduced, (checker.phash_hex(image), None))


class ModernFormatTest(unittest.TestCase):
    """Tests for HEIC, HEIF and AVIF files."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(temp_dir.cleanup)
        self.images = os.path.realpath(temp_dir.name)
        self.original = os.path.join(self.images, "image.png")
        make_image(self.original, 1)

    def test_formats_are_scanned_and_match_the_original(self):
        """Converted photos are found by default and grouped with the original."""
        with Image.open(self.original) as image:
            for extension in ("heic", "heif", "avif"):
                image.save(os.path.join(self.images, f"image.{extension}"), quality=90)
        output = run_cli(self.images)
        self.assertIn("Total images processed: 4", output)
        self.assertRegex(output, r"(?s)Group 1 .*\.avif.*\.heic.*\.heif.*\.png")
        self.assertIn("Unique images: 0", output)

    def test_damaged_files_are_skipped(self):
        """Decoder errors are logged and do not stop the scan."""
        with Image.open(self.original) as image:
            for extension in ("heic", "avif"):
                path = os.path.join(self.images, f"broken.{extension}")
                image.save(path)
                with open(path, "rb") as f:
                    header, marker, pixels = f.read().partition(b"mdat")
                # Cut the HEIC file short; keep the AVIF size but break its data.
                pixels = b"" if extension == "heic" else b"\xff" * len(pixels)
                with open(path, "wb") as f:
                    f.write(header + marker + pixels)
        output = run_cli(self.images)
        self.assertRegex(output, r"Could not process .*broken\.heic")
        self.assertRegex(output, r"Could not process .*broken\.avif: Failed to decode")
        self.assertIn("Total images processed: 1", output)


class HashAccuracyTest(unittest.TestCase):
    """Tests for images that a plain pHash would match or miss wrongly."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(temp_dir.cleanup)
        self.images = os.path.realpath(temp_dir.name)

    def save(self, image, name, **options):
        """Saves the image below the scanned directory."""
        image.save(os.path.join(self.images, name), **options)

    def assert_groups(self, count, *args):
        """Scans the directory and checks the number of similar groups."""
        output = run_cli(self.images, *args)
        self.assertIn(f"Similar groups found: {count}\n", output)
        return output

    def save_icons(self, color):
        """Saves two different shapes on a transparent background."""
        for name, box in (("wide", (5, 40, 95, 60)), ("corner", (0, 0, 45, 45))):
            icon = Image.new("RGBA", (100, 100), (*color, 0))
            ImageDraw.Draw(icon).rectangle(box, fill=(*color, 255))
            self.save(icon, f"{name}.png")

    def test_oversized_image_is_skipped(self):
        """An image above Pillow's size limit does not stop the scan."""
        self.save(Image.new("RGB", (100, 100)), "huge.png")
        self.save(Image.new("RGB", (10, 10)), "small.png")
        with mock.patch("PIL.Image.MAX_IMAGE_PIXELS", 1000):
            output = self.assert_groups(0)
        self.assertRegex(output, r"Could not process .*huge\.png")
        self.assertIn("Total images processed: 1", output)

    def test_flat_images_are_grouped_by_color(self):
        """Solid images match only solid images of nearly the same color."""
        colors = {
            "white": (255, 255, 255),
            "nearly_white": (252, 252, 252),
            "red": (255, 0, 0),
            "blue": (0, 0, 255),
        }
        for name, color in colors.items():
            self.save(Image.new("RGB", (50, 50), color), f"{name}.png")
        output = self.assert_groups(1)
        self.assertRegex(output, r"100\.00% similar: .*nearly_white\.png")
        self.assertRegex(output, r"100\.00% similar: .*/white\.png")
        self.assertIn("Unique images: 2", output)

    def test_flat_image_never_matches_a_detailed_one(self):
        """Even the largest threshold does not pair flat and detailed images."""
        self.save(Image.new("RGB", (64, 64), "white"), "flat.png")
        make_image(os.path.join(self.images, "detailed.png"), 1)
        self.assert_groups(0, "--threshold", "64")

    def test_transparent_icons_are_distinguished(self):
        """Shapes that only exist in the alpha channel are compared."""
        for color in ((0, 0, 0), (255, 255, 255)):
            with self.subTest(color=color):
                self.save_icons(color)
                self.assert_groups(0)

    def test_transparent_icon_matches_its_flattened_copy(self):
        """A transparent image looks like the same image on white."""
        self.save_icons((0, 0, 0))
        with Image.open(os.path.join(self.images, "wide.png")) as icon:
            flattened = Image.new("RGB", icon.size, "white")
            flattened.paste(icon, mask=icon.getchannel("A"))
        self.save(flattened, "flattened.png")
        self.assert_groups(1)

    def test_opaque_alpha_channel_does_not_change_the_hash(self):
        """A fully opaque RGBA image matches its RGB version exactly."""
        path = os.path.join(self.images, "rgb.png")
        make_image(path, 1)
        with Image.open(path) as image:
            self.save(image.convert("RGBA"), "rgba.png")
        self.assert_groups(1, "--threshold", "0")

    def test_exif_orientation_is_applied(self):
        """A photo matches a copy that is rotated only through EXIF."""
        path = os.path.join(self.images, "upright.png")
        make_image(path, 1)
        exif = Image.Exif()
        exif[0x0112] = 6  # Rotate 90 degrees clockwise to display.
        with Image.open(path) as image:
            stored = image.transpose(Image.Transpose.ROTATE_90)
        self.save(stored, "stored.jpg", exif=exif, quality=95)
        self.assert_groups(1)

    def test_malformed_exif_is_ignored(self):
        """An image with unreadable EXIF data is still hashed."""
        make_image(os.path.join(self.images, "image.png"), 1)
        with mock.patch("PIL.ImageOps.exif_transpose", side_effect=SyntaxError):
            output = self.assert_groups(0)
        self.assertIn("Total images processed: 1", output)

    def test_similarity_uses_the_real_number_of_hash_bits(self):
        """Padding bits of odd hash sizes do not inflate the similarity."""
        for seed, name in enumerate(("a.png", "b.png")):
            make_image(os.path.join(self.images, name), seed)
        with mock.patch.object(checker, "phash_hex", side_effect=["000", "001"]):
            output = self.assert_groups(1, "--hash-size", "3")
        self.assertIn("88.89% similar", output)


class GroupingTest(unittest.TestCase):
    """Tests for comparing and grouping hashes."""

    def group(self, hashes, threshold):
        """Groups the hashes and returns the members of each group."""
        groups, _ = checker._group_images_by_similarity(  # pylint: disable=protected-access
            hashes, {}, threshold, lambda line: None
        )
        return dict(groups)

    def test_hamming_distance(self):
        """The distance counts differing bits, also beyond 64 bits."""
        self.assertEqual(checker.hamming_distance(0b1010, 0b0110), 2)
        self.assertEqual(checker.hamming_distance(0, 2**144 - 1), 144)

    def test_threshold_is_inclusive(self):
        """Hashes are similar up to and including the threshold."""
        hashes = {"a": "00", "b": "07"}
        self.assertEqual(self.group(hashes, 3), {"a": ["a", "b"]})
        self.assertEqual(self.group(hashes, 2), {"a": ["a"], "b": ["b"]})

    def test_root_is_the_image_with_most_similar_images(self):
        """The middle image becomes the root although it is found last."""
        hashes = {"a": "00", "b": "0f", "c": "03", "d": "ff"}
        self.assertEqual(self.group(hashes, 2), {"c": ["a", "b", "c"], "d": ["d"]})

    def test_chains_are_split(self):
        """A chain of similar images does not connect its different ends."""
        hashes = {"a": "00", "b": "03", "c": "0f", "d": "3f", "e": "ff"}
        self.assertEqual(
            self.group(hashes, 2), {"b": ["a", "b", "c"], "d": ["d", "e"]}
        )

    def test_equal_hashes_stay_together(self):
        """Equal hashes are never separated and count for choosing the root."""
        hashes = {"a": "00", "b": "03", "c": "0f", "b2": "03", "c2": "0f", "d": "3f"}
        groups = self.group(hashes, 2)
        self.assertEqual(groups, {"b": ["a", "b", "c", "b2", "c2"], "d": ["d"]})

    def test_every_member_is_similar_to_its_root(self):
        """Random hashes are grouped completely and within the threshold."""
        generator = random.Random(1)
        for threshold in (0, 2, 4):
            hashes = {str(i): f"{generator.getrandbits(12):03x}" for i in range(200)}
            groups = self.group(hashes, threshold)
            self.assertCountEqual(
                [path for paths in groups.values() for path in paths], hashes
            )
            for root, paths in groups.items():
                self.assertIn(root, paths)
                for path in paths:
                    distance = checker.hamming_distance(
                        int(hashes[root], 16), int(hashes[path], 16)
                    )
                    self.assertLessEqual(distance, threshold)

    def test_color_chains_are_split(self):
        """Flat images are also compared with the root of their group only."""
        colors = {
            name: np.full((8, 8, 3), value, dtype=np.int16)
            for name, value in {"a": 0, "b": 8, "c": 16, "d": 24}.items()
        }
        groups, _ = checker._group_images_by_similarity(  # pylint: disable=protected-access
            dict.fromkeys(colors, "00"), colors, 5, lambda line: None
        )
        self.assertEqual(groups, {"b": ["a", "b", "c"], "d": ["d"]})


class EntryPointTest(unittest.TestCase):
    """Tests for the ways to start the tool."""

    def test_running_the_package_starts_the_cli(self):
        """`python -m image_similarity_checker` shows the help of the command."""
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["__main__.py", "--help"]),
            contextlib.redirect_stdout(stdout),
            self.assertRaises(SystemExit) as raised,
        ):
            runpy.run_module("image_similarity_checker", run_name="__main__")
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("usage: image-similarity-checker ", stdout.getvalue())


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
