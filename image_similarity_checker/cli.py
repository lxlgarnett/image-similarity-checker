"""
Finds and groups similar images in a directory based on perceptual hash.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import re
import shutil

import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
import scipy.fftpack

from image_similarity_checker.data_classes import ReportData
from image_similarity_checker.constants import DEFAULT_IMAGE_EXTENSIONS

register_heif_opener()  # Lets Pillow open HEIC and HEIF files.

# A grayscale thumbnail whose values span at most this range has no usable pHash.
FLAT_GRAY_RANGE = 2
# Flat images are similar if no channel of their color thumbnails differs by more.
FLAT_COLOR_TOLERANCE = 8
# Pillow releases the GIL while decoding, so threads are enough. The limit bounds
# the memory used by images that are decoded at the same time.
MAX_HASH_WORKERS = 8
# JPEGs are decoded at no less than this multiple of the thumbnail size.
DRAFT_FACTOR = 8


def _is_within(path: str, parent: str) -> bool:
    """Returns True if path is parent itself or located inside it."""
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:  # e.g., different drives on Windows
        return False


def find_images(directory: str, extensions=None, exclude_paths=None):
    """Finds all image files in a directory recursively.

    Args:
        directory: The path to the directory to search.
        extensions: Iterable of lowercase file extensions to include (e.g.,
            [".jpg", ".png"]). Defaults to common image formats.
        exclude_paths: Iterable of absolute directory paths to skip while walking
            the tree.

    Yields:
        The full path to each image file found.
    """
    image_extensions = extensions or DEFAULT_IMAGE_EXTENSIONS
    excluded = set(exclude_paths or [])

    for root, dirs, files in os.walk(directory):
        dirs[:] = [
            d
            for d in dirs
            if not any(
                _is_within(os.path.join(root, d), exclude_dir)
                for exclude_dir in excluded
            )
        ]
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                yield os.path.join(root, file)


def _normalize_image(image: Image.Image) -> Image.Image:
    """Returns the image as a viewer shows it: upright and without transparency."""
    try:
        # False positive: in_place has existed since Pillow 9.4.
        ImageOps.exif_transpose(image, in_place=True)  # NOSONAR(S930)
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # Malformed EXIF data must not prevent hashing the pixels.

    if not image.has_transparency_data:
        return image
    image = image.convert("RGBA")
    if image.getchannel("A").getextrema()[0] == 255:
        return image
    on_white = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    if not _is_flat(on_white.convert("L")):
        return on_white
    # White artwork is invisible on white, so use black instead.
    return Image.alpha_composite(Image.new("RGBA", image.size, "black"), image)


def _is_flat(gray: Image.Image) -> bool:
    """Returns True if a grayscale image has practically uniform brightness."""
    low, high = gray.getextrema()
    return high - low <= FLAT_GRAY_RANGE


def _color_thumbnail(image: Image.Image) -> np.ndarray:
    """Returns a tiny RGB version of the image for comparing flat images."""
    thumbnail = image.convert("RGB").resize((8, 8), Image.Resampling.BOX)
    return np.asarray(thumbnail, dtype=np.int16)


def phash_hex(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Computes the perceptual hash (pHash) of an image.

    The hash is based on the Discrete Cosine Transform (DCT) of the image.
    It is a robust fingerprint that can be used to compare images for similarity.

    Args:
        image: The PIL.Image object to hash.
        hash_size: The size of the hash to generate. A larger size means a more
            detailed hash, but it may be more sensitive to small changes.
        highfreq_factor: The factor by which to scale the image size before
            applying the DCT. A higher factor includes more high-frequency
            components.

    Returns:
        A hexadecimal string representing the perceptual hash of the image.

    Raises:
        ValueError: If hash_size is less than 2.
    """
    if hash_size < 2:
        raise ValueError("hash_size must be >= 2")

    img_size = hash_size * highfreq_factor
    image = image.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)

    pixels = np.asarray(image, dtype=np.float32)
    dct_cols = scipy.fftpack.dct(pixels, axis=0)
    dct = scipy.fftpack.dct(dct_cols, axis=1)

    dct_lowfreq = dct[:hash_size, :hash_size]
    med = np.median(dct_lowfreq)
    bits = (dct_lowfreq > med).flatten()

    hex_str = ""
    for i in range(0, len(bits), 4):
        nibble = bits[i : i + 4]
        b = "".join("1" if x else "0" for x in nibble)
        hex_str += f"{int(b, 2):x}"

    return hex_str


def format_size(path: str) -> str:
    """Returns a human-readable file size (e.g., '1.25 MB'), or 'unknown size'."""
    try:
        size = float(os.path.getsize(path))
    except OSError:
        return "unknown size"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def _unique_destination(directory: str, filename: str) -> str:
    """Returns a path in directory that does not collide with an existing file."""
    base, ext = os.path.splitext(filename)
    candidate = os.path.join(directory, filename)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{base}_{counter}{ext}")
        counter += 1
    return candidate


def _last_group_number(move_dir: str) -> int:
    """Returns the highest N among existing group_N entries in move_dir, or 0."""
    if not os.path.isdir(move_dir):
        return 0
    matches = (re.fullmatch(r"group_([0-9]+)", name) for name in os.listdir(move_dir))
    return max((int(match[1]) for match in matches if match), default=0)


def _move_similar_groups(groups, move_dir, log):
    """Moves each group of similar images into its own subfolder of move_dir.

    Args:
        groups: A dictionary mapping group roots to lists of image paths.
        move_dir: The destination directory; subfolders group_1, group_2, ... are
            created inside it, numbered after any left by earlier runs.
        log: A function to log messages.
    """
    try:
        group_number = _last_group_number(move_dir)
    except OSError as e:
        log(f"Could not read {move_dir}: {e}")
        return
    group_count = 0
    moved_count = 0
    for group_paths in groups.values():
        if len(group_paths) < 2:
            continue
        group_number += 1
        group_dir = os.path.join(move_dir, f"group_{group_number}")
        try:
            os.makedirs(group_dir, exist_ok=True)
        except OSError as e:
            log(f"Could not create {group_dir}: {e}")
            continue
        group_count += 1
        for path in sorted(group_paths):
            destination = _unique_destination(group_dir, os.path.basename(path))
            try:
                shutil.move(path, destination)
                moved_count += 1
                log(f"Moved: {path} -> {destination}")
            except OSError as e:
                log(f"Could not move {path}: {e}")
    log(f"\nMoved {moved_count} images into {group_count} folders under {move_dir}")


def hamming_distance(hash1: int, hash2: int) -> int:
    """Returns the number of bits that differ between two integer hashes."""
    return (hash1 ^ hash2).bit_count()


def _get_argument_parser():
    """Initializes and returns the argument parser for the script."""
    parser = argparse.ArgumentParser(
        prog="image-similarity-checker",
        description="Finds and groups similar images in a directory based on perceptual hash."
    )
    parser.add_argument("directory", help="The directory to search for images.")
    parser.add_argument(
        "--threshold",
        type=int,
        default=5,
        help="The Hamming distance threshold for similarity. Default is 5.",
    )
    parser.add_argument(
        "--hash-size",
        type=int,
        default=8,
        help=(
            "The size of the perceptual hash. Larger values capture more detail but are "
            "more sensitive to changes. Must be at least 2. Default is 8."
        ),
    )
    parser.add_argument(
        "--highfreq-factor",
        type=int,
        default=4,
        help=(
            "Factor to scale the image before DCT is applied. Higher values include more "
            "high-frequency components. Must be at least 1. Default is 4."
        ),
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        help=(
            "Space-separated list of file extensions to include (e.g., .jpg .png). "
            "Defaults to common image formats: "
            + ", ".join(DEFAULT_IMAGE_EXTENSIONS)
        ),
    )
    parser.add_argument(
        "--show-unique",
        action="store_true",
        help="Also list images that did not meet the similarity threshold.",
    )
    parser.add_argument(
        "--output",
        help="Optional file path to save the similarity report alongside console output.",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        metavar="PATH",
        help=(
            "One or more directories to skip while searching for images. "
            "Paths may be absolute or relative to the target directory."
        ),
    )
    parser.add_argument(
        "--move-to",
        metavar="DIR",
        help=(
            "Move each group of similar images into its own subfolder "
            "(group_1, group_2, ...) under DIR. Files are only moved when "
            "this option is given."
        ),
    )
    return parser


def _validate_and_prepare_args(args):
    """Validates arguments and prepares paths.

    Args:
        args: The parsed arguments from argparse.

    Returns:
        A tuple of (target_directory, extensions, exclude_paths, output_path,
        move_dir). Returns None if validation fails.
    """
    if not os.path.isdir(args.directory):
        print(f"Error: Directory not found at '{args.directory}'")
        return None
    target_directory = os.path.abspath(args.directory)

    validation_rules = {
        (args.threshold < 0, "Threshold must be a non-negative integer."),
        (args.hash_size < 2, "hash_size must be at least 2."),
        (args.highfreq_factor < 1, "highfreq_factor must be at least 1."),
    }
    for rule, message in validation_rules:
        if rule:
            print(f"Error: {message}")
            return None

    extensions = None
    if args.extensions:
        if any(not ext.startswith(".") for ext in args.extensions):
            print("Error: Extensions must start with a dot (e.g., .jpg)")
            return None
        extensions = [ext.lower() for ext in args.extensions]

    exclude_paths = []
    if args.exclude:
        for path in args.exclude:
            abs_path = (
                path
                if os.path.isabs(path)
                else os.path.abspath(os.path.join(target_directory, path))
            )
            if not os.path.isdir(abs_path):
                print(f"Error: Exclude directory not found at '{path}'")
                return None
            exclude_paths.append(abs_path)

    output_path = None
    if args.output:
        output_path = os.path.abspath(args.output)
        if os.path.isdir(output_path):
            print("Error: Output path refers to a directory; please provide a file path.")
            return None
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
            except OSError as e:
                print(f"Error creating output directory '{output_dir}': {e}")
                return None

    move_dir = None
    if args.move_to:
        move_dir = os.path.abspath(args.move_to)
        if os.path.exists(move_dir) and not os.path.isdir(move_dir):
            print("Error: --move-to refers to a file; please provide a directory.")
            return None
        # Excluding such a directory would silently skip every subfolder.
        if _is_within(os.path.realpath(target_directory), os.path.realpath(move_dir)):
            print(
                "Error: --move-to must not be the scanned directory or one of its "
                "parents; use a subfolder or a separate directory."
            )
            return None
        # Keep already-moved images out of the scan on later runs.
        exclude_paths.append(move_dir)

    return target_directory, extensions, exclude_paths, output_path, move_dir


def _find_exact_copies(image_paths):
    """Finds files with identical content.

    Only files that share their size with another file are read.

    Args:
        image_paths: A list of paths to image files.

    Returns:
        A dictionary mapping each redundant copy to the first path with the same
        content. Files that cannot be read are left out.
    """
    paths_by_size = defaultdict(list)
    for path in image_paths:
        try:
            paths_by_size[os.path.getsize(path)].append(path)
        except OSError:
            pass  # Hashing the image reports the error.

    copies = {}
    for paths in paths_by_size.values():
        if len(paths) < 2:
            continue
        first_by_digest = {}
        for path in paths:
            try:
                with open(path, "rb") as f:
                    digest = hashlib.file_digest(f, "sha256").digest()
            except OSError:
                continue
            first = first_by_digest.setdefault(digest, path)
            if first != path:
                copies[path] = first
    return copies


def _hash_image(path, hash_size, highfreq_factor):
    """Calculates the perceptual hash of one image file.

    Args:
        path: The path to the image file.
        hash_size: The size of the hash to generate.
        highfreq_factor: The factor for high-frequency components.

    Returns:
        A tuple of the hash and, for a flat image whose pHash is meaningless, its
        color thumbnail (otherwise None). If the image cannot be processed, the
        exception is returned instead, so that the caller can log it in order.
    """
    size = hash_size * highfreq_factor
    try:
        with Image.open(path) as image:
            # Lets the JPEG decoder skip detail that the thumbnail drops anyway.
            image.draft(None, (size * DRAFT_FACTOR, size * DRAFT_FACTOR))
            image = _normalize_image(image)
            # phash_hex needs this thumbnail anyway and keeps it unchanged.
            gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            flat_color = None
            if _is_flat(gray):
                flat_color = _color_thumbnail(image)
                # A fixed hash keeps rounding noise out of the similarity.
                gray = Image.new("L", (size, size))
            return phash_hex(gray, hash_size, highfreq_factor), flat_color
    except (
        OSError,
        ValueError,
        RuntimeError,  # Raised by the AVIF decoder for damaged files.
        Image.DecompressionBombError,
    ) as e:
        return e


def _calculate_hashes(image_paths, exact_copies, hash_size, highfreq_factor, log):
    """Calculates the perceptual hashes for a list of images in parallel.

    Args:
        image_paths: A list of paths to image files.
        exact_copies: A dictionary mapping redundant copies to the path whose
            result they reuse.
        hash_size: The size of the hash to generate.
        highfreq_factor: The factor for high-frequency components.
        log: A function to log messages.

    Returns:
        A tuple containing:
        - A dictionary mapping image paths to their perceptual hashes, in the
          order of image_paths.
        - A dictionary mapping the paths of flat images, whose pHash is
          meaningless, to their color thumbnails.
    """
    log(f"Found {len(image_paths)} images. Calculating hashes...")

    def hash_image(path):
        return _hash_image(path, hash_size, highfreq_factor)

    originals = [path for path in image_paths if path not in exact_copies]
    workers = min(MAX_HASH_WORKERS, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as executor:
        results = dict(zip(originals, executor.map(hash_image, originals)))

    hashes = {}
    flat_colors = {}
    for path in image_paths:
        result = results[exact_copies.get(path, path)]
        if isinstance(result, Exception) and path in exact_copies:
            result = hash_image(path)  # Get the error for this path.
        if isinstance(result, Exception):
            log(f"Could not process {path}: {result}")
            continue
        hashes[path], flat_color = result
        if flat_color is not None:
            flat_colors[path] = flat_color
    return hashes, flat_colors


def _similar_hash_pairs(hashes, threshold):
    """Yields the index pairs of integer hashes within the Hamming threshold."""
    # This loop is quadratic, so it inlines hamming_distance to avoid the calls.
    for i, hash1 in enumerate(hashes):
        for j in range(i + 1, len(hashes)):
            if (hash1 ^ hashes[j]).bit_count() <= threshold:
                yield i, j


def _similar_color_pairs(thumbnails):
    """Yields the index pairs of color thumbnails that have nearly the same colors."""
    if not thumbnails:
        return
    colors = np.stack(thumbnails)
    for i, color in enumerate(colors):
        differences = np.abs(colors[i + 1 :] - color).max(axis=(1, 2, 3))
        for offset in np.flatnonzero(differences <= FLAT_COLOR_TOLERANCE):
            yield i, i + 1 + int(offset)


def _choose_roots(clusters, similar_pairs):
    """Assigns every image to a root image that it is directly similar to.

    Args:
        clusters: A list of path lists; the images in a list are equivalent.
        similar_pairs: An iterable of index pairs of similar clusters.

    Returns:
        A dictionary mapping each path to the path of its root.
    """
    neighbors = [[i] for i in range(len(clusters))]
    for i, j in similar_pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)

    # Starting with the best connected images keeps similar images together as far
    # as possible. The sort is stable, so the scan order breaks ties.
    image_counts = [sum(len(clusters[j]) for j in row) for row in neighbors]
    roots = {}
    assigned = [False] * len(clusters)
    for i in sorted(range(len(clusters)), key=lambda i: -image_counts[i]):
        if assigned[i]:
            continue
        for j in neighbors[i]:
            if not assigned[j]:
                assigned[j] = True
                roots.update(dict.fromkeys(clusters[j], clusters[i][0]))
    return roots


def _group_images_by_similarity(hashes, flat_colors, threshold, log):
    """Groups images so that each one is similar to the root of its group.

    Similarity is not transitive: if A and C are both similar to B but not to each
    other, they share a group only if B is its root.

    Args:
        hashes: A dictionary mapping image paths to their hex hashes.
        flat_colors: A dictionary mapping the paths of flat images to their color
            thumbnails. Flat images are compared by color instead of by hash and
            never match other images.
        threshold: The Hamming distance threshold for similarity.
        log: A function to log messages.

    Returns:
        A tuple containing:
        - A dictionary mapping root paths to the image paths in their group.
        - A dictionary mapping image paths to their integer hashes.
    """
    log("Comparing images...")
    int_hashes = {path: int(h, 16) for path, h in hashes.items()}

    # Images with the same hash or color always stay together and are compared once.
    paths_by_hash = defaultdict(list)
    paths_by_color = defaultdict(list)
    for path, int_hash in int_hashes.items():
        if path in flat_colors:
            paths_by_color[flat_colors[path].tobytes()].append(path)
        else:
            paths_by_hash[int_hash].append(path)

    colors = [flat_colors[paths[0]] for paths in paths_by_color.values()]
    roots = {
        **_choose_roots(
            list(paths_by_hash.values()),
            _similar_hash_pairs(list(paths_by_hash), threshold),
        ),
        **_choose_roots(list(paths_by_color.values()), _similar_color_pairs(colors)),
    }

    groups = defaultdict(list)
    for path in hashes:
        groups[roots[path]].append(path)

    return groups, int_hashes


def _generate_report(report_data):
    """Logs the similarity report.

    Args:
        report_data: A ReportData object containing report information.
    """
    report_data.log("\n--- Similarity Report ---")
    similar_groups_found = False
    group_count = 0
    for root, group_paths in report_data.groups.items():
        if len(group_paths) > 1:
            similar_groups_found = True
            group_count += 1
            root_hash = report_data.int_hashes[root]

            report_data.log(f"\nGroup {group_count} (Root: {root}):")

            for path in sorted(group_paths):
                path_hash = report_data.int_hashes[path]
                distance = hamming_distance(root_hash, path_hash)
                similarity = 100 - (distance / report_data.hash_bits * 100)
                line = f"- {similarity:.2f}% similar: {path} ({format_size(path)})"
                if path in report_data.exact_copies:
                    line += f" [exact copy of {report_data.exact_copies[path]}]"
                report_data.log(line)

    if not similar_groups_found:
        report_data.log("No similar images found with the current threshold.")

    unique_images = [
        path
        for paths in report_data.groups.values()
        for path in paths
        if len(paths) == 1
    ]

    if report_data.show_unique:
        report_data.log("\n--- Unique Images ---")
        if unique_images:
            for path in sorted(unique_images):
                report_data.log(f"- {path} ({format_size(path)})")
        else:
            report_data.log("No unique images found.")

    report_data.log("\n--- Summary ---")
    report_data.log(f"Total images processed: {report_data.all_images_count}")
    report_data.log(f"Similar groups found: {group_count}")
    report_data.log(f"Exact copies: {len(report_data.exact_copies)}")
    report_data.log(f"Unique images: {len(unique_images)}")


def _save_report(report_data):
    """Writes all lines logged so far to the output file, if one was requested.

    Args:
        report_data: A ReportData object containing report information.
    """
    if report_data.output_path:
        try:
            with open(report_data.output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(report_data.report_lines))
            report_data.log(f"\nReport saved to {report_data.output_path}")
        except OSError as e:
            report_data.log(f"\nError writing report to {report_data.output_path}: {e}")


def main():
    """Finds and groups similar images in a directory."""
    parser = _get_argument_parser()
    args = parser.parse_args()

    validated_args = _validate_and_prepare_args(args)
    if not validated_args:
        return

    target_directory, extensions, exclude_paths, output_path, move_dir = validated_args

    report_lines = []

    def log(line: str = ""):
        print(line)
        report_lines.append(line)

    log("Finding images...")
    image_paths = list(
        find_images(
            target_directory,
            extensions=extensions,
            exclude_paths=exclude_paths,
        )
    )
    if not image_paths:
        log("No images found.")
        return

    exact_copies = _find_exact_copies(image_paths)
    hashes, flat_colors = _calculate_hashes(
        image_paths, exact_copies, args.hash_size, args.highfreq_factor, log
    )

    groups, int_hashes = _group_images_by_similarity(
        hashes, flat_colors, args.threshold, log
    )

    report_data = ReportData(
        groups=groups,
        int_hashes=int_hashes,
        hash_bits=args.hash_size**2,
        exact_copies={
            path: original for path, original in exact_copies.items() if path in hashes
        },
        all_images_count=len(hashes),
        show_unique=args.show_unique,
        output_path=output_path,
        report_lines=report_lines,
        log=log,
    )
    _generate_report(report_data)

    # Save last so the report includes the moves, even if moving is interrupted.
    try:
        if move_dir:
            _move_similar_groups(groups, move_dir, log)
    finally:
        _save_report(report_data)
