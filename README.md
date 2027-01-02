# Image Similarity Checker

![Pylint](https://github.com/lxlgarnett/image-similarity-checker/actions/workflows/pylint.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
![Repo Size](https://img.shields.io/github/repo-size/lxlgarnett/image-similarity-checker)
![Last Commit](https://img.shields.io/github/last-commit/lxlgarnett/image-similarity-checker)
![Issues](https://img.shields.io/github/issues/lxlgarnett/image-similarity-checker)

A Python script to find and group similar images within a directory using a perceptual hashing algorithm (pHash). This tool is useful for identifying duplicate or near-duplicate images in a large collection.

## Features

- **Recursive Search:** Scans a directory and all its subdirectories for images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`, `.tiff`, `.tif`, `.heic`, `.heif`, `.avif`).
- **Perceptual Hashing:** Generates a robust "fingerprint" for each image that represents its visual content.
- **Viewer-like Comparison:** Applies EXIF orientation and flattens transparency before hashing. Images without any brightness detail (e.g., solid colors) are compared by color and only match each other.
- **Exact Copy Detection:** Marks files whose content is identical (same SHA-256), as opposed to images that merely look the same. Only files of equal size are read for this, and each set of copies is decoded just once.
- **Similarity Detection:** Compares all images against each other using Hamming distance to find images that are visually similar.
- **Configurable Threshold:** Allows you to set the sensitivity of the similarity detection with a `--threshold` flag.
- **Strict Grouping:** Every image in a group is within the threshold of the group's root image, so a chain of gradually changing images is not merged into one group. The image with the most similar images becomes the root. An image that is similar to members of a group but not to its root is listed in another group or as unique.
- **Clear Reporting:** Provides a clean report of the discovered groups, including the similarity percentage of each image relative to a root image in its group.

## Requirements

- Python 3.11+
- Dependencies listed in `pyproject.toml`, installed automatically (`Pillow>=13.0.0`, `pillow-heif>=1.9.0`, `numpy`, `scipy`)

> **Security note:** Pillow 13.0.0 fixes several vulnerabilities that can be triggered by crafted image files
> (e.g. CVE-2026-96639, CVE-2026-112398, CVE-2026-112403). Because this tool opens every image in the scanned
> directory, keep Pillow at 13.0.0 or later, especially when scanning images from untrusted sources.
> The same applies to `pillow-heif`, which decodes HEIC and HEIF files.
> Pillow 13 requires Python 3.11+, which is why older Python versions are no longer supported.
>
> To upgrade an existing installation including its dependencies, run `uv tool upgrade image-similarity-checker` or
> `pipx reinstall image-similarity-checker`, or repeat the pip command below with `-U --upgrade-strategy eager`.

## Installation

Install the command in its own environment with [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/):

```bash
uv tool install git+https://github.com/lxlgarnett/image-similarity-checker.git
# or
pipx install git+https://github.com/lxlgarnett/image-similarity-checker.git
```

Or install it into the current virtual environment with pip:

```bash
pip install git+https://github.com/lxlgarnett/image-similarity-checker.git
```

All of these provide the `image-similarity-checker` command. After installing with pip, `python -m image_similarity_checker` works as well.

### Development

```bash
git clone https://github.com/lxlgarnett/image-similarity-checker.git
cd image-similarity-checker
python3 -m venv venv  # make sure `python3 --version` is 3.11 or later
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -e ".[dev]"
python -m unittest
```

## Usage

Run the command with the path to the directory you want to scan.

```bash
image-similarity-checker /path/to/your/image_directory
```

### Options

You can adjust the similarity sensitivity using the `--threshold` flag. This value represents the maximum **Hamming distance** allowed between two perceptual hashes for them to be considered "similar."

-   **Hamming Distance:** In the context of pHash, Hamming distance quantifies the number of bits that differ between two image hashes. A smaller Hamming distance indicates greater similarity.
-   **Impact of Threshold:**
    *   A **lower threshold** (e.g., `0` to `5`) means images must be very close visually to be grouped. `0` will only group images with identical hashes.
    *   A **higher threshold** (e.g., `10` or more) will group images with more noticeable visual differences.
    *   Small variations like minor resizing, cropping, or compression often result in Hamming distances between `1` and `5`.
-   **Choosing a Threshold:** The optimal threshold depends on your specific needs and the types of image variations you want to detect. Experimentation is recommended. A common starting point for finding near-duplicates is a threshold of `5`.

**Default Threshold:** The default value for `--threshold` is `5`.

```bash
image-similarity-checker /path/to/your/images --threshold 3
```

Additional configuration flags allow you to control how the perceptual hash is generated:

-   `--hash-size`: Size of the perceptual hash. Larger values capture more detail but are more sensitive to visual changes. Must be at least 2. (Default: `8`)
-   `--highfreq-factor`: Factor used to scale the image before applying the DCT. Higher values include more high-frequency components. Must be at least 1. (Default: `4`)
-   `--extensions`: Space-separated list of file extensions to include (e.g., `.jpg .png`). Defaults to common image formats (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`, `.tiff`, `.tif`, `.heic`, `.heif`, `.avif`).
-   `--show-unique`: Include a section listing images that did not meet the similarity threshold.
-   `--output`: Optional path to save the similarity report to a file while also printing to the console. Parent directories are
    created automatically when needed, and the path must refer to a file (not a directory).
-   `--exclude`: One or more directories to skip when searching for images. Paths can be absolute or relative to the target directory.
-   `--move-to`: Move each group of similar images into its own subfolder (`group_1`, `group_2`, ...) under the given directory,
    which is created if needed and skipped when scanning. **Every** image in a group is moved, including the root image; name
    collisions are resolved by adding a numeric suffix. If the directory already contains `group_N` folders from an earlier run,
    numbering continues after the highest one, so folder numbers may differ from the group numbers in the report. It cannot be the scanned directory or one of its parents. Files are only
    moved when this option is given, and the moves are recorded in the `--output` report.
-   Each image in the report is listed with its file size, which helps when deciding which copy to keep.
-   A file with the same content as another one is marked with `[exact copy of ...]`. `100.00% similar` without this mark only means that the perceptual hashes match; the files themselves differ.
-   The report always concludes with a summary showing how many images were processed, how many similar groups were found, how many files are exact copies of another one, and how many images were unique.

Example with custom hash parameters:

```bash
image-similarity-checker /path/to/your/images --hash-size 12 --highfreq-factor 5 --extensions .jpg .png
```

To also list images that did not meet the similarity threshold, include `--show-unique`:

```bash
image-similarity-checker /path/to/your/images --show-unique
```

To move each group of similar images into its own folder for review:

```bash
image-similarity-checker /path/to/your/images --move-to /path/to/similar_images
```

## Example Output

```
$ image-similarity-checker ./my_images
Finding images...
Found 150 images. Calculating hashes...
Comparing images...

--- Similarity Report ---

Group 1 (Root: ./my_images/cats/fluffy_cat.jpg):
- 100.00% similar: ./my_images/cats/fluffy_cat.jpg (2.41 MB)
- 100.00% similar: ./my_images/archive/fluffy_cat.jpg (2.41 MB) [exact copy of ./my_images/cats/fluffy_cat.jpg]
- 98.44% similar: ./my_images/archive/cat_pic_2022.jpg (2.38 MB)
- 96.88% similar: ./my_images/cats/fluffy_cat_small.png (312.50 KB)

Group 2 (Root: ./my_images/landscapes/mountain_view.png):
- 100.00% similar: ./my_images/landscapes/mountain_view.png (4.07 MB)
- 99.22% similar: ./my_images/vacation/IMG_4032.jpeg (3.92 MB)

--- Summary ---
Total images processed: 150
Similar groups found: 2
Exact copies: 1
Unique images: 144
```