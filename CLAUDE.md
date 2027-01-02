# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Dependencies live in `venv/`; the system `python3` does not have them.

```bash
source venv/bin/activate
pip install -e ".[dev]"

# Run
image-similarity-checker /path/to/images [--threshold 5] [--show-unique] [--output report.txt]

# Lint: must score >= 8.0
pylint $(git ls-files '*.py') --fail-under=8.0

# Tests (stdlib unittest)
python -m unittest
python -m unittest tests.test_image_similarity_checker.MoveTest.test_rejects_invalid_destinations

# SonarQube scan: runs the tests for coverage, then uploads. Commit first: the project version is the HEAD short SHA.
# Needs SONAR_HOST_URL and SONAR_TOKEN (env, ./.env.sonar or ~/.config/sonarqube/env).
scripts/sonar.sh
```

The tests mostly drive `main()` through `run_cli` on generated images. CI (`.github/workflows/pylint.yml`) runs the tests, then pylint, on Python 3.11-3.14.

## Architecture

A single-command CLI. All logic is in `image_similarity_checker/cli.py`; `constants.py` and `data_classes.py` next to it hold only the default extension list and the `ReportData` namedtuple. `pyproject.toml` defines the `image-similarity-checker` command and is the only place for dependencies. `main()` runs a linear pipeline:

1. `_validate_and_prepare_args` prints an error and returns `None` on invalid input (`main` then just returns, so the exit code is still 0). Otherwise it returns a positional tuple that `main` unpacks.
2. `find_images` walks the tree, pruning excluded directories.
3. `_find_exact_copies` maps redundant copies to the first file with the same SHA-256, reading only files that share their size with another.
4. `_calculate_hashes` computes a DCT-based pHash per image as a hex string in a thread pool, after `_normalize_image` applied EXIF orientation and flattened transparency. Exact copies reuse the result of the first file. Unreadable images are logged and skipped, so "Total images processed" counts hashed images, not found ones.
5. `_group_images_by_similarity` compares every pair (O(n²)) of distinct integer hashes, then assigns images to roots greedily, starting with the image that has the most similar images.
6. `_generate_report` logs the report.
7. `_move_similar_groups` runs only with `--move-to`, and must stay after the report, which reads file sizes from the original paths.
8. `_save_report` writes everything logged so far to `--output`. It runs last (in a `finally`) so the file includes the moves.

Things that are easy to miss:

- Every group member is within `--threshold` of the group's root, but two members can be further apart. A "unique" image can still be similar to a non-root member of a group.
- Flat images (no brightness detail) have a meaningless pHash. They get a placeholder hash and an entry in `flat_colors`, are compared by color, and never match other images.
- `groups` includes singletons (the unique images); anything consuming it must filter on `len(paths) > 1`.
- Output goes through the `log` closure in `main`, which prints and also appends to `report_lines`. Use `log` rather than `print` for anything that belongs in the saved report.
- `--exclude` paths resolve relative to the target directory, while `--output` and `--move-to` resolve relative to the current directory. The `--move-to` directory is automatically added to the exclusions, so it is rejected if it is the target directory or one of its parents.

## Constraints

- Keep `Pillow>=13.0.0`: it fixes vulnerabilities triggered by crafted image files, and this tool opens every image it scans. This is also why Python 3.11 is the minimum version.
- `pillow-heif` decodes HEIC/HEIF and also parses untrusted files, so keep it current too; versions before 1.3.0 have a known out-of-bounds read. AVIF is decoded by Pillow itself.
- `README.md` documents each CLI option; update it when flags or report output change.
- The GitHub repo has no `kind/*` or `priority/*` labels, only the GitHub defaults plus `refactor`.
