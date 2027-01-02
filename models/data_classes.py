"""
Data classes for the image similarity checker.
"""
from collections import namedtuple

ReportData = namedtuple(
    "ReportData",
    [
        "groups",
        "int_hashes",
        "hash_bits",
        "exact_copies",
        "all_images_count",
        "show_unique",
        "output_path",
        "report_lines",
        "log",
    ],
)
