from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from lxml import etree
from PIL import Image


DOCUMENT_XML = "word/document.xml"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"

FIGURES = {
    "word/media/image1.png": {
        "size": (2000, 1166),
        "docpr_id": "2",
        "descr": (
            "Diagram of the exposure-qualified controlled comparison between direct XLM-R-ML "
            "and MY-TourXLM-R-ML v2 on the grouped supervised split; historical unlabelled-text "
            "exposure and sensitivity checks are reported separately."
        ),
    },
    "word/media/image2.png": {
        "size": (1500, 900),
        "docpr_id": "3",
        "descr": (
            "Architecture of the final v2 research and deployment workflow, separating the "
            "exposure-qualified controlled claim from the deployed no-complaint gate and "
            "multi-label topic pipeline."
        ),
    },
    "word/media/image3.png": {
        "size": (1440, 1600),
        "docpr_id": "4",
        "descr": (
            "Live browser screenshot of the final v2 Streamlit review intelligence lab showing "
            "a trilingual input, complaint-gate decision, validation-frozen threshold, selected "
            "multi-label topics, topic probabilities, and reliability summary."
        ),
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def copy_entry(source: ZipFile, target: ZipFile, info: ZipInfo, data: bytes) -> None:
    replacement = ZipInfo(info.filename, date_time=info.date_time)
    replacement.compress_type = ZIP_DEFLATED
    replacement.comment = info.comment
    replacement.extra = info.extra
    replacement.internal_attr = info.internal_attr
    replacement.external_attr = info.external_attr
    replacement.create_system = info.create_system
    target.writestr(replacement, data)


def validate_png(path: Path, expected_size: tuple[int, int]) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != expected_size:
            raise ValueError(
                f"Expected {expected_size[0]}x{expected_size[1]} PNG at {path}; "
                f"found {image.format} {image.size}."
            )
    return path.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description="Replace the three final thesis presentation figures.")
    parser.add_argument("docx", type=Path)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--architecture", type=Path, required=True)
    parser.add_argument("--screenshot", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()

    docx = args.docx.resolve()
    backup = args.backup.resolve()
    if not docx.is_file():
        raise FileNotFoundError(docx)

    source_paths = {
        "word/media/image1.png": args.comparison.resolve(),
        "word/media/image2.png": args.architecture.resolve(),
        "word/media/image3.png": args.screenshot.resolve(),
    }
    replacement_data = {
        media: validate_png(source_paths[media], details["size"])
        for media, details in FIGURES.items()
    }

    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(docx, backup)

    with tempfile.NamedTemporaryFile(
        prefix=docx.stem + "_",
        suffix=".docx",
        dir=docx.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)

    try:
        replaced: set[str] = set()
        updated_alt: set[str] = set()
        with ZipFile(docx, "r") as source, ZipFile(temp_path, "w") as target:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename in replacement_data:
                    data = replacement_data[info.filename]
                    replaced.add(info.filename)
                elif info.filename == DOCUMENT_XML:
                    root = etree.fromstring(data)
                    for media, details in FIGURES.items():
                        nodes = root.xpath(
                            f"//wp:docPr[@id='{details['docpr_id']}']",
                            namespaces={"wp": WP_NS},
                        )
                        if len(nodes) != 1:
                            raise ValueError(
                                f"Expected one docPr {details['docpr_id']} for {media}; found {len(nodes)}."
                            )
                        nodes[0].set("descr", details["descr"])
                        updated_alt.add(media)
                    data = etree.tostring(
                        root,
                        xml_declaration=True,
                        encoding="UTF-8",
                        standalone=True,
                    )
                copy_entry(source, target, info, data)

        if replaced != set(FIGURES) or updated_alt != set(FIGURES):
            raise ValueError("Not every final figure and accessibility description was replaced.")

        with ZipFile(temp_path, "r") as check:
            for media, expected in replacement_data.items():
                if check.read(media) != expected:
                    raise ValueError(f"Embedded media does not match source: {media}")
            etree.fromstring(check.read(DOCUMENT_XML))

        os.replace(temp_path, docx)
    finally:
        temp_path.unlink(missing_ok=True)

    print(f"Updated: {docx}")
    print(f"Backup: {backup}")
    print(f"DOCX SHA-256: {sha256(docx)}")
    for media, path in source_paths.items():
        print(f"{media}: {sha256(path)}")


if __name__ == "__main__":
    main()
