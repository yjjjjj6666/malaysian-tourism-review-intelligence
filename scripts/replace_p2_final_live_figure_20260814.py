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
FIGURE_MEDIA = "word/media/image3.png"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def copy_entry(source: ZipFile, target: ZipFile, info: ZipInfo, data: bytes) -> None:
    replacement = ZipInfo(info.filename, date_time=info.date_time)
    replacement.compress_type = ZIP_DEFLATED
    replacement.comment = info.comment
    replacement.extra = info.extra
    replacement.internal_attr = info.internal_attr
    replacement.external_attr = info.external_attr
    replacement.create_system = info.create_system
    target.writestr(replacement, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("docx", type=Path)
    parser.add_argument("screenshot", type=Path)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()

    docx = args.docx.resolve()
    screenshot = args.screenshot.resolve()
    backup = args.backup.resolve()

    if not docx.is_file() or not screenshot.is_file():
        raise FileNotFoundError("The thesis DOCX and live screenshot must both exist.")

    with Image.open(screenshot) as image:
        if image.format != "PNG" or image.size != (1440, 1600):
            raise ValueError(f"Expected a 1440x1600 PNG; found {image.format} {image.size}.")

    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(docx, backup)

    screenshot_data = screenshot.read_bytes()
    with tempfile.NamedTemporaryFile(
        prefix=docx.stem + "_",
        suffix=".docx",
        dir=docx.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)

    try:
        replaced_media = False
        updated_alt = False
        with ZipFile(docx, "r") as source, ZipFile(temp_path, "w") as target:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename == FIGURE_MEDIA:
                    data = screenshot_data
                    replaced_media = True
                elif info.filename == DOCUMENT_XML:
                    root = etree.fromstring(data)
                    nodes = root.xpath(
                        "//wp:docPr[@id='4']",
                        namespaces={"wp": WP_NS},
                    )
                    if len(nodes) != 1:
                        raise ValueError(f"Expected one Figure 4.2 docPr; found {len(nodes)}.")
                    nodes[0].set(
                        "descr",
                        "Live browser screenshot of the final v2 Streamlit review intelligence lab showing a trilingual input, complaint-gate decision, validation-frozen threshold, selected multi-label topics, topic probabilities, and reliability summary.",
                    )
                    data = etree.tostring(
                        root,
                        xml_declaration=True,
                        encoding="UTF-8",
                        standalone=True,
                    )
                    updated_alt = True
                copy_entry(source, target, info, data)

        if not replaced_media or not updated_alt:
            raise ValueError("The live figure or its accessibility description was not replaced.")

        with ZipFile(temp_path, "r") as check:
            if check.read(FIGURE_MEDIA) != screenshot_data:
                raise ValueError("Embedded Figure 4.2 does not match the live screenshot.")
            etree.fromstring(check.read(DOCUMENT_XML))

        os.replace(temp_path, docx)
    finally:
        temp_path.unlink(missing_ok=True)

    print(f"Updated: {docx}")
    print(f"Backup: {backup}")
    print(f"DOCX SHA-256: {sha256(docx)}")
    print(f"Screenshot SHA-256: {sha256(screenshot)}")


if __name__ == "__main__":
    main()
