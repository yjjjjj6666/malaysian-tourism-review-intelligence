from __future__ import annotations

import sys
from pathlib import Path

import uno
from com.sun.star.beans import PropertyValue


def property_value(name: str, value: object) -> PropertyValue:
    prop = PropertyValue()
    prop.Name = name
    prop.Value = value
    return prop


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: refresh_docx_indexes.py <document.docx>")
    path = Path(sys.argv[1]).resolve()
    local_context = uno.getComponentContext()
    resolver = local_context.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", local_context
    )
    context = resolver.resolve(
        "uno:socket,host=127.0.0.1,port=2002;urp;StarOffice.ComponentContext"
    )
    desktop = context.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", context)
    document = desktop.loadComponentFromURL(
        uno.systemPathToFileUrl(str(path)),
        "_blank",
        0,
        (property_value("Hidden", True), property_value("UpdateDocMode", 3)),
    )
    if document is None:
        raise RuntimeError(f"LibreOffice could not open {path}")
    print(f"Loaded {path}", flush=True)
    indexes = document.getDocumentIndexes()
    for index in range(indexes.getCount()):
        indexes.getByIndex(index).update()
    print(f"Updated {indexes.getCount()} document indexes", flush=True)
    document.store()
    print("Stored document", flush=True)
    document.dispose()
    print(f"Finished {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
