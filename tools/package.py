"""Build dist/z_picker.zip for Krita's Tools > Scripts > Import Python Plugin from File.

    python3 tools/package.py

The archive holds z_picker.desktop and the z_picker/ folder (code, shaders, meshes) with the
licence and README added, the layout Krita's importer expects. Python caches are left out.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "pykrita" / "z_picker"
OUT = ROOT / "dist" / "z_picker.zip"


def main():
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(PLUGIN.with_suffix(".desktop"), "z_picker.desktop")
        for path in sorted(PLUGIN.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                z.write(path, "z_picker/" + path.relative_to(PLUGIN).as_posix())
        z.write(ROOT / "LICENSE", "z_picker/LICENSE")
        z.write(ROOT / "README.md", "z_picker/README.md")
    print("%s (%.1f MB)" % (OUT.relative_to(ROOT), OUT.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
