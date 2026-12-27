"""Check built distributions, including a source build without Node.js on PATH.

Examples:
    Run the package checks on a directory containing built distributions:

        python tests/check_package.py dist
"""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ASSETS = (
    "src/anymol/static/molstar.js",
    "src/anymol/static/molstar.css",
    "src/anymol/_molstar_names.json",
)
REMOVED_ASSETS = (
    "anymol/static/player.js",
    "anymol/static/controls.css",
)
MARKERS = ("src/anymol/py.typed",)
LICENSES = ("LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/LICENSE.molstar")
SDIST_REQUIRED = (
    "js/molstar.ts",
    "js/tools/build.mjs",
    "js/tools/esbuild-plugins.mjs",
    "js/tools/molstar-names.mjs",
    "js/tools/third-party-notices.mjs",
)


def wheel_files(path):
    """Read packaged assets and license files, keyed by their source path."""
    with zipfile.ZipFile(path) as wheel:
        names = set(wheel.namelist())
        for removed in REMOVED_ASSETS:
            assert removed not in names, f"Obsolete asset packaged in wheel: {removed}"
        for marker in MARKERS:
            rel = marker.removeprefix("src/")
            assert rel in names, f"Missing wheel marker file: {rel}"
        (dist_info,) = {
            name.split("/")[0]
            for name in names
            if name.split("/")[0].endswith(".dist-info")
        }
        files = {name: wheel.read(name.removeprefix("src/")) for name in ASSETS}
        for name in LICENSES:
            files[name] = wheel.read(f"{dist_info}/licenses/{name}")
        return files


def _check_base_import(wheel_path: Path, scratch: Path) -> None:
    """Verify base anymol imports cleanly without NumPy, MDAnalysis, MDTraj, or Plotly."""
    site = scratch / "wheel-site"
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(site)
    code = (
        "import sys; "
        "sys.modules['numpy'] = None; "
        "sys.modules['MDAnalysis'] = None; "
        "sys.modules['mdtraj'] = None; "
        "sys.modules['plotly'] = None; "
        f"sys.path.insert(0, {str(site)!r}); "
        "from anymol import LinkedView, MolView, __version__; "
        "from anymol.types import Representation, SelectionDict; "
        "v = MolView(pdb_id='1qyn'); "
        "assert v._source == {'kind': 'pdb', 'id': '1qyn'}"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def check_package(dist, *, offline=False):
    uv_bin = shutil.which("uv") if offline else None
    (sdist,) = dist.glob("*.tar.gz")
    (wheel,) = dist.glob("*.whl")
    expected = wheel_files(wheel)
    assert all(expected.values()), "Packaged files must not be empty"
    for name in ASSETS:
        if name.endswith((".js", ".css")):
            assert b"sourceMappingURL=data:" not in expected[name], (
                f"Dev inline sourcemap leaked into packaged asset: {name}"
            )

    with tempfile.TemporaryDirectory(prefix="anymol-package-") as temporary:
        root = Path(temporary)
        with tarfile.open(sdist) as archive:
            archive_names = set(archive.getnames())
            (prefix,) = {name.split("/")[0] for name in archive_names}
            assert not any(
                "__marimo__" in name
                or "__pycache__" in name
                or name.startswith(f"{prefix}/vscode/")
                for name in archive_names
            ), "Cache or VS Code extension files must not be packaged in Python sdist"
            for required in SDIST_REQUIRED:
                assert f"{prefix}/{required}" in archive_names, (
                    f"Missing required sdist file: {required}"
                )
            for marker in MARKERS:
                assert f"{prefix}/{marker}" in archive_names, (
                    f"Missing sdist marker: {marker}"
                )
            for name in expected:
                source = archive.extractfile(f"{prefix}/{name}")
                assert source is not None, f"Missing source distribution file: {name}"
                assert source.read() == expected[name], f"Files differ: {name}"
            archive.extractall(root, filter="data")

        no_node_path = root / "empty-path"
        no_node_path.mkdir()
        env = dict(os.environ, PATH=str(no_node_path))
        env.pop("HATCH_BUILD_NO_HOOKS", None)
        env.pop("HATCH_JUPYTER_BUILDER_SKIP_NPM", None)
        rebuilt = root / "rebuilt"
        build_cmd = (
            [
                uv_bin,
                "build",
                "--offline",
                "--wheel",
                "--out-dir",
                str(rebuilt),
                str(root / prefix),
            ]
            if uv_bin
            else [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(rebuilt),
                str(root / prefix),
            ]
        )
        subprocess.run(build_cmd, env=env, check=True)
        (rebuilt_wheel,) = rebuilt.glob("*.whl")
        assert wheel_files(rebuilt_wheel) == expected
        _check_base_import(rebuilt_wheel, root)

    print("Wheel and source files match; source distribution builds without Node.js.")


if __name__ == "__main__":
    check_package(
        Path(sys.argv[1]).resolve(),
        offline="--offline" in sys.argv[2:],
    )
