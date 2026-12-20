#!/usr/bin/env python3
"""Copy ffmpeg, libsndfile, libgomp, and the shared libraries they need.

The runtime image is distroless and has no apk database. Debian's ffmpeg
stack pulled perl, expat, krb5, and speex with no fixed packages. These
Wolfi libraries are the decode fallback soundfile cannot cover.
"""

import os
import shutil
import subprocess

ROOTS = (
    "/usr/bin/ffmpeg",
    "/usr/bin/ffprobe",
    "/usr/lib/libgomp.so.1",
    "/usr/lib/libsndfile.so.1",
)
SKIP_PREFIXES = (
    "libc.so",
    "libm.so",
    "libdl.so",
    "libpthread.so",
    "librt.so",
    "libresolv.so",
    "libnss_",
    "ld-linux",
    "libutil.so",
    "libanl.so",
    "libBrokenLocale",
    "libcrypt.so",
    "libgcc_s.so",
    "libstdc++.so",
)
OUT = "/out"


def skip(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in SKIP_PREFIXES)


def needed(path: str) -> list[str]:
    output = subprocess.check_output(["readelf", "-d", path], text=True, stderr=subprocess.DEVNULL)
    names = []
    for line in output.splitlines():
        if "(NEEDED)" not in line or "[" not in line:
            continue
        names.append(line.split("[", 1)[1].split("]", 1)[0])
    return names


def find_lib(name: str) -> str | None:
    for directory in ("/usr/lib", "/lib", "/usr/lib64", "/lib64"):
        candidate = os.path.join(directory, name)
        if os.path.exists(candidate):
            return candidate
    for dirpath, _dirnames, filenames in os.walk("/usr/lib"):
        if name in filenames:
            return os.path.join(dirpath, name)
    return None


def place(source: str) -> str:
    real = os.path.realpath(source)
    destination = OUT + real
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    if not os.path.exists(destination):
        shutil.copy2(real, destination)
    requested = os.path.abspath(source)
    if requested != real:
        link = OUT + requested
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(os.path.relpath(real, os.path.dirname(requested)), link)
    return real


def main() -> None:
    queue = [path for path in ROOTS if os.path.exists(path)]
    missing = [path for path in ROOTS if not os.path.exists(path)]
    seen: set[str] = set()
    copied: list[str] = []
    while queue:
        current = queue.pop()
        real = place(current)
        if real in seen:
            continue
        seen.add(real)
        copied.append(real)
        if skip(os.path.basename(real)):
            continue
        try:
            libraries = needed(real)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        for name in libraries:
            if skip(name):
                continue
            found = find_lib(name)
            if found is None:
                missing.append(f"{name} (needed by {real})")
                continue
            soname_link = os.path.join(os.path.dirname(os.path.realpath(found)), name)
            if os.path.abspath(found) != soname_link and not os.path.lexists(soname_link):
                os.symlink(os.path.basename(os.path.realpath(found)), soname_link)
            queue.append(found)
            if os.path.lexists(soname_link):
                queue.append(soname_link)
    print(f"copied {len(copied)}")
    if missing:
        print("MISSING")
        print("\n".join(missing))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
