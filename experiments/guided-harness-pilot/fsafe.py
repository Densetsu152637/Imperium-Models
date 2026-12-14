"""Link-safe file walking: never follow symlinks, Windows junctions or other reparse points out of a workspace.
An agent can create a junction (`mklink /J`, no admin needed) pointing at host directories; copying or hashing through
it would pull host files into checks. Such entries are skipped (refused), not followed."""
import os
import pathlib
import stat

REPARSE = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT


def is_link(path):
    p = pathlib.Path(path)
    try:
        if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
            return True
        st = os.lstat(p)
        return bool(getattr(st, "st_file_attributes", 0) & REPARSE) or stat.S_ISLNK(st.st_mode)
    except OSError:
        return True


def safe_files(root):
    """Yield (absolute path, posix relative path) of regular files under root, skipping every link or reparse point and
    anything whose resolved path leaves root."""
    root = pathlib.Path(root)
    base = root.resolve()
    for cur, dirs, files in os.walk(root, followlinks=False):
        cur_p = pathlib.Path(cur)
        dirs[:] = sorted(d for d in dirs if not is_link(cur_p / d))
        for f in sorted(files):
            p = cur_p / f
            if is_link(p):
                continue
            try:
                r = p.resolve()
            except OSError:
                continue
            if base != r and base not in r.parents:
                continue
            yield p, p.relative_to(root).as_posix()
