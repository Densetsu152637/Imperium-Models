"""Container execution of model-written code. There is no host path: when no container runtime answers, the code
checks refuse to run and the item is scored "not run" (fail closed).

One `docker run` per script, with: --network none, --read-only root, only the item's temp directory mounted read-write,
no host home or secrets, memory, CPU and pids limits, a non-root user, all capabilities dropped, a wall timeout, and the
named container killed (so no process survives) when the timeout hits. The image is pinned by digest."""
import os
import pathlib
import subprocess
import uuid

# python:3.13-slim; repository digest as pulled by Docker. Override only with another digest-pinned reference.
IMAGE = os.environ.get("R1_SANDBOX_IMAGE", "python@sha256:d98cc29d3266e535dd9da1099688d9cb3ca4753813571e071763d17725460962")
CLI = os.environ.get("R1_CONTAINER_CLI", "docker")  # which container binary to call; there is no switch that runs code on the host
LIMITS = ["--network", "none", "--read-only", "--tmpfs", "/tmp:rw,noexec,size=64m", "--memory", "512m", "--memory-swap", "512m",
          "--cpus", "1", "--pids-limit", "64", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534"]
NOT_RUN = "NOT RUN: "
SENTINEL = "R1START"

if not IMAGE.split("@")[-1].startswith("sha256:"):
    raise RuntimeError("the sandbox image must be pinned by digest")


def _run(args, timeout):
    return subprocess.run([CLI] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def available():
    """True only when the runtime answers and the pinned image is present locally (no implicit pull)."""
    try:
        if _run(["info", "--format", "{{.ServerVersion}}"], 20).returncode != 0:
            return False
        return _run(["image", "inspect", IMAGE, "--format", "{{.Id}}"], 20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_label():
    """Label shared by every container one checker process starts; the runner sweeps by it when the checker ends."""
    return os.environ.get("R1_RUN_LABEL", "local")


def sweep(label=None):
    """Remove every container carrying the run label (running or not). Safe to call when nothing is left."""
    label = label or run_label()
    try:
        ids = _run(["ps", "-aq", "--filter", f"label=r1-check={label}"], 30).stdout.split()
        if ids:
            _run(["rm", "-f", *ids], 60)
    except (OSError, subprocess.TimeoutExpired):
        pass


def run_py(workdir, script, timeout, tail=300, stdin_text=None):
    """Run `python script` in the container with workdir mounted at /w. `timeout` is the wall budget in seconds: it is
    enforced INSIDE the container (`timeout -s KILL`, so the work dies even if the checker that started it is killed) and
    again from outside (the named container is killed). `script` may be `-` with the program in stdin_text, which keeps
    that program out of the mounted filesystem. Returns (exit code, output tail); the code is None on timeout (137 inside).
    NOT RUN (RuntimeError) is decided only by the runner's own preflight or by the start sentinel being absent, never by
    the program's exit code."""
    if not available():
        raise RuntimeError(NOT_RUN + "no container runtime or pinned image; code checks refuse to run on the host")
    name = "r1-" + uuid.uuid4().hex[:12]
    mount = str(pathlib.Path(workdir).resolve())
    inner = f"echo {SENTINEL}; exec timeout -s KILL {int(timeout)} python -E -s {script}"
    cmd = [CLI, "run", "--rm", "--name", name, "--label", f"r1-check={run_label()}", *(["-i"] if stdin_text is not None else []), *LIMITS,
           "-v", f"{mount}:/w:rw", "-w", "/w", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0", IMAGE, "sh", "-c", inner]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = proc.communicate(stdin_text, timeout=timeout + 40)
    except subprocess.TimeoutExpired:
        for a in (["kill", name], ["rm", "-f", name]):
            try:
                _run(a, 30)
            except (OSError, subprocess.TimeoutExpired):
                pass
        proc.kill()
        proc.communicate()
        return None, "timeout"
    finally:
        sweep()
    if SENTINEL not in out:  # the container never started the command: a runtime failure, whatever the exit code says
        raise RuntimeError(NOT_RUN + "container did not start: " + out[-200:].strip())
    out = out.replace(SENTINEL + chr(10), "", 1).replace(SENTINEL + chr(13) + chr(10), "", 1)
    return (None if proc.returncode == 137 else proc.returncode), out[-tail:]
