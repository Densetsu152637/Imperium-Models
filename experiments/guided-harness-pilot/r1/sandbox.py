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


def run_py(workdir, script, timeout, tail=300):
    """Run `python script` in the container with workdir mounted at /w; `timeout` is the wall budget in seconds including
    container start-up. Returns (exit code or None on timeout, output tail). Raises RuntimeError (NOT RUN) with no runtime."""
    if not available():
        raise RuntimeError(NOT_RUN + "no container runtime or pinned image; code checks refuse to run on the host")
    name = "r1-" + uuid.uuid4().hex[:12]
    mount = str(pathlib.Path(workdir).resolve())
    cmd = [CLI, "run", "--rm", "--name", name, *LIMITS, "-v", f"{mount}:/w:rw", "-w", "/w", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-e", "PYTHONHASHSEED=0", IMAGE, "python", "-E", "-s", script]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = proc.communicate(timeout=timeout)
        if proc.returncode in (125, 126, 127):  # the container runtime itself failed: never counts as a result
            raise RuntimeError(NOT_RUN + "container runtime error: " + out[-200:].strip())
        return proc.returncode, out[-tail:]
    except subprocess.TimeoutExpired:
        for a in (["kill", name], ["rm", "-f", name]):
            try:
                _run(a, 30)
            except (OSError, subprocess.TimeoutExpired):
                pass
        proc.kill()
        proc.communicate()
        return None, "timeout"
