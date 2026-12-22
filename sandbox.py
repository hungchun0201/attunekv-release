from __future__ import annotations

import ast
import math
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import List, Tuple

_IMPORTS = "from typing import *\nimport math\n"


MAX_PROCESSES = 16
MAX_AGGREGATE_MEMORY_BYTES = 536870912
_POLL_INTERVAL_S = 0.05


def _namespace_of(pid) -> str:
    try:
        return os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        return ""


def _live_namespace_members(namespace: str) -> List[int]:
    return [pid for pid in _namespace_members(namespace) if not _is_zombie(pid)]


def _is_zombie(pid) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            return handle.read().rpartition(b")")[2].split()[0] == b"Z"
    except (OSError, IndexError):
        return False


def _namespace_members(namespace: str) -> List[int]:
    if not namespace:
        return []
    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        if _namespace_of(entry) == namespace:
            members.append(int(entry))
    return members


def _aggregate_memory(pids) -> int:
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for pid in pids:
        pss = _proportional_set_size(pid)
        if pss is not None:
            total += pss
            continue
        try:
            with open(f"/proc/{pid}/statm", "rb") as handle:
                total += int(handle.read().split()[1]) * page
        except (OSError, IndexError, ValueError):
            continue
    return total


def _proportional_set_size(pid):
    try:
        with open(f"/proc/{pid}/smaps_rollup", "rb") as handle:
            for line in handle:
                if line.startswith(b"Pss:"):
                    return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        return None
    return None


class SandboxUnavailable(RuntimeError):
    pass


_PREFLIGHT_PROBE = """
import json, os, resource, sys

def can_fork():
    \"\"\"Whether a snippet may create a process at all, which the graded solutions are allowed to do.\"\"\"
    try:
        child = os.fork()
    except OSError:
        return False
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    return True

print(json.dumps(dict(
    python=sys.version,
    interpreter=sys.executable,
    memory_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
    file_bytes=resource.getrlimit(resource.RLIMIT_FSIZE)[0],
    processes=resource.getrlimit(resource.RLIMIT_NPROC)[0],
    can_fork=can_fork(),
)))
"""


def sandbox_preflight() -> dict:
    import json
    backend = os.environ.get("MAS_CODE_SANDBOX")
    if backend == "unsafe-host":
        print("WARNING: MAS_CODE_SANDBOX=unsafe-host: model-generated code will run on this machine with no isolation",
              file=sys.stderr, flush=True)
        return {"backend": "unsafe-host", "network": "host (no isolation)"}
    if backend != "bwrap":
        raise RuntimeError("evaluation code execution requires MAS_CODE_SANDBOX=bwrap (bubblewrap must be installed); "
                           "MAS_CODE_SANDBOX=unsafe-host runs model-generated code on this machine with no isolation")
    ok, output, _kind = _run_snippet(_PREFLIGHT_PROBE, 5)
    if not ok:
        raise RuntimeError(f"code sandbox preflight failed: {output}")
    info = json.loads(output)
    if info['memory_bytes'] != 536870912 or info['file_bytes'] != 1048576:
        raise RuntimeError(f"sandbox resource contract differs: {info}")
    if not info.get('can_fork'):
        raise RuntimeError(f"the sandbox cannot create a process, so forking solutions would be graded wrong: {info}")
    return {"backend": "bwrap", "network": "isolated namespace",
            "program_allowance": {"sampled_max_processes": MAX_PROCESSES,
                                  "sampled_max_aggregate_memory_bytes": MAX_AGGREGATE_MEMORY_BYTES,
                                  "memory_measure": "proportional set size, falling back to resident set "
                                                    "size wherever a usable PSS is unavailable - no "
                                                    "smaps_rollup, unreadable, malformed, or carrying no "
                                                    "Pss line",
                                  "sampling_interval_s": _POLL_INTERVAL_S,
                                  "measured_by": "the harness outside the sandbox, over the program's pid "
                                                 "namespace",
                                  "hard_bound": False},
            **info}


def _run_snippet(code: str, timeout: float):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "snippet.py"
        path.write_text(code, encoding="utf-8")
        if os.environ.get("MAS_CODE_SANDBOX") == "bwrap":
            info = Path(td) / "bwrap-info.json"
            stage = Path(td) / "execution-stage.txt"
            command = ["bwrap",
                       "--unshare-all", "--die-with-parent", "--cap-drop", "ALL", "--new-session",
                       "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp",
                       "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
                       "--ro-bind", "/lib64", "/lib64", "--dev", "/dev",
                       "--tmpfs", "/tmp", "--chdir", "/tmp", "--ro-bind", str(path), "/snippet.py",
                       "--info-fd", "{info_fd}",
                       "/usr/bin/prlimit", "--as=536870912", "--fsize=1048576",
                       f"--cpu={math.ceil(timeout)}", "--nofile=64", "--",
                       "/usr/bin/python3", "-I", "-c", _LAUNCHER, "{stage_fd}", "/snippet.py", _PRELUDE]
            with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr, \
                    open(info, "w+") as info_handle, open(stage, "w+") as stage_handle:
                argv = [part.replace("{info_fd}", str(info_handle.fileno()))
                            .replace("{stage_fd}", str(stage_handle.fileno())) for part in command]
                try:
                    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                                            stdout=stdout, stderr=stderr, start_new_session=True,
                                            pass_fds=(info_handle.fileno(), stage_handle.fileno()),
                                            env={"PATH": "/usr/bin:/bin"})
                except OSError as exc:
                    raise SandboxUnavailable(f"the grading sandbox could not be started: {exc}") from exc
                overrun, namespace = _watch_allowance(proc, info, timeout)
                stdout.seek(0); stderr.seek(0)
                out = stdout.read(1048576).decode(errors="replace")
                err = stderr.read(1048576).decode(errors="replace")
            return _grade(overrun, namespace, _execution_stage(stage), proc.returncode, out, err)
        if os.environ.get("MAS_CODE_SANDBOX") != "unsafe-host":
            raise SandboxUnavailable("model-generated code runs only inside the bubblewrap sandbox "
                                     "(MAS_CODE_SANDBOX=bwrap); MAS_CODE_SANDBOX=unsafe-host runs it on this machine "
                                     "with no isolation, for development only")
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            proc = subprocess.Popen([sys.executable, str(path)], stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, cwd=td, start_new_session=True)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return False, "TIMEOUT", "timeout"
            stdout.seek(0); stderr.seek(0)
            out = stdout.read(1048576).decode(errors="replace")
            err = stderr.read(1048576).decode(errors="replace")
        if proc.returncode == 0:
            return True, out.strip(), "passed"
        return False, (err.strip().splitlines() or ["error"])[-1][:300], "failed"


_PRELUDE = (
    "import os, sys\n"
    "fd = int(sys.argv[1]); target = sys.argv[2]\n"
    "os.write(fd, b'run\\n')\n"
    "os.close(fd)\n"
    "del sys.argv[1:]\n"
    "exec(compile(open(target).read(), target, 'exec'),\n"
    "     {'__name__': '__main__', '__file__': target, '__builtins__': __builtins__})\n"
)

_LAUNCHER = (
    "import os, sys\n"
    "fd = int(sys.argv[1]); target = sys.argv[2]; prelude = sys.argv[3]\n"
    "read_end, write_end = os.pipe()\n"
    "child = os.fork()\n"
    "if child == 0:\n"
    "    os.close(read_end)\n"
    "    try:\n"
    "        os.set_inheritable(fd, True)\n"
    "        os.execv(sys.executable, [sys.executable, '-I', '-c', prelude, str(fd), target])\n"
    "    except OSError as exc:\n"
    "        os.write(write_end, str(exc.errno).encode())\n"
    "    os._exit(127)\n"
    "os.close(write_end)\n"
    "failure = os.read(read_end, 64)\n"
    "if failure:\n"
    "    os.write(fd, b'execfail ' + failure + b'\\n')\n"
    "    sys.exit(70)\n"
    "_, status = os.waitpid(child, 0)\n"
    "if os.WIFSIGNALED(status):\n"
    "    os.write(fd, ('signal %d\\n' % os.WTERMSIG(status)).encode())\n"
    "    sys.exit(128 + os.WTERMSIG(status))\n"
    "os.write(fd, ('exit %d\\n' % os.WEXITSTATUS(status)).encode())\n"
    "sys.exit(os.WEXITSTATUS(status))\n"
)


def _execution_stage(stage: Path):
    try:
        lines = [ln.strip() for ln in stage.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return False, None
    started, ending = False, None
    for line in lines:
        head, _, rest = line.partition(" ")
        if head == "execfail":
            if started or ending:
                return started, ("untrusted", line)
            return False, ("execfail", rest)
        if head == "run":
            if ending:
                return started, ("untrusted", line)
            started = True
        elif head in ("exit", "signal") and rest.isdigit():
            if not started:
                return started, ("untrusted", line)
            if ending is None:
                ending = (head, int(rest))
    return started, ending


def _reported_namespace(info: Path) -> str:
    import json
    try:
        reported = json.loads(info.read_text() or "{}")
    except (OSError, ValueError):
        return ""
    inode = reported.get("pid-namespace")
    return f"pid:[{inode}]" if inode else ""


def _watch_allowance(proc, info: Path, timeout: float):
    import time
    deadline = time.monotonic() + timeout + 2
    namespace = ""
    while True:
        namespace = namespace or _reported_namespace(info)
        if proc.poll() is not None:
            return None, namespace or _reported_namespace(info)
        if time.monotonic() > deadline:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "timeout", namespace or _reported_namespace(info)
        if namespace:
            members = _live_namespace_members(namespace)
            if len(members) > MAX_PROCESSES:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return (f"the program exceeded its sampled allowance of {MAX_PROCESSES} processes "
                        f"(reached {len(members)})"), namespace
            used = _aggregate_memory(members)
            if used > MAX_AGGREGATE_MEMORY_BYTES:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return (f"the program exceeded its sampled allowance of {MAX_AGGREGATE_MEMORY_BYTES} bytes of "
                        f"memory across its processes (reached {used})"), namespace
        time.sleep(_POLL_INTERVAL_S)


def _grade(overrun, namespace: str, stage, returncode, out: str, err: str):
    if not namespace:
        raise SandboxUnavailable(
            "the grading sandbox never reported a namespace, so nothing establishes that the program "
            f"ran{' before the wall clock ran out' if overrun == 'timeout' else ''}: {err[:500]}")
    started, ending = stage
    if ending and ending[0] == "untrusted":
        raise SandboxUnavailable(
            "the grading entry's report is not a sequence it can produce, so nothing on that channel may be "
            f"believed ({ending[1]!r})")
    if ending and ending[0] == "execfail":
        raise SandboxUnavailable(
            f"the grading entry could not start the program (errno {ending[1]}), so it was never graded")
    if not started:
        raise SandboxUnavailable(
            "the sandbox was created but the grading entry never reported starting the program, so the entry "
            f"or the interpreter did not run{' before the wall clock ran out' if overrun == 'timeout' else ''}"
            f": {err[:500]}")
    if overrun == "timeout":
        return False, "TIMEOUT", "timeout"
    if overrun is not None:
        return False, overrun, "allowance"
    if ending is None:
        raise SandboxUnavailable(
            "the grading entry was stopped before it could report how the program ended, so no outcome of the "
            f"program was established (sandbox status {returncode}): {err[:500]}")
    kind, value = ending
    expected = value if kind == "exit" else 128 + value
    if returncode is not None and returncode != expected:
        raise SandboxUnavailable(
            f"the grading entry reported {kind} {value} while the sandbox exited {returncode}; the two "
            "disagree, so no outcome of the program is established")
    if kind == "signal":
        tail = (err.strip().splitlines() or [""])[-1][:240]
        return False, f"the program was killed by signal {value}" + (f": {tail}" if tail else ""), "failed"
    if value == 0:
        return True, out.strip(), "passed"
    return False, (err.strip().splitlines() or ["error"])[-1][:300], "failed"


def _test_program(body: str):
    marker = "MAS-TESTS-COMPLETED-" + secrets.token_hex(8)
    return f"{body}\nprint({marker!r})\n", marker


def _graded(ok: bool, message: str, kind: str, marker: str, out: str):
    if ok and marker not in out:
        return False, "the program exited before its tests ran", "failed"
    return ok, message, kind


def extract_doctest_asserts(prompt: str) -> List[str]:
    lines = [ln.strip() for ln in prompt.split("\n") if ln.strip()]
    results: List[str] = []
    it = iter(lines)
    for line in it:
        if line.startswith(">>>"):
            call = line[4:]
            expected = next(it, None)
            if expected:
                results.append(f"assert {call} == {expected}")
    return results


def run_internal_tests(func: str, tests: List[str], timeout: float = 10) -> Tuple[bool, str, Tuple[bool, ...]]:
    success, failed = [], []
    for t in tests:
        program, marker = _test_program(f"{_IMPORTS}{func}\n{t}")
        ok, out, kind = _run_snippet(program, timeout)
        ok, out, kind = _graded(ok, out, kind, marker, out)
        if ok:
            success.append(t)
        else:
            failed.append(f"{t} # output: {out}")
    feedback = "Tests passed:\n" + "\n".join(success) + "\n\nTests failed:" + "\n" + "\n".join(failed)
    state = tuple(t in success for t in tests)
    return (len(failed) == 0), feedback, state


def execute_code_get_return(code: str, timeout: float = 5):
    wrapped = (
        f"{_IMPORTS}{textwrap.dedent(code)}\n"
        "try:\n    _r = answer() if callable(answer) else answer\nexcept NameError:\n    _r = None\n"
        "print(repr(_r))\n"
    )
    ok, out, _kind = _run_snippet(wrapped, timeout)
    if not ok:
        return f"Error occurred:\n{out}" if out != "TIMEOUT" else f"Timeout (> {timeout}s)"
    return out


def run_unit_tests(code: str, test_code: str, entry_point: str, timeout: float = 30) -> bool:
    tail = f"\n\ncheck({entry_point})\n" if "def check(" in test_code else "\n"
    prog = f"{_IMPORTS}{code}\n\n{test_code}{tail}"
    program, marker = _test_program(prog)
    ok, out, kind = _run_snippet(program, timeout)
    return _graded(ok, out, kind, marker, out)[0]


def grade_program(code: str, test_code: str, entry_point: str, timeout: float = 30) -> dict:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "syntax_valid": False, "timeout": False, "outcome_kind": "failed",
                "test_outcome": f"SyntaxError: {exc.msg}", "candidate": code,
                "isolation": os.environ.get("MAS_CODE_SANDBOX", "none")}
    tail = f"\n\ncheck({entry_point})\n" if "def check(" in test_code else "\n"
    program, marker = _test_program(f"{_IMPORTS}{code}\n\n{test_code}{tail}")
    ok, outcome, kind = _run_snippet(program, timeout)
    ok, outcome, kind = _graded(ok, outcome, kind, marker, outcome)
    return {"passed": ok, "syntax_valid": True, "timeout": kind == "timeout", "outcome_kind": kind,
            "test_outcome": outcome, "candidate": code,
            "isolation": os.environ.get("MAS_CODE_SANDBOX", "none")}
