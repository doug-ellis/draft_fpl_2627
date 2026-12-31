"""Long-running scripts, run one at a time in their own process, whichever page starts them."""
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# Set on Fly.io, which has no scraper, little memory, and a disk that is wiped at every restart.
HOSTED = bool(os.environ.get("FPL_HOSTED"))


@dataclass
class Step:
    label: str
    args: list  # arguments for Python, starting with the script
    cwd: Path | None = None
    check: Callable[[], str | None] | None = None  # returns a reason not to run this step
    progress: Callable[[float], tuple[int, int] | None] | None = None  # start time -> (done, total)


@dataclass
class Job:
    kind: str = ""  # which page's job it is or was: "board" or "data"
    running: bool = False
    exit_code: int | None = None
    stopped: bool = False
    label: str = ""
    started: float = 0.0
    step_started: float = 0.0
    lines: list = field(default_factory=list)
    _step: Step | None = None
    _process: subprocess.Popen | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self, kind, steps):
        """Returns False if something is already running."""
        with self._lock:
            if self.running:
                return False
            self.kind, self.running, self.exit_code, self.stopped, self.lines = kind, True, None, False, []
            self.started = self.step_started = time.time()
            self.label = steps[0].label
        threading.Thread(target=self._run, args=(steps,), daemon=True).start()
        return True

    def _run(self, steps):
        code = 1
        try:
            for step in steps:
                problem = step.check() if step.check else None
                if problem:
                    self.lines.append(f"STOPPED before {step.label.lower()}: {problem}")
                    code = 1
                    break
                self.label, self._step, self.step_started = step.label, step, time.time()
                code = self._run_step(step)
                if code or self.stopped:
                    break
        except Exception as e:  # anything unexpected must still end the job and be shown
            self.lines.append(f"{type(e).__name__}: {e}")
            code = 1
        finally:
            self.exit_code, self._step, self._process, self.running = code, None, None, False

    def _run_step(self, step):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with self._lock:
            if self.stopped:
                return 1
            self._process = subprocess.Popen([sys.executable, *map(str, step.args)], cwd=step.cwd, env=env, text=True,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                             encoding="utf-8", errors="replace")
        for line in self._process.stdout:
            self.lines.append(line.rstrip())
        return self._process.wait()

    def stop(self):
        """Ends the running script and anything it started."""
        with self._lock:
            if not self.running or self.stopped:
                return
            self.stopped = True
            process = self._process
        if process and process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            else:
                process.kill()
        self.lines.append("Stopped by you.")

    def progress(self):
        step = self._step
        return step.progress(self.step_started) if step and step.progress else None


job = Job()
