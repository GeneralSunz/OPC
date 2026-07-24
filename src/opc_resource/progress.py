"""Progress bar abstraction for CLI and Streamlit contexts."""

import math
import sys
import time
from typing import Any, Callable, Optional


class ProgressBar:
    """Abstract progress bar supporting CLI (tqdm) and silent modes.

    Usage:
        with ProgressBar(total=5000, desc="Simulating") as pbar:
            for i in range(5000):
                do_work()
                pbar.update()
    """

    def __init__(
        self,
        total: int = 0,
        desc: str = "",
        unit: str = "it",
        streamlit_placeholder: Any = None,
        streamlit_mode: bool = False,
        silent: bool = False,
    ):
        self.total = total
        self.desc = desc
        self.unit = unit
        self.silent = silent
        self.streamlit_mode = streamlit_mode
        self.streamlit_placeholder = streamlit_placeholder
        self.n = 0
        self._start_time: float = 0.0
        self._tqdm_instance: Any = None

    def __enter__(self):
        self._start_time = time.time()
        if self.silent:
            return self

        # Try tqdm for CLI mode
        if not self.streamlit_mode:
            try:
                from tqdm import tqdm
                self._tqdm_instance = tqdm(
                    total=self.total,
                    desc=self.desc,
                    unit=self.unit,
                    file=sys.stdout,
                    ncols=80,
                )
            except ImportError:
                # Fallback: simple text progress
                self._print_progress(0)
        return self

    def __exit__(self, *args):
        if self._tqdm_instance is not None:
            self._tqdm_instance.close()
        elif not self.silent and not self.streamlit_mode:
            elapsed = time.time() - self._start_time
            print(f"  Done in {elapsed:.1f}s", file=sys.stdout)

    def update(self, n: int = 1):
        """Advance progress by n steps."""
        self.n += n
        if self._tqdm_instance is not None:
            self._tqdm_instance.update(n)
        elif self.streamlit_mode and self.streamlit_placeholder is not None:
            if self.total > 0:
                fraction = min(self.n / self.total, 1.0)
                self.streamlit_placeholder.progress(fraction, text=f"{self.desc} ({self.n}/{self.total})")
        elif not self.silent and not self.streamlit_mode:
            if self.total > 0 and self.n % max(1, self.total // 20) == 0:
                self._print_progress(self.n / self.total)

    def set_description(self, desc: str):
        """Update the description text."""
        self.desc = desc
        if self._tqdm_instance is not None:
            self._tqdm_instance.set_description(desc)

    def _print_progress(self, fraction: float):
        """Simple text-based progress for fallback mode."""
        bar_len = 30
        filled = int(bar_len * fraction)
        bar = "█" * filled + "░" * (bar_len - filled)
        pct = fraction * 100
        print(f"\r  {self.desc}: |{bar}| {pct:4.0f}%", end="", file=sys.stdout)
        if fraction >= 1.0:
            print(file=sys.stdout)


class ProgressManager:
    """Manages multiple nested progress bars for multi-step workflows.

    Usage:
        with ProgressManager() as pm:
            pm.run_step("Simulating", 5000, lambda pbar: do_work(pbar))
    """

    def __init__(self, total_steps: int = 0):
        self.current_step = 0
        self.total_steps = total_steps
        self.silent = False
        self.streamlit_mode = False
        self.streamlit_root: Any = None

    @classmethod
    def cli(cls, total_steps: int = 0) -> "ProgressManager":
        pm = cls(total_steps)
        pm.silent = False
        pm.streamlit_mode = False
        return pm

    @classmethod
    def silent(cls) -> "ProgressManager":
        pm = cls(0)
        pm.silent = True
        return pm

    def run_step(
        self, name: str, total: int, work_fn: Callable[[ProgressBar], Any]
    ) -> Any:
        """Run a single step with its own progress bar."""
        self.current_step += 1
        step_prefix = f"[{self.current_step}/{self.total_steps}]" if self.total_steps else ""
        desc = f"{step_prefix} {name}".strip()

        with ProgressBar(
            total=total,
            desc=desc,
            streamlit_placeholder=self.streamlit_root,
            streamlit_mode=self.streamlit_mode,
            silent=self.silent,
        ) as pbar:
            return work_fn(pbar)
