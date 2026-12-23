import io
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch


class _TeeStream:
    """Duplicate stdout to both console and an in-memory buffer."""

    def __init__(self, primary: io.TextIOBase, buffer: io.StringIO):
        self.primary = primary
        self.buffer = buffer

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.buffer.write(data)
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.buffer.flush()


class ExperimentMDLogger:
    """Lightweight Markdown experiment logger (sanitized: logs only relative script names)."""

    def __init__(
        self,
        exp_name: str,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        log_dir: Optional[Path] = None,
    ):
        root = Path(__file__).resolve().parent.parent
        self.log_dir = Path(log_dir) if log_dir is not None else (root / "outputs" / "logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.exp_name = exp_name
        self.config = config or {}
        self.tags = list(tags) if tags else []
        self.start_time = 0.0
        self.sections: List[str] = []
        self.summary_metrics: Dict[str, Any] = {}
        self._buf: Optional[io.StringIO] = None
        self._orig_stdout: Optional[io.TextIOBase] = None
        self.md_path: Optional[Path] = None

    def _flush_console_block(self) -> None:
        if self._buf is not None:
            txt = self._buf.getvalue().strip()
            if txt:
                self.sections.append(f"```text\n{txt}\n```\n")
            self._buf.truncate(0)
            self._buf.seek(0)

    def __enter__(self) -> "ExperimentMDLogger":
        self.start_time = time.time()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.md_path = self.log_dir / f"{ts}_{self.exp_name}.md"
        self._buf = io.StringIO()
        self._orig_stdout = sys.stdout
        sys.stdout = _TeeStream(self._orig_stdout, self._buf)
        return self

    def log_section(self, title: str) -> None:
        self._flush_console_block()
        self.sections.append(f"## {title}\n")

    def log_table(self, title: str, headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        self._flush_console_block()
        lines = [f"### {title}\n"]
        lines.append("| " + " | ".join(str(h) for h in headers) + " |")
        lines.append("| " + " | ".join(":---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        lines.append("")
        self.sections.append("\n".join(lines))

    def register_summary(self, metrics: Dict[str, Any]) -> None:
        self.summary_metrics.update(metrics)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._flush_console_block()
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout

        elapsed = time.time() - self.start_time
        status = "SUCCESS" if exc_type is None else f"FAILED ({exc_type.__name__}: {exc_val})"
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        script_name = Path(sys.argv[0]).name if sys.argv else "unknown.py"

        md: List[str] = [
            f"# Experiment Log: {self.exp_name}\n",
            f"- **Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Tags**: " + (" ".join(f"`{t}`" for t in self.tags) if self.tags else "`default`"),
            f"- **Script**: `{script_name}`",
            f"- **PyTorch**: `{torch.__version__}` | **Device**: `{gpu_name}`\n",
        ]

        if self.config:
            md.append("## Configuration\n")
            md.append("| Parameter | Value |")
            md.append("| :--- | :--- |")
            for k, v in self.config.items():
                md.append(f"| `{k}` | {v} |")
            md.append("")

        md.extend(self.sections)

        if self.summary_metrics:
            md.append("## Summary Metrics\n")
            md.append("| Metric | Value |")
            md.append("| :--- | :--- |")
            for k, v in self.summary_metrics.items():
                md.append(f"| `{k}` | {v} |")
            md.append("")

        md.append("---")
        md.append(f"- **Status**: `{status}`")
        md.append(f"- **Elapsed**: {elapsed:.2f} s ({elapsed / 60.0:.2f} min)\n")

        if self.md_path is not None:
            self.md_path.write_text("\n".join(md), encoding="utf-8", newline="\n")
