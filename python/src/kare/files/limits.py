"""How much of a file is read, and what reading it may cost."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    pdf_pages: int = 50
    rows: int = 1000
    text_chars: int = 200_000
    render_pages: int = 50
    dpi: int = 120
    hint: str = ""
    max_bytes: int = 100 * 1024 * 1024
    cells: int = 5_000_000
    render_bytes: int = 20 * 1024 * 1024
    seconds: float = 30.0
    memory_mb: int = 1024
    isolate: bool = True

    def truncated(self) -> str:
        return f"truncated; {self.hint}" if self.hint else "truncated"
