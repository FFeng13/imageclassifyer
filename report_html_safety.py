"""Safety helpers for values embedded in generated HTML reports."""
import json
from pathlib import Path
from typing import Any


HTML_ESCAPE_JS = r"""function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        "\"": "&quot;",
        "'": "&#39;"
    })[char]);
}"""


def json_for_inline_script(value: Any) -> str:
    """Serialize JSON without allowing values to close or alter a script element."""
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (
        serialized.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )


def local_file_uri(path: str | Path) -> str:
    """Return a properly percent-encoded file URI for a local image path."""
    return Path(path).expanduser().absolute().as_uri()
