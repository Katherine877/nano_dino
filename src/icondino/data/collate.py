from __future__ import annotations

from typing import Any


def collate_icon(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Simple collate function for placeholder samples.

    Replace with torch tensor collation when real data adapter is implemented.
    """
    return {
        "batch_size": len(batch),
        "samples": batch,
    }
