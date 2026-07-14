from __future__ import annotations

import hashlib


def stable_seed(root_seed: int, *parts: object) -> int:
    """Derive an order-independent legacy NumPy seed from labeled parts."""

    payload = "|".join([str(root_seed), *(str(part) for part in parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
