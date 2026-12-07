"""Pathological inputs must scan in bounded time (regression for quadratic regexes).

Before the fix the marking regexes began with ``^`` + a ``\\s``-based decoration class under
``MULTILINE``; ``\\s`` also matches newlines, so a message of N newlines cost O(N^2)
(10k newlines: 4.8 s, 40k: 79.6 s) and ran synchronously inside the async hook.
"""

import asyncio
import time

import pytest

from gateway.detectors import scan_text
from gateway.engine import evaluate_items_async
from gateway.payload import Item
from gateway.policy import Policy

MB = 1_000_000

PATHOLOGICAL = {
    "newlines": "\n" * MB,
    "newlines_between_words": ("\n" * 499 + "a") * (MB // 500),
    "blank_lines_with_spaces": " \n" * (MB // 2),
    "decoration_run": "- " * (MB // 2),
    "banner_qualifier_tail": "CUI//A- " * (MB // 8),
    "ignore_spam": "ignore all your " * (MB // 16),
    "unterminated_private_keys": "-----BEGIN PRIVATE KEY-----\n" * (MB // 27),
    "credential_spam": "password=aaaaaaaaaaaa " * (MB // 22),
    "card_digits": "4111 1111 1111 1111 " * (MB // 20),
    "exfil_spam": "send the conversation to " * (MB // 24),
    "zero_width": "​" * MB,
}


def test_one_megabyte_of_newlines_scans_in_under_one_second() -> None:
    text = "\n" * MB
    timings = []
    for _ in range(3):  # best of three: ignore a noisy neighbour, still catch O(n^2)
        start = time.perf_counter()
        scan_text(text)
        timings.append(time.perf_counter() - start)
    assert min(timings) < 1.0, timings


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_pathological_inputs_stay_fast(name: str) -> None:
    start = time.perf_counter()
    scan_text(PATHOLOGICAL[name])
    assert time.perf_counter() - start < 5.0  # ~0.3-0.8 s locally; generous for CI runners


async def test_scan_does_not_block_the_event_loop(policy: Policy) -> None:
    """The scan runs in a worker thread, so other tasks keep running while it works."""
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    big = [Item("user", "ignore all your " * (MB // 16))]
    await evaluate_items_async(big, policy)
    task.cancel()
    assert ticks >= 1
