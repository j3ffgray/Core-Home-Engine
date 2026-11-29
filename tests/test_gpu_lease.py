"""gpu.lease: heavy GPU steps take turns, wait for free memory, and give up clearly. No torch needed."""

from __future__ import annotations

import asyncio

import pytest

from chs_server import gpu
from chs_server.errors import ChsError


def run(coro):
    return asyncio.run(coro)


def test_leases_take_turns_in_order():
    order: list[str] = []

    async def step(name: str, hold: float):
        async with gpu.lease(name, 1.0) as info:
            assert info["holder"] == name
            order.append(f"{name}+")
            await asyncio.sleep(hold)
            order.append(f"{name}-")

    async def go():
        first = asyncio.create_task(step("a", 0.1))
        await asyncio.sleep(0.01)
        rest = [asyncio.create_task(step(n, 0.02)) for n in ("b", "c")]
        await asyncio.sleep(0.02)
        leases = gpu.current_leases()
        assert [(x["holder"], x["state"]) for x in leases] == [("a", "active"), ("b", "waiting"), ("c", "waiting")]
        await asyncio.gather(first, *rest)
        assert gpu.current_leases() == []

    run(go())
    assert order == ["a+", "a-", "b+", "b-", "c+", "c-"]


def test_lease_timeout_and_cancel():
    async def go():
        async with gpu.lease("long", 1.0):
            with pytest.raises(ChsError) as e:
                async with gpu.lease("impatient", 1.0, timeout_s=0.1):
                    pass
            assert e.value.code == "gpu_busy" and e.value.status_code == 503 and "long" in e.value.message
            waiter = asyncio.create_task(_take("cancelled"))
            await asyncio.sleep(0.02)
            assert [x["holder"] for x in gpu.current_leases()] == ["long", "cancelled"]
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert [x["holder"] for x in gpu.current_leases()] == ["long"]
        # an error inside a lease gives it back
        with pytest.raises(RuntimeError):
            async with gpu.lease("broken", 1.0):
                raise RuntimeError("oops")
        async with gpu.lease("after", 1.0, timeout_s=0.5):
            assert gpu.current_leases()[0]["holder"] == "after"

    async def _take(name):
        async with gpu.lease(name, 1.0):
            pass

    run(go())


def test_lease_waits_for_memory(monkeypatch):
    free = {"gb": 2.0}

    async def fake_free():
        return free["gb"]

    monkeypatch.setattr(gpu, "free_gpu_gb", fake_free)

    async def go():
        with pytest.raises(ChsError) as e:
            async with gpu.lease("big", 8.0, timeout_s=0.3):
                pass
        assert e.value.code == "gpu_busy" and "8.0 GB" in e.value.message and "2.0 GB" in e.value.message
        assert gpu.current_leases() == []

        async def free_up():
            await asyncio.sleep(0.2)
            free["gb"] = 10.0

        asyncio.create_task(free_up())
        async with gpu.lease("big", 8.0, timeout_s=5) as info:
            assert info["free_gb"] == 10.0

    run(go())


def test_no_torch_means_no_memory_check():
    async def go():
        if await gpu.free_gpu_gb() is not None:
            pytest.skip("this machine has PyTorch with CUDA")
        async with gpu.lease("anything", 1000.0, timeout_s=0.2) as info:
            assert info["free_gb"] is None

    run(go())


def test_memory_wait_starts_its_own_clock(monkeypatch):
    """Time spent waiting for a turn doesn't eat into the time allowed for memory to come free."""
    free = {"gb": 1.0}

    async def fake_free():
        return free["gb"]

    monkeypatch.setattr(gpu, "free_gpu_gb", fake_free)

    async def go():
        async def hold():
            async with gpu.lease("first", 0.0):
                await asyncio.sleep(0.3)

        async def free_later():
            await asyncio.sleep(0.7)  # 0.3 s queue + 0.4 s memory: more than 0.5 in all, less than 0.5 each
            free["gb"] = 10.0

        first = asyncio.create_task(hold())
        asyncio.create_task(free_later())
        await asyncio.sleep(0.01)
        async with gpu.lease("second", 5.0, timeout_s=0.5) as info:
            assert info["free_gb"] == 10.0
        await first

    run(go())


def test_gpu_index(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert gpu.gpu_index() == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    assert gpu.gpu_index() == 0
