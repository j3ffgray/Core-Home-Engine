"""Minimal ClefServer client: REST, batch, and a WebSocket session.

    python examples/client.py                       # localhost:8080
    python examples/client.py http://192.168.1.50:8080 --api-key secret

Uses httpx and websockets, both installed with ClefServer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx
import websockets

QUESTIONS = {
    "topic": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing": "Invoices, refunds", "technical": "Bugs, errors, outages", "other": "Anything else"},
    },
    "outage": {"type": "noul", "instructions": "Does the customer report that a service is down?"},
    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today", "Right now"]},
}


def show(answers: dict) -> None:
    for qid, a in answers.items():
        if a["type"] == "noul":
            print(f"  {qid:<8} P(true)={a['noul']:.3f}" + (f"  decision={a['decision']}" if "decision" in a else ""))
        elif a["type"] == "choice":
            print(f"  {qid:<8} {a['choice']} ({a['confidence']:.3f})")
        else:
            print(f"  {qid:<8} score={a['score']:.2f}  most likely: {max(a['probabilities'], key=a['probabilities'].get)}")


def rest_examples(base: str, headers: dict) -> None:
    with httpx.Client(base_url=base, headers=headers, timeout=60) as client:
        health = client.get("/health").json()
        print(f"server: {health['model']} state={health['state']} mock={health['mock']}")

        # 1. Friendly endpoint with per-request settings.
        r = client.post(
            "/v1/decide",
            json={
                "context": "Checkout has been failing for every customer for the last hour.",
                "questions": QUESTIONS,
                "settings": {"threshold": 0.5},
            },
        )
        r.raise_for_status()
        data = r.json()
        print(f"\n/v1/decide  ({data['timing']['total_ms']} ms server, {data['usage']['input_tokens']} tokens)")
        show(data["answers"])

        # 2. Jev/SystemOne-compatible body, same shape as Cloudflare's hosted API.
        r = client.post(
            "/v1/systemone",
            json={"model": "clef-flash", "state": {"invoice": {"total": 1250, "status": "unpaid"}},
                  "questions": {"large": {"type": "noul", "instructions": "Is the total above 1000 USD?"}}},
        )
        r.raise_for_status()
        print("\n/v1/systemone")
        show(r.json()["answers"])

        # 3. Batch: many contexts in one call; the server batches them on the GPU.
        tickets = ["Refund my last invoice please", "API returns 500 on every call", "How do I change my avatar?"]
        r = client.post(
            "/v1/decide/batch",
            json={"items": [{"id": f"t{i}", "context": t, "questions": QUESTIONS} for i, t in enumerate(tickets)]},
        )
        r.raise_for_status()
        print("\n/v1/decide/batch")
        for item in r.json()["results"]:
            print(f"  {item['id']}: topic={item['answers']['topic']['choice']}  batch_size={item['timing']['batch_size']}")


async def ws_example(base: str, api_key: str | None) -> None:
    url = base.replace("http", "ws", 1) + "/v1/ws" + (f"?api_key={api_key}" if api_key else "")
    async with websockets.connect(url, max_size=64 * 1024 * 1024) as ws:
        hello = json.loads(await ws.recv())
        print(f"\nWebSocket session {hello['session_id']} (model state: {hello['state']})")

        async def call(msg: dict) -> dict:
            await ws.send(json.dumps(msg))
            while True:  # skip unsolicited 'status' events
                reply = json.loads(await ws.recv())
                if reply.get("id") == msg.get("id"):
                    if reply["type"] == "error":
                        raise RuntimeError(reply["error"])
                    return reply

        # Push questions once, then stream context and decide repeatedly.
        await call({"type": "questions.set", "id": "q", "questions": QUESTIONS})
        lines = ["Hi, quick question about my plan.", "Actually checkout just stopped working.", "Customers are getting 502 errors!"]
        for n, line in enumerate(lines):
            await call({"type": "context.append", "id": f"c{n}", "context": line})
            started = time.perf_counter()
            decision = await call({"type": "decide", "id": f"d{n}"})
            rtt = (time.perf_counter() - started) * 1000
            print(f"after {line!r}  ({rtt:.1f} ms round trip)")
            show(decision["answers"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", nargs="?", default="http://localhost:8080")
    parser.add_argument("--api-key")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    rest_examples(base, headers)
    asyncio.run(ws_example(base, args.api_key))


if __name__ == "__main__":
    main()
