"""Send image + prompt requests to an OpenAI-compatible API (e.g. TUM Morpheus).

Design:
- Asynchronous: up to `concurrency` requests run at the same time, which is
  much faster than one after another.
- Resumable: every answer is appended to a JSON Lines file the moment it
  arrives. If the run stops (crash, Ctrl+C, network), rerunning skips all
  requests that already have a successful answer.
- Transparent: each saved record contains the request metadata, the raw
  model output, token counts, latency and any error.
"""

import asyncio
import base64
import json
import time

from openai import AsyncOpenAI
from tqdm import tqdm


def encode_image(path):
    """Read a PNG and return it as a base64 data URL, the format the API expects."""
    with open(path, "rb") as file:
        data = base64.b64encode(file.read()).decode("ascii")
    return f"data:image/png;base64,{data}"


def load_finished_ids(output_path):
    """IDs of requests that already have a successful answer in the output file."""
    if not output_path.exists():
        return set()
    finished = set()
    with open(output_path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["error"] is None:
                finished.add(record["query_id"])
    return finished


async def ask_model(client, request, model, inference, max_retries):
    """Send one request; retry with growing waits on errors (rate limits, timeouts).

    Returns the request dict extended with the model's answer (or the error).
    """
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": encode_image(request["image_path"])}},
            {"type": "text", "text": request["prompt"]},
        ],
    }]
    # Qwen3.x "thinks" before answering by default. VGCure asks for direct
    # answers without reasoning, so we switch thinking off (vLLM option).
    extra_body = {}
    if inference.get("disable_thinking"):
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}

    error = None
    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=inference["temperature"],
                max_tokens=inference["max_tokens"],
                seed=inference.get("seed"),
                extra_body=extra_body,
            )
            choice = response.choices[0]
            return {
                **request,
                "model": model,
                "raw_response": choice.message.content,
                # With thinking on, vLLM returns the reasoning trace separately
                # (field name differs between versions); None when thinking is off.
                "reasoning": (getattr(choice.message, "reasoning_content", None)
                              or getattr(choice.message, "reasoning", None)),
                "finish_reason": choice.finish_reason,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "latency_seconds": round(time.perf_counter() - start, 2),
                "error": None,
            }
        except Exception as exc:  # any API/network error: wait and retry
            error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                await asyncio.sleep(2 ** attempt * 3)  # 3 s, 6 s, 12 s, ...

    return {**request, "model": model, "raw_response": None, "reasoning": None,
            "finish_reason": None,
            "prompt_tokens": None, "completion_tokens": None, "latency_seconds": None,
            "error": error}


async def run_queries(requests, output_path, model, api_key, base_url, inference,
                      concurrency=8, max_retries=3, timeout_seconds=120, limit=None):
    """Query all requests that are not finished yet and append results to output_path.

    limit: query at most this many of the unfinished requests (for quick speed tests).
    """
    finished = load_finished_ids(output_path)
    todo = [request for request in requests if request["query_id"] not in finished]
    print(f"{len(requests)} requests, {len(finished)} already done, {len(todo)} to query.")
    if limit is not None:
        todo = todo[:limit]
        print(f"Limit: querying only {len(todo)} of them now.")
    print(f"Concurrency: {concurrency} parallel requests. Ctrl+C stops safely; rerun to continue.")
    if not todo:
        return

    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds,
                         max_retries=0)  # we handle retries ourselves
    semaphore = asyncio.Semaphore(concurrency)  # limits parallel requests
    failures = 0

    with open(output_path, "a", encoding="utf-8") as file, tqdm(total=len(todo)) as progress:

        async def worker(request):
            nonlocal failures
            async with semaphore:
                record = await ask_model(client, request, model, inference, max_retries)
            # Only one coroutine runs at a time in asyncio, so writing needs no lock.
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            failures += record["error"] is not None
            # Live status on the progress bar: successes, failures, last latency or error.
            last = (f"{record['latency_seconds']}s" if record["error"] is None
                    else record["error"].split(":")[0])
            progress.set_postfix(ok=progress.n + 1 - failures, failed=failures, last=last)
            progress.update()

        await asyncio.gather(*(worker(request) for request in todo))

    await client.close()
    print(f"Done. Failed requests: {failures} (rerun the script to retry them).")
