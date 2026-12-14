"""VLM backends: a Hugging Face model in-process, or a vLLM server over HTTP.

Both offer ``generate`` (one request: images + prompt), ``generate_many``
(several independent requests, which the vLLM backend sends concurrently so
the server can batch them) and ``chat`` (a multi-turn conversation, used by
the defect agent). Chat messages are ``{"role", "content"}`` with content a
string or a list of ``{"type": "text", "text"}`` and ``{"type": "image",
"image": PIL.Image}`` items.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image


def generate_many(vlm, requests: list[dict]) -> list[tuple[str, list[tuple[int, int]]]]:
    """Run ``vlm.generate(**request)`` for every request, in order; concurrently
    if the backend supports it."""
    if hasattr(vlm, "generate_many"):
        return vlm.generate_many(requests)
    return [vlm.generate(**request) for request in requests]


def _qwen_input_sizes(processor, images, grid) -> list[tuple[int, int]]:
    # Qwen-style processors resize images to a grid of patches; boxes refer
    # to that resized image, not to the image we passed in.
    patch = getattr(getattr(processor, "image_processor", None), "patch_size", None)
    if grid is None or patch is None:
        return [image.size for image in images]
    return [(int(w) * patch, int(h) * patch) for _, h, w in grid.tolist()]


class VLM:
    def __init__(self, model_id: str):
        # Imported here so the rest of the package works without a GPU stack.
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype="auto", device_map="auto"
        )
        self.model.eval()

    def generate(
        self,
        images: list[Image.Image],
        prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        thinking: bool = False,
    ) -> tuple[str, list[tuple[int, int]]]:
        """Return the generated text and the (width, height) of each image as the
        model saw it, which is the coordinate frame of any boxes it outputs."""
        text, inputs = self._run(
            _single_turn(images, prompt, system_prompt), max_new_tokens, temperature, thinking
        )
        return text, _qwen_input_sizes(self.processor, images, inputs.get("image_grid_thw"))

    def chat(self, messages: list[dict], max_new_tokens: int = 1024, temperature: float = 0.0,
             thinking: bool = False) -> str:
        return self._run(messages, max_new_tokens, temperature, thinking)[0]

    def _run(self, messages, max_new_tokens, temperature, thinking):
        images, template = [], []
        for message in messages:
            items = []
            for item in _content(message):
                if item["type"] == "image":
                    images.append(item["image"])
                    items.append({"type": "image"})
                else:
                    items.append({"type": "text", "text": item["text"]})
            template.append({"role": message["role"], "content": items})
        # enable_thinking is read by Qwen3/3.5 chat templates and ignored by others.
        text = self.processor.apply_chat_template(
            template, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt")
        inputs = inputs.to(self.model.device)

        sampling = (
            {"do_sample": True, "temperature": temperature}
            if temperature > 0
            else {"do_sample": False}
        )
        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, **sampling
            )
        new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip(), inputs


def _content(message: dict) -> list[dict]:
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _single_turn(images, prompt, system_prompt) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    content = [{"type": "image", "image": image} for image in images]
    messages.append({"role": "user", "content": [*content, {"type": "text", "text": prompt}]})
    return messages


def _data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class OpenAIVLM:
    """Client for an OpenAI-compatible server such as ``vllm serve``.

    The model's own processor is loaded (no weights) to compute the image size
    the model sees, which ``input_pixels`` boxes refer to; vLLM resizes images
    with the same processor. Requests bypass HTTP proxies, since the server
    runs on the same node.
    """

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:8000/v1",
        concurrency: int = 16,
        timeout: float = 1800,
        api_key: str = "EMPTY",
        processor="auto",
    ):
        self.model_id = model_id
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.concurrency = concurrency
        self.timeout = timeout
        self.api_key = api_key
        if processor == "auto":
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(model_id)
        self.processor = processor
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _input_sizes(self, images) -> list[tuple[int, int]]:
        if self.processor is None:
            return [image.size for image in images]
        out = self.processor.image_processor(images=images, return_tensors="np")
        return _qwen_input_sizes(self.processor, images, out.get("image_grid_thw"))

    def _post(self, payload: dict) -> dict:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        for attempt in range(3):
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:1000].decode(errors="replace")
                raise RuntimeError(f"VLM server returned {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def generate(
        self,
        images: list[Image.Image],
        prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        thinking: bool = False,
    ) -> tuple[str, list[tuple[int, int]]]:
        text = self.chat(_single_turn(images, prompt, system_prompt), max_new_tokens, temperature, thinking)
        return text, self._input_sizes(images)

    def chat(self, messages: list[dict], max_new_tokens: int = 1024, temperature: float = 0.0,
             thinking: bool = False) -> str:
        converted = []
        for message in messages:
            if isinstance(message["content"], str):
                converted.append(message)
                continue
            converted.append({"role": message["role"], "content": [
                {"type": "image_url", "image_url": {"url": _data_url(item["image"])}}
                if item["type"] == "image" else item
                for item in message["content"]
            ]})
        response = self._post(
            {
                "model": self.model_id,
                "messages": converted,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                # Read by Qwen3/3.5 chat templates and ignored by others.
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
        )
        return (response["choices"][0]["message"].get("content") or "").strip()

    def generate_many(self, requests: list[dict]) -> list[tuple[str, list[tuple[int, int]]]]:
        if len(requests) <= 1:
            return [self.generate(**request) for request in requests]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda request: self.generate(**request), requests))
