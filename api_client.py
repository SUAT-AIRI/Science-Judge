from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import requests


MAX_IMAGE_BYTES = 20 * 1024 * 1024


class ApiClient:
    """Minimal client for OpenAI-compatible multimodal APIs."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_mode: str = "chat",
        timeout: int = 120,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("An API key is required.")
        if not model:
            raise ValueError("A model name is required.")
        if timeout <= 0:
            raise ValueError("timeout must be positive.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if api_mode not in {"chat", "responses"}:
            raise ValueError("api_mode must be 'chat' or 'responses'.")

        self.api_key = api_key
        self.model = model
        self.base_url = _validated_base_url(base_url)
        self.api_mode = api_mode
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str | Path] = (),
        *,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        timeout: int | None = None,
    ) -> str:
        payload = self._payload(
            system_prompt,
            user_prompt,
            image_paths,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self._endpoint(),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout or self.timeout,
                    allow_redirects=False,
                )
                response.raise_for_status()
                data = response.json()
                if "error" in data:
                    error = data["error"]
                    code = error.get("code") if isinstance(error, dict) else None
                    suffix = f" ({code})" if code else ""
                    raise RuntimeError(f"API returned an error{suffix}.")
                return _response_text(data).strip()
            except (
                requests.RequestException,
                KeyError,
                ValueError,
                RuntimeError,
            ) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)

        raise RuntimeError(
            f"API request failed after {self.max_retries} attempts"
        ) from last_error

    def _endpoint(self) -> str:
        if self.api_mode == "responses":
            if self.base_url.endswith("/responses"):
                return self.base_url
            return f"{self.base_url}/responses"
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _payload(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str | Path],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        if self.api_mode == "responses":
            content = [{"type": "input_text", "text": user_prompt}]
            content.extend(
                {
                    "type": "input_image",
                    "image_url": _image_data_uri(Path(path)),
                }
                for path in image_paths
            )
            payload = {
                "model": self.model,
                "instructions": system_prompt,
                "input": [{"role": "user", "content": content}],
                "max_output_tokens": max_tokens,
            }
            if temperature > 0:
                payload["temperature"] = temperature
            return payload

        user_content: str | list[dict]
        if image_paths:
            user_content = [{"type": "text", "text": user_prompt}]
            user_content.extend(
                {
                    "type": "image_url",
                    "image_url": {"url": _image_data_uri(Path(path))},
                }
                for path in image_paths
            )
        else:
            user_content = user_prompt
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }


def _validated_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value != value.strip() or "\\" in value or any(char.isspace() for char in value):
        raise ValueError("The API base URL contains invalid whitespace or separators.")
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("The API base URL must be an absolute HTTPS URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "The API base URL must not contain credentials, a query, or a fragment."
        )
    return value


def _image_data_uri(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image exceeds the {MAX_IMAGE_BYTES}-byte safety limit: {path}"
        )
    mime_type = mimetypes.guess_type(path.name)[0]
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Unsupported image type: {path.suffix}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _response_text(data: dict) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str):
        return output_text
    if isinstance(data.get("output"), list):
        parts = []
        for item in data["output"]:
            if not isinstance(item, dict):
                continue
            for part in item.get("content", []):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
        if parts:
            return "".join(parts)
    content = data["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    raise ValueError("The API response does not contain text content.")
