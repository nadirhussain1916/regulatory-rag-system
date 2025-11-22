from __future__ import annotations

import logging
from typing import Dict, List, Optional

import httpx

from .utils import AnswerResult

log = logging.getLogger("regulatory_rag.llm")


class LocalLLM:
    """Adapter for Ollama or llama.cpp backends."""

    def __init__(self, config: Dict):
        self.config = config
        self.provider = config["llm"]["provider"]
        self.model = config["llm"]["model"]
        self.params = {
            "temperature": config["llm"]["temperature"],
            "top_p": config["llm"]["top_p"],
            "max_tokens": config["llm"]["max_tokens"],
            "repeat_penalty": config["llm"]["repeat_penalty"],
            "stop": config["llm"].get("stop_sequences", []),
        }
        self.client: Optional[httpx.Client] = None
        self._llama = None
        self._init_backend()

    def _init_backend(self):
        if self.provider == "ollama":
            self.client = httpx.Client(base_url="http://localhost:11434", timeout=60)
        elif self.provider == "llama_cpp":
            from llama_cpp import Llama

            self._llama = Llama(
                model_path=self.model,
                n_ctx=self.config["llm"].get("num_ctx", 8192),
                temperature=self.params["temperature"],
                top_p=self.params["top_p"],
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def generate(self, prompt: str) -> str:
        if self.provider == "ollama":
            import json

            payload = {"model": self.model, "prompt": prompt, **self.params}
            text: List[str] = []
            if self.client is None:
                raise RuntimeError("HTTP client for Ollama backend is not initialized.")
            try:
                with self.client.stream("POST", "/api/generate", json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        if "response" in data:
                            text.append(data["response"])
                        if data.get("done", False):
                            break
            except httpx.HTTPError as err:
                message = (
                    "Unable to contact the Ollama server at http://localhost:11434. "
                    "Make sure Ollama is installed and `ollama serve` is running."
                )
                log.error("%s (%s)", message, err)
                raise RuntimeError(message) from err
            return "".join(text).strip()
        elif self.provider == "llama_cpp":
            output = self._llama(prompt, stop=self.params["stop"], max_tokens=self.params["max_tokens"])
            return output["choices"][0]["text"].strip()
        raise RuntimeError("LLM backend not initialized")
