import os
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel


class GenerationResult(BaseModel):
    answer: str
    provider: str
    model: str
    usage: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based strictly on the provided context. "
    "If the context does not contain enough information, say so clearly. "
    "Cite your sources by referencing the document ID."
)


class LLMGenerator:
    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        ollama_base_url: str = "http://localhost:11434",
        system_prompt: str | None = None,
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ollama_base_url = ollama_base_url
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = self._create_client()
        return self._client

    def _create_client(self):
        if self.provider == "openai":
            import openai
            return openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif self.provider == "ollama":
            from openai import OpenAI
            return OpenAI(base_url=f"{self.ollama_base_url}/v1", api_key="ollama")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def generate(
        self,
        query: str,
        context_documents: list[dict],
    ) -> GenerationResult:
        context = self._format_context(context_documents)
        user_prompt = self._build_prompt(query, context)

        if self.provider == "openai":
            return self._call_openai(user_prompt)
        elif self.provider == "anthropic":
            return self._call_anthropic(user_prompt)
        elif self.provider == "ollama":
            return self._call_ollama(user_prompt)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _format_context(self, documents: list[dict]) -> str:
        parts = []
        for doc in documents:
            doc_id = doc.get("id", "unknown")
            content = doc.get("content", "")
            source = doc.get("metadata", {}).get("source", "unknown")
            parts.append(f"[Source: {doc_id} | {source}]\n{content}")
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> str:
        return f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    def _call_openai(self, user_prompt: str) -> GenerationResult:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return GenerationResult(
            answer=response.choices[0].message.content,
            provider="openai",
            model=self.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        )

    def _call_anthropic(self, user_prompt: str) -> GenerationResult:
        response = self.client.messages.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return GenerationResult(
            answer=response.content[0].text,
            provider="anthropic",
            model=self.model,
            usage={"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
        )

    def _call_ollama(self, user_prompt: str) -> GenerationResult:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return GenerationResult(
            answer=response.choices[0].message.content,
            provider="ollama",
            model=self.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
        )
