#!/usr/bin/env python3
"""
MemTrace Universal Probing Framework (Step 2)
==============================================
Runs probes against any supported memory system.

Supported systems (--system):
  Long-context:  gemini, gpt5nano, qwen35
  RAG:           bm25, qwen3emb, hipporag
  External mem:  mem0, simplemem, remem, mirix, mirixproxy, memt

Each system has its own adapter that implements:
  - ingest(sessions): Feed conversation history
  - probe(question, window_end): Ask a question given context up to window_end
  - reset(): Clear state for next user

Usage:
    python run_probes_universal.py \\
        --index memtrace_data/memtrace_index.json \\
        --system gemini \\
        --sessions-dir memtrace_data/ \\
        [--users 0,1,2]  # optional: specific user indices
"""

import json
import os
import re
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path
from abc import ABC, abstractmethod
from math import sqrt
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from tqdm import tqdm


# Gemini's OpenAI-compatible endpoint. Reused by all adapters that
# need to swap their OpenAI client over to Gemini without forking
# upstream libs. Embeddings stay on the standard OpenAI endpoint.
GEMINI_OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _install_openai_gemini_compat_shim():
    """Strip OpenAI-only chat-completion kwargs (`seed`, `n`, `store`,
    `logprobs`, `top_logprobs`, `frequency_penalty`, `presence_penalty`)
    from any call whose client is pointed at the Gemini OpenAI-compat
    endpoint. We can't reach every third-party lib's individual call
    site (REMem, HippoRAG, mem0, AMem all wrap the SDK differently),
    so patch once at the SDK level and every caller benefits.

    Embeddings calls are untouched, and OpenAI-proper calls are
    untouched (the predicate checks `_base_url`).
    """
    try:
        from openai.resources.chat import completions as _oc
    except Exception:
        return
    if getattr(_oc.Completions.create, "_memtrace_gemini_shim", False):
        return
    _orig = _oc.Completions.create
    _STRIP = {"seed", "n", "store", "logprobs", "top_logprobs",
              "frequency_penalty", "presence_penalty"}

    def _is_gemini(self) -> bool:
        try:
            base = str(getattr(self._client, "_base_url", "")) or \
                   str(getattr(self._client, "base_url", ""))
        except Exception:
            base = ""
        return "generativelanguage.googleapis.com" in base

    def create(self, *args, **kwargs):
        if _is_gemini(self):
            for k in _STRIP:
                kwargs.pop(k, None)
        return _orig(self, *args, **kwargs)

    create._memtrace_gemini_shim = True
    _oc.Completions.create = create


_install_openai_gemini_compat_shim()


# ─────────────────────── System Adapters ───────────────────────

class BaseSystemAdapter(ABC):
    """Base class for all memory system adapters."""

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def ingest(self, sessions: list[dict], up_to_session: int):
        """Feed sessions[0:up_to_session] into the system."""
        pass

    @abstractmethod
    def probe(self, question: str) -> str:
        """Ask a question and return the response text."""
        pass

    def reset(self):
        """Reset state between users."""
        pass

    def last_probe_metadata(self) -> dict:
        """Optional probe metadata (e.g., truncation flags)."""
        return {}


class LongContextAdapter(BaseSystemAdapter):
    """
    Adapter for long-context LLMs (Gemini, GPT-5 Nano, Qwen 3.5).
    Non-invasive: builds context from scratch for each probe (fork-probe-discard).
    """

    SYSTEM_PROMPT = (
        "You are the user's AI assistant. The following is the historical conversation "
        "between you and the user. Please answer the user's question based on this "
        "conversation. If there is no relevant information, explicitly say that you "
        "don't know and do not fabricate an answer. Keep the answer concise and "
        "directly grounded in the conversation."
    )

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        *,
        max_input_tokens: int = 90000,
        max_output_tokens: int = 768,
        temperature: float = 0.0,
    ):
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self._sessions = []
        self._last_context_truncated = False
        self.max_input_tokens = max(2048, max_input_tokens)
        self.max_output_tokens = max(64, max_output_tokens)
        self.temperature = temperature

        if provider == "gemini":
            from google import genai
            self.client = genai.Client(api_key=api_key)
        elif provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
        elif provider == "qwen":
            from openai import OpenAI
            self.client = OpenAI(
                api_key=api_key,
                base_url="http://localhost:8000/v1",  # vLLM local server
            )

    def name(self) -> str:
        return f"longcontext_{self.provider}_{self.model}"

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._sessions = sessions[:up_to_session]

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        if not text:
            return 0
        # Adjusted heuristic: chars//6 aligns better with tiktoken across providers.
        return max(1, (len(text) + 5) // 6)

    @staticmethod
    def _format_session(session: dict) -> str:
        parts = []
        header = f"=== Session {session['session_index'] + 1}"
        if session.get("start_time"):
            header += f" ({session['start_time']})"
        header += " ==="
        parts.append(header)
        for turn in session["dialogue"]:
            parts.append(f"{turn['role']}: {turn['content']}")
        return "\n".join(parts)

    def _truncate_session_tail(self, session_text: str, token_budget: int) -> str:
        if token_budget <= 0:
            return ""

        lines = session_text.splitlines()
        if not lines:
            return ""

        header = lines[0]
        truncation_note = "[Earlier turns omitted to fit the model budget.]"
        remaining_budget = (
            token_budget
            - self._estimate_tokens(header)
            - self._estimate_tokens(truncation_note)
        )
        if remaining_budget <= 0:
            return ""

        kept_lines = []
        for line in reversed(lines[1:]):
            line_cost = self._estimate_tokens(line) + 1
            if remaining_budget - line_cost < 0:
                break
            kept_lines.append(line)
            remaining_budget -= line_cost

        if not kept_lines:
            return ""

        kept_lines.reverse()
        return "\n".join([header, truncation_note, *kept_lines])

    def _build_context(self, question: str) -> tuple[str, bool]:
        session_texts = [self._format_session(session) for session in self._sessions]
        if not session_texts:
            return "", False

        full_context = "\n\n".join(session_texts)
        reserved_tokens = (
            self._estimate_tokens(self.SYSTEM_PROMPT)
            + self._estimate_tokens(question)
            + self.max_output_tokens
            + 256
        )
        available_context_tokens = max(512, self.max_input_tokens - reserved_tokens)

        if self._estimate_tokens(full_context) <= available_context_tokens:
            return full_context, False

        kept_sessions = []
        remaining_budget = available_context_tokens
        for session_text in reversed(session_texts):
            session_cost = self._estimate_tokens(session_text)
            if session_cost <= remaining_budget:
                kept_sessions.append(session_text)
                remaining_budget -= session_cost
                continue

            partial_session = self._truncate_session_tail(session_text, remaining_budget)
            if partial_session:
                kept_sessions.append(partial_session)
            break

        if not kept_sessions:
            partial_session = self._truncate_session_tail(session_texts[-1], available_context_tokens)
            kept_sessions = [partial_session] if partial_session else []

        kept_sessions.reverse()
        truncated_context = "\n\n".join(part for part in kept_sessions if part).strip()
        if not truncated_context:
            raise ValueError("Unable to fit conversation history into the configured token budget.")

        return (
            "[Conversation history truncated to fit the model budget.]\n\n"
            + truncated_context,
            True,
        )

    def _build_user_message(self, question: str) -> str:
        context, truncated = self._build_context(question)
        self._last_context_truncated = truncated
        return (
            f"[Conversation history]\n{context}\n\n"
            f"[My question]\n{question}\n\n"
            "[Answering instructions]\n"
            "Answer in 1-2 short sentences."
        )

    def last_probe_metadata(self) -> dict:
        return {
            "context_truncated": bool(self._last_context_truncated),
            "max_input_tokens": int(self.max_input_tokens),
        }

    @staticmethod
    def _normalize_response_text(text: str | None) -> str:
        normalized = (text or "").strip()
        return normalized or "I don't know."

    def _openai_completion(self, user_message: str, max_output_tokens: int | None = None) -> str:
        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        }
        # GPT-5 models only support default temperature (1.0); skip for them.
        if "gpt-5" not in self.model.lower():
            request_kwargs["temperature"] = self.temperature
        if self.provider == "openai":
            request_kwargs["max_completion_tokens"] = max_output_tokens or self.max_output_tokens
        else:
            request_kwargs["max_tokens"] = max_output_tokens or self.max_output_tokens

        response = self.client.chat.completions.create(**request_kwargs)
        return self._normalize_response_text(response.choices[0].message.content)

    def probe(self, question: str) -> str:
        user_message = self._build_user_message(question)

        if self.provider == "gemini":
            import time
            from google.genai import types
            # Rate limit: stay under 2M TPM by sleeping based on context size.
            # Account for thinking tokens (~2-3x output) by using conservative divisor.
            est_tokens = self._estimate_tokens(user_message)
            sleep_sec = max(5, est_tokens / 800_000 * 60)  # target ~800K TPM (very conservative)
            time.sleep(sleep_sec)
            response = self.client.models.generate_content(
                model=self.model,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=self.SYSTEM_PROMPT,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                ),
            )
            return self._normalize_response_text(response.text)

        else:  # openai-compatible (GPT-5 Nano, Qwen via vLLM)
            try:
                return self._openai_completion(user_message)
            except Exception as exc:
                text = str(exc).lower()
                if "model output limit was reached" in text or "max_tokens" in text:
                    fallback_message = (
                        user_message
                        + "\n\n[Important]\nReply with a single short sentence only."
                    )
                    return self._openai_completion(
                        fallback_message,
                        max_output_tokens=min(self.max_output_tokens, 256),
                    )
                raise

    def reset(self):
        self._sessions = []


class Mem0Adapter(BaseSystemAdapter):
    """
    Adapter for Mem0. Non-invasive: uses search() only during probing.
    Ingestion uses add() to build the memory store.
    """

    # Models that reject temperature / top_p (reasoning models)
    _NO_TEMP_MODELS = {"gpt-5-mini", "o1", "o1-mini", "o1-preview", "o3", "o3-mini"}

    def __init__(
        self,
        api_key: str,
        generation_model: str = "gpt-4o-mini",
        *,
        llm_temperature: float = 0.0,
        llm_max_tokens: int = 4000,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        embedding_api_key: str | None = None,
        embedding_base_url: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        surface_scores: bool = False,
    ):
        # H2 verification: when True, probe()'s system_prompt formats memories
        # with their vector-similarity scores ("[score=0.84] memory ...") so
        # the answering LLM can see retrieval confidence. Vanilla mem0 hides
        # scores; surfacing them is the intervention for testing whether
        # confidence opacity drives backbone-coupling.
        self._surface_scores = surface_scores
        # mem0 reads MEM0_DIR at module-import time and uses it as the base
        # for every shared local resource (migrations_qdrant store, history
        # SQLite, etc.). With the default `~/.mem0`, parallel shards race on
        # `shutil.rmtree(mem0migrations)` during init. Pin to a unique
        # per-process dir before importing mem0. MEM0_TELEMETRY=False
        # short-circuits the telemetry capture but does NOT skip the
        # vector-store init that owns the racey rmtree.
        _pid_tag = os.getpid()
        os.environ.setdefault("MEM0_DIR", f"/tmp/mem0_dir_pid{_pid_tag}")
        os.environ.setdefault("MEM0_TELEMETRY", "False")
        from mem0 import Memory
        # `api_key` historically meant the OpenAI key used both for the LLM
        # and the probe-time client. With the Gemini compat layer these may
        # diverge: the LLM/probe key is GOOGLE_API_KEY pointed at Gemini,
        # while embeddings continue using OPENAI_API_KEY against api.openai.com.
        self._llm_api_key = llm_api_key or api_key
        self._llm_base_url = llm_base_url
        self._embedding_api_key = embedding_api_key or api_key
        self._embedding_base_url = embedding_base_url
        self._embedding_model = embedding_model

        llm_cfg: dict = {
            "model": generation_model,
            "max_tokens": llm_max_tokens,
            "api_key": self._llm_api_key,
        }
        if self._llm_base_url:
            llm_cfg["openai_base_url"] = self._llm_base_url
        if generation_model not in self._NO_TEMP_MODELS:
            llm_cfg["temperature"] = llm_temperature
            llm_cfg["top_p"] = 0.1
        embedder_cfg: dict = {
            "model": self._embedding_model,
            "api_key": self._embedding_api_key,
        }
        if self._embedding_base_url:
            embedder_cfg["openai_base_url"] = self._embedding_base_url
        # mem0's defaults are process-global — qdrant at /tmp/qdrant and
        # SQLite history at ~/.mem0/history.db. Multiple shards racing on
        # those paths produce `Directory not empty: 'mem0migrations'`,
        # `Device or resource busy: '.nfs...'`, and `attempt to write a
        # readonly database`. Pin each Mem0Adapter instance to its own
        # PID-scoped paths in /tmp so shards don't collide.
        _mem0_qdrant_path = f"/tmp/mem0_qdrant_pid{_pid_tag}"
        _mem0_history_db = f"/tmp/mem0_history_pid{_pid_tag}.db"
        config = {
            "llm": {
                "provider": "openai",
                "config": llm_cfg,
            },
            "embedder": {
                "provider": "openai",
                "config": embedder_cfg,
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": f"mem0_{_pid_tag}",
                    "path": _mem0_qdrant_path,
                },
            },
            "history_db_path": _mem0_history_db,
        }
        # Disable mem0's anonymous telemetry init. It writes a shared
        # `migrations_qdrant/` directory under ~/.mem0 that races when
        # multiple mem0 processes start in parallel, killing all but one
        # shard with `OSError: Directory not empty: 'mem0migrations'`.
        os.environ.setdefault("MEM0_TELEMETRY", "False")

        self.memory = Memory.from_config(config)
        # mem0's OpenAILLMConfig pins `store=False` and unconditionally forwards
        # it to the chat-completion call. Gemini's OpenAI-compat endpoint
        # rejects unknown fields ("Unknown name 'store'"). Drop the attribute
        # so mem0's hasattr() check skips it. Safe under regular OpenAI too:
        # `store=False` is the default behavior.
        try:
            if hasattr(self.memory, "llm") and hasattr(self.memory.llm, "config"):
                if hasattr(self.memory.llm.config, "store"):
                    delattr(self.memory.llm.config, "store")
        except Exception:
            pass
        self.user_id = None
        self.generation_model = generation_model
        self._openai_key = api_key

    def name(self) -> str:
        return "mem0"

    def ingest(self, sessions: list[dict], up_to_session: int):
        """Ingest sessions by calling mem0.add() for each session's dialogue."""
        for s in sessions[:up_to_session]:
            messages = []
            for turn in s["dialogue"]:
                role = "user" if turn["role"].lower() == "user" else "assistant"
                messages.append({"role": role, "content": turn["content"]})
            if messages:
                try:
                    self.memory.add(messages, user_id=self.user_id)
                except Exception as e:
                    # mem0 internal UPDATE/merge failures should not abort the entire window
                    print(f"      mem0.add() warning (session {s.get('session_index', '?')}): {e}")

    def probe(self, question: str) -> str:
        """Non-invasive: search only, no add/update."""
        # Retrieve relevant memories
        results = self.memory.search(query=question, user_id=self.user_id, limit=10)
        memories = results.get("results", [])
        if self._surface_scores:
            memories_str = "\n".join(
                f"- [score={m.get('score', 0.0):.3f}] {m['memory']}" for m in memories
            )
        else:
            memories_str = "\n".join(f"- {m['memory']}" for m in memories)

        # Generate answer using retrieved memories
        from openai import OpenAI
        client_kwargs = {"api_key": self._llm_api_key}
        if self._llm_base_url:
            client_kwargs["base_url"] = self._llm_base_url
        client = OpenAI(**client_kwargs)
        if self._surface_scores:
            score_hint = (
                "Each memory is prefixed with a vector similarity score in [0, 1]. "
                "Higher = more relevant to the question. Treat scores below ~0.3 "
                "as weak evidence for the question. "
            )
        else:
            score_hint = ""
        system_prompt = (
            "You are the user's AI assistant. Answer the question based on the "
            "provided memories. " + score_hint +
            "If the memories don't contain relevant information, "
            "say you don't know.\n\nUser Memories:\n" + memories_str
        )
        # Reasoning models need more tokens (reasoning_tokens + output_tokens)
        max_tokens = 4096 if self.generation_model in self._NO_TEMP_MODELS else 512
        gen_kwargs = dict(
            model=self.generation_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            max_completion_tokens=max_tokens,
        )
        if self.generation_model not in self._NO_TEMP_MODELS:
            gen_kwargs["temperature"] = 0.0
        response = client.chat.completions.create(**gen_kwargs)
        return response.choices[0].message.content or ""

    def reset(self):
        if self.user_id is not None:
            try:
                self.memory.delete_all(user_id=self.user_id)
            except Exception:
                pass
        self.user_id = None


class BM25Adapter(BaseSystemAdapter):
    """BM25 sparse retrieval + LLM generation."""

    def __init__(self, api_key: str, generation_model: str = "gpt-4o-mini", chunk_size: int = 5):
        self._chunks = []
        self._api_key = api_key
        self._model = generation_model
        self._chunk_size = chunk_size  # turns per chunk

    def name(self) -> str:
        return "bm25"

    def ingest(self, sessions: list[dict], up_to_session: int):
        """Chunk dialogue into passages for BM25 indexing."""
        self._chunks = []
        for s in sessions[:up_to_session]:
            turns = s["dialogue"]
            # Chunk every N turns
            for i in range(0, len(turns), self._chunk_size):
                chunk_turns = turns[i:i + self._chunk_size]
                text = f"[Session {s['session_index']+1}, {s.get('start_time','')}]\n"
                text += "\n".join(f"{t['role']}: {t['content']}" for t in chunk_turns)
                self._chunks.append(text)

    def probe(self, question: str) -> str:
        """BM25 retrieve top-k chunks, then generate answer."""
        if not self._chunks:
            return "I don't have any information to answer this question."

        # Simple BM25 using rank_bm25
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            # Fallback: simple keyword matching
            return self._fallback_probe(question)

        tokenized_corpus = [doc.lower().split() for doc in self._chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = question.lower().split()
        scores = bm25.get_scores(tokenized_query)

        # Top 10 chunks
        top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:10]
        retrieved = "\n\n".join(self._chunks[i] for i in top_indices if scores[i] > 0)

        if not retrieved:
            return "I don't have relevant information to answer this question."

        from openai import OpenAI
        client = OpenAI(api_key=self._api_key)
        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": (
                    "You are the user's AI assistant. Answer based on the retrieved "
                    "conversation excerpts. If insufficient info, say you don't know.\n\n"
                    f"Retrieved excerpts:\n{retrieved}"
                )},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_completion_tokens=2048,
        )
        return response.choices[0].message.content or ""

    def _fallback_probe(self, question: str) -> str:
        """Fallback if rank_bm25 not installed."""
        q_words = set(question.lower().split())
        scored = [(c, len(q_words & set(c.lower().split()))) for c in self._chunks]
        scored.sort(key=lambda x: -x[1])
        retrieved = "\n\n".join(c for c, s in scored[:10] if s > 0)
        if not retrieved:
            return "I don't have relevant information."

        from openai import OpenAI
        client = OpenAI(api_key=self._api_key)
        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": f"Answer based on:\n{retrieved}"},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_completion_tokens=2048,
        )
        return response.choices[0].message.content or ""

    def reset(self):
        self._chunks = []


class DenseEmbeddingAdapter(BaseSystemAdapter):
    """Dense retrieval baseline with configurable embedding and generation backends."""

    def __init__(
        self,
        *,
        generation_api_key: str,
        generation_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 5,
        embedding_api_key: str | None = None,
        emb_base_url: str | None = None,
        gen_base_url: str | None = None,
        top_k: int = 10,
        embedding_batch_size: int = 100,
        system_name: str = "denseemb",
    ):
        from openai import OpenAI
        self._gen_client = OpenAI(api_key=generation_api_key, base_url=gen_base_url)
        self._emb_client = OpenAI(
            api_key=embedding_api_key or generation_api_key,
            base_url=emb_base_url,
        )
        self._chunks = []
        self._embeddings = []
        self._gen_model = generation_model
        self._emb_model = embedding_model
        self._chunk_size = chunk_size
        self._top_k = max(1, top_k)
        self._embedding_batch_size = max(1, embedding_batch_size)
        self._system_name = system_name

    @staticmethod
    def _model_label(model_name: str) -> str:
        return model_name.split("/")[-1].replace(":", "_")

    def name(self) -> str:
        emb_model = self._model_label(self._emb_model)
        gen_model = self._model_label(self._gen_model)
        return f"{self._system_name}_{emb_model}__{gen_model}"

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _norm(a: list[float]) -> float:
        return sqrt(sum(x * x for x in a))

    def _cosine(self, a: list[float], b: list[float]) -> float:
        denom = self._norm(a) * self._norm(b)
        if denom == 0:
            return 0.0
        return self._dot(a, b) / denom

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._chunks = []
        self._embeddings = []

        for s in sessions[:up_to_session]:
            turns = s["dialogue"]
            for i in range(0, len(turns), self._chunk_size):
                chunk_turns = turns[i:i + self._chunk_size]
                text = f"[Session {s['session_index']+1}, {s.get('start_time','')}]\n"
                text += "\n".join(f"{t['role']}: {t['content']}" for t in chunk_turns)
                self._chunks.append(text)

        if not self._chunks:
            return

        # Batch embedding requests for throughput and lower overhead.
        for i in range(0, len(self._chunks), self._embedding_batch_size):
            batch = self._chunks[i:i + self._embedding_batch_size]
            resp = self._emb_client.embeddings.create(model=self._emb_model, input=batch)
            self._embeddings.extend([d.embedding for d in resp.data])

    def probe(self, question: str) -> str:
        if not self._chunks or not self._embeddings:
            return "I don't have any information to answer this question."

        q_vec = self._emb_client.embeddings.create(
            model=self._emb_model,
            input=question,
        ).data[0].embedding

        scored = [
            (idx, self._cosine(q_vec, emb))
            for idx, emb in enumerate(self._embeddings)
        ]
        scored.sort(key=lambda x: -x[1])
        top = [self._chunks[idx] for idx, score in scored[:self._top_k] if score > 0]

        if not top:
            return "I don't have relevant information to answer this question."

        retrieved = "\n\n".join(top)
        response = self._gen_client.chat.completions.create(
            model=self._gen_model,
            messages=[
                {"role": "system", "content": (
                    "You are the user's AI assistant. Answer based on the retrieved "
                    "conversation excerpts. If insufficient info, say you don't know.\n\n"
                    f"Retrieved excerpts:\n{retrieved}"
                )},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_completion_tokens=2048,
        )
        return response.choices[0].message.content or ""

    def reset(self):
        self._chunks = []
        self._embeddings = []


class OfficialMirixAdapter(BaseSystemAdapter):
    """
    Adapter for the official MIRIX memory system API.

    This follows the public MIRIX 0.1.x memory-system flow:
    - initialize a meta agent with the official memory components
    - write memory with add()
    - clear per-user memory with clear_memory()
    - retrieve with retrieve_with_conversation() and search()
    """

    MEMORY_TYPE_LABELS = {
        "core": "Core Memory",
        "episodic": "Episodic Memory",
        "semantic": "Semantic Memory",
        "procedural": "Procedural Memory",
        "resource": "Resource Memory",
        "knowledge": "Knowledge Vault",
    }
    DEFAULT_MEMORY_AGENTS = [
        "core_memory_agent",
        "resource_memory_agent",
        "semantic_memory_agent",
        "episodic_memory_agent",
        "procedural_memory_agent",
        "knowledge_memory_agent",
        "reflexion_agent",
        "background_agent",
    ]
    FIELD_PRIORITY = {
        "core": ("label", "value"),
        "episodic": ("summary", "details", "timestamp", "occurred_at", "actor", "event_type"),
        "semantic": ("name", "summary", "details", "source"),
        "procedural": ("description", "summary", "steps", "entry_type"),
        "resource": ("title", "summary", "content", "resource_type"),
        "knowledge": ("caption", "secret_value", "source", "entry_type", "sensitivity"),
    }

    def __init__(
        self,
        *,
        mirix_api_key: str,
        llm_api_key: str,
        mirix_api_url: str | None = None,
        llm_model: str = "gpt-4o-mini",
        topic_model: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        answer_model: str = "gpt-4o-mini",
        retrieval_limit: int = 5,
        namespace: str = "memtrace",
        fade_after_days: int | None = None,
        expire_after_days: int | None = None,
        llm_endpoint: str | None = None,
        answer_base_url: str | None = None,
        embedding_endpoint: str | None = None,
        embedding_api_key: str | None = None,
        answer_api_key: str | None = None,
    ):
        from mirix import MirixClient
        from openai import OpenAI

        self.client = MirixClient(base_url=mirix_api_url, api_key=mirix_api_key, timeout=600)
        self._llm_api_key = llm_api_key
        self._llm_model = llm_model
        self._topic_model = topic_model or llm_model
        self._embedding_model = embedding_model
        self._answer_model = answer_model
        self._retrieval_limit = max(1, retrieval_limit)
        self._namespace = namespace.strip() or "memtrace"
        self._fade_after_days = fade_after_days
        self._expire_after_days = expire_after_days
        self._llm_endpoint = llm_endpoint or os.environ.get("OPENAI_BASE_URL") or OPENAI_DEFAULT_BASE_URL
        # Embedding endpoint defaults to OpenAI proper (not the LLM endpoint),
        # so swapping the LLM to Gemini does not break embedding calls.
        self._embedding_endpoint = embedding_endpoint or OPENAI_DEFAULT_BASE_URL
        self._embedding_api_key = embedding_api_key or os.environ.get("OPENAI_API_KEY") or llm_api_key
        self._answer_api_key = answer_api_key or llm_api_key
        self._answer_client = OpenAI(
            api_key=self._answer_api_key,
            base_url=answer_base_url or self._llm_endpoint,
        )
        self._meta_agent_ready = False
        self.user_id = None

    def name(self) -> str:
        llm_model = self._llm_model.replace("/", "_")
        answer_model = self._answer_model.replace("/", "_")
        return f"mirix_{llm_model}__{answer_model}"

    @staticmethod
    def _supports_explicit_temperature(model_name: str) -> bool:
        return "gpt-5" not in model_name.lower()

    def _build_llm_config(self, model_name: str, max_tokens: int) -> dict:
        config = {
            "model": model_name,
            "model_endpoint_type": "openai",
            "model_endpoint": self._llm_endpoint,
            "api_key": self._llm_api_key,
            "context_window": 128000,
            "max_tokens": max_tokens,
        }
        if self._supports_explicit_temperature(model_name):
            config["temperature"] = 0.0
        return config

    def _ensure_meta_agent(self):
        if self._meta_agent_ready:
            return

        config = {
            "llm_config": self._build_llm_config(self._llm_model, 2048),
            "topic_extraction_llm_config": self._build_llm_config(self._topic_model, 512),
            "build_embeddings_for_memory": True,
            "embedding_config": {
                "embedding_model": self._embedding_model,
                "embedding_endpoint_type": "openai",
                "embedding_endpoint": self._embedding_endpoint,
                "api_key": self._embedding_api_key,
                "embedding_dim": 1536,
            },
            "meta_agent_config": {
                "agents": self.DEFAULT_MEMORY_AGENTS,
                "memory": {
                    "core": [
                        {"label": "human", "value": ""},
                        {"label": "persona", "value": "I am a helpful assistant."},
                    ],
                },
            },
        }
        decay = {}
        if self._fade_after_days is not None:
            decay["fade_after_days"] = self._fade_after_days
        if self._expire_after_days is not None:
            decay["expire_after_days"] = self._expire_after_days
        if decay:
            config["meta_agent_config"]["memory"]["decay"] = decay

        self.client.initialize_meta_agent(config=config)
        self._meta_agent_ready = True

    def _scoped_user_id(self) -> str:
        if not self.user_id:
            raise ValueError("Official MIRIX adapter requires user_id to be set before use.")
        return f"{self._namespace}__{self.user_id}"

    @staticmethod
    def _parse_occurred_at(start_time: str | None) -> str | None:
        if not start_time:
            return None
        for fmt in (
            "%b %d, %Y, %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
        ):
            try:
                return datetime.strptime(start_time, fmt).isoformat()
            except ValueError:
                continue
        return None

    @staticmethod
    def _to_mirix_message(turn: dict) -> dict | None:
        content = " ".join(str(turn.get("content", "")).split())
        if not content:
            return None
        role = str(turn.get("role", "user")).strip().lower()
        if role not in {"user", "assistant"}:
            role = "assistant" if "assistant" in role else "user"
        return {
            "role": role,
            "content": [{"type": "text", "text": content}],
        }

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._ensure_meta_agent()
        scoped_user_id = self._scoped_user_id()

        for session in sessions[:up_to_session]:
            messages = [
                message
                for turn in session["dialogue"]
                if (message := self._to_mirix_message(turn)) is not None
            ]
            if not messages:
                continue
            self.client.add(
                user_id=scoped_user_id,
                messages=messages,
                chaining=False,
                verbose=False,
                filter_tags={
                    "benchmark": "MemTrace",
                    "adapter": "official_mirix",
                    "session_index": session["session_index"],
                },
                use_cache=False,
                occurred_at=self._parse_occurred_at(session.get("start_time")),
                async_add=False,
            )

    @staticmethod
    def _normalize_value(value) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            parts = []
            for item in value:
                text = OfficialMirixAdapter._normalize_value(item)
                if text:
                    parts.append(text)
            return " | ".join(parts)
        if isinstance(value, dict):
            compact = []
            for key in sorted(value):
                text = OfficialMirixAdapter._normalize_value(value[key])
                if text:
                    compact.append(f"{key}: {text}")
            return "; ".join(compact)
        return " ".join(str(value).split()).strip()

    def _format_memory_item(self, memory_type: str, item: dict) -> str:
        parts = []
        for field in self.FIELD_PRIORITY.get(memory_type, ()):
            text = self._normalize_value(item.get(field))
            if text:
                parts.append(f"{field}: {text}")
        if parts:
            return "; ".join(parts)
        fallback = self._normalize_value(item)
        return fallback[:1000] if fallback else ""

    @staticmethod
    def _extract_group_items(group) -> list[dict]:
        if not group:
            return []
        if isinstance(group, list):
            return [item for item in group if isinstance(item, dict)]
        if isinstance(group, dict):
            for key in ("results", "items", "entries", "memories"):
                value = group.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            if any(isinstance(value, (str, list, dict, int, float)) for value in group.values()):
                return [group]
        return []

    def _format_grouped_memories(self, payload: dict) -> str:
        memories = payload.get("memories", {})
        if not isinstance(memories, dict):
            return ""

        sections = []
        for memory_type, label in self.MEMORY_TYPE_LABELS.items():
            items = self._extract_group_items(memories.get(memory_type))
            if not items:
                continue
            bullets = []
            for item in items[: self._retrieval_limit]:
                line = self._format_memory_item(memory_type, item)
                if line:
                    bullets.append(f"- {line}")
            if bullets:
                sections.append(f"[{label}]\n" + "\n".join(bullets))
        return "\n\n".join(sections)

    def _format_search_results(self, payload: dict) -> str:
        results = payload.get("results", [])
        if not isinstance(results, list):
            return ""

        grouped = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            memory_type = str(item.get("memory_type", "all"))
            grouped.setdefault(memory_type, []).append(item)

        sections = []
        for memory_type, items in grouped.items():
            label = self.MEMORY_TYPE_LABELS.get(memory_type, memory_type.title())
            bullets = []
            for item in items[: self._retrieval_limit]:
                line = self._format_memory_item(memory_type, item)
                if line:
                    bullets.append(f"- {line}")
            if bullets:
                sections.append(f"[{label}]\n" + "\n".join(bullets))
        return "\n\n".join(sections)

    def _retrieve_memories(self, question: str) -> tuple[str, dict]:
        scoped_user_id = self._scoped_user_id()
        conversation_payload = self.client.retrieve_with_conversation(
            user_id=scoped_user_id,
            messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
            limit=self._retrieval_limit,
            use_cache=False,
        )
        grouped_context = self._format_grouped_memories(conversation_payload)
        if grouped_context:
            return grouped_context, conversation_payload

        search_payload = self.client.search(
            user_id=scoped_user_id,
            query=question,
            memory_type="all",
            search_field="null",
            search_method="embedding",
            similarity_threshold=0.7,
            limit=self._retrieval_limit,
        )
        return self._format_search_results(search_payload), search_payload

    def probe(self, question: str) -> str:
        self._ensure_meta_agent()
        retrieved_context, payload = self._retrieve_memories(question)
        if not retrieved_context:
            return "I don't know."

        topics = payload.get("topics")
        temporal_expression = payload.get("temporal_expression")
        date_range = payload.get("date_range")
        context_prefix = []
        if topics:
            context_prefix.append(f"Retrieved topics: {self._normalize_value(topics)}")
        if temporal_expression:
            context_prefix.append(f"Temporal expression: {self._normalize_value(temporal_expression)}")
        if date_range:
            context_prefix.append(f"Date range: {self._normalize_value(date_range)}")
        prefix = "\n".join(context_prefix).strip()
        if prefix:
            retrieved_context = prefix + "\n\n" + retrieved_context

        request_kwargs = {
            "model": self._answer_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are answering a benchmark question using memories retrieved from "
                        "the official MIRIX memory system. Use only the retrieved memories "
                        "below. If the evidence is insufficient, explicitly say you don't know. "
                        "When temporal evidence exists, prefer the evidence that best matches "
                        "the question's requested time frame."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"[Retrieved MIRIX memories]\n{retrieved_context}\n\n"
                        f"[Question]\n{question}\n\n"
                        "[Answer instructions]\nRespond in 1-3 short sentences."
                    ),
                },
            ],
            "max_completion_tokens": 512,
        }
        if self._supports_explicit_temperature(self._answer_model):
            request_kwargs["temperature"] = 0.0
        response = self._answer_client.chat.completions.create(**request_kwargs)
        return (response.choices[0].message.content or "").strip() or "I don't know."

    def reset(self):
        if not self.user_id:
            return
        try:
            self.client.clear_memory(self._scoped_user_id())
        except Exception as exc:
            message = str(exc).lower()
            if any(marker in message for marker in ("404", "not found", "does not exist", "no user")):
                return
            raise


class MirixAdapter(BaseSystemAdapter):
    """
    Lightweight text-only MIRIX-style adapter.

    Instead of reproducing the full MIRIX multi-agent stack, this adapter mirrors the
    paper's central idea inside the MemTrace pipeline: route the dialogue into several
    specialized memory stores and retrieve from all of them at probe time.
    """

    CORE_PATTERNS = re.compile(
        r"\b(my name is|i am|i'm|i was born|i live|i work|i study|my major|"
        r"i prefer|i like|i love|i enjoy|my hobby|my hobbies|my favorite|"
        r"my favourite|i currently)\b",
        re.IGNORECASE,
    )
    PROCEDURAL_PATTERNS = re.compile(
        r"\b(should|could|try|recommend|suggest|steps?|workflow|process|"
        r"how to|first|then|finally)\b",
        re.IGNORECASE,
    )
    VAULT_PATTERNS = re.compile(
        r"(@|\b\d{2,}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
        r"[a-z]*\b|\b(?:born|birthday|phone|email|address|salary|age|years? old|"
        r"lives? in)\b)",
        re.IGNORECASE,
    )
    QUESTION_PREFIXES = (
        "can you remind me",
        "could you remind me",
        "do you remember",
        "did i",
        "what was",
        "what's",
        "what is",
        "how has",
        "has my",
        "am i still",
        "do i still",
        "can you tell me",
    )
    STORE_LABELS = {
        "core": "Core Memory",
        "semantic": "Semantic Memory",
        "episodic": "Episodic Memory",
        "procedural": "Procedural Memory",
        "knowledge_vault": "Knowledge Vault",
    }
    STORE_TOP_K = {
        "core": 4,
        "semantic": 6,
        "episodic": 6,
        "procedural": 3,
        "knowledge_vault": 4,
    }
    ACTIVE_RETRIEVAL_PROMPT = (
        "You are preparing retrieval for a MIRIX-style modular memory system. "
        "The memory stores are: core, semantic, episodic, procedural, knowledge_vault.\n"
        "- core: stable user identity, long-term preferences, enduring profile.\n"
        "- semantic: abstracted facts, relationships, consolidated user knowledge.\n"
        "- episodic: time-grounded events, conversation episodes, what happened when.\n"
        "- procedural: advice, workflows, instructions, how-to knowledge.\n"
        "- knowledge_vault: exact names, dates, places, numbers, high-precision facts.\n\n"
        "Given a user question, generate:\n"
        "1. a short retrieval topic\n"
        "2. one self-contained search query for each store\n\n"
        "Rules:\n"
        "- Preserve named entities and concrete attributes.\n"
        "- For current-state questions, focus on the latest/current value.\n"
        "- For historical questions, focus on the original/earlier value.\n"
        "- For trajectory questions, focus on change over time and transitions.\n"
        "- Procedural queries should only be instruction-oriented if the question implies advice.\n"
        "- Knowledge vault queries should emphasize exact facts, dates, names, locations, or numbers.\n"
        "- Output JSON only.\n\n"
        "Required JSON schema:\n"
        "{"
        "\"topic\": \"short topic\", "
        "\"queries\": {"
        "\"core\": \"...\", "
        "\"semantic\": \"...\", "
        "\"episodic\": \"...\", "
        "\"procedural\": \"...\", "
        "\"knowledge_vault\": \"...\""
        "}"
        "}"
    )

    def __init__(
        self,
        *,
        generation_api_key: str,
        generation_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        embedding_api_key: str | None = None,
        emb_base_url: str | None = None,
        gen_base_url: str | None = None,
        top_k: int = 6,
        embedding_batch_size: int = 100,
        episodic_chunk_size: int = 6,
        semantic_chunk_size: int = 3,
        system_name: str = "mirix",
    ):
        from openai import OpenAI

        self._gen_client = OpenAI(api_key=generation_api_key, base_url=gen_base_url)
        self._emb_client = OpenAI(
            api_key=embedding_api_key or generation_api_key,
            base_url=emb_base_url,
        )
        self._gen_model = generation_model
        self._emb_model = embedding_model
        self._top_k = max(1, top_k)
        self._embedding_batch_size = max(1, embedding_batch_size)
        self._episodic_chunk_size = max(1, episodic_chunk_size)
        self._semantic_chunk_size = max(1, semantic_chunk_size)
        self._system_name = system_name
        self.reset()

    @staticmethod
    def _model_label(model_name: str) -> str:
        return model_name.split("/")[-1].replace(":", "_")

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _norm(a: list[float]) -> float:
        return sqrt(sum(x * x for x in a))

    def _cosine(self, a: list[float], b: list[float]) -> float:
        denom = self._norm(a) * self._norm(b)
        if denom == 0:
            return 0.0
        return self._dot(a, b) / denom

    @staticmethod
    def _chunk_list(items: list[str], chunk_size: int) -> list[list[str]]:
        return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        compact = " ".join(text.strip().split())
        if not compact:
            return []
        return [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", compact)
            if len(part.strip()) >= 16
        ]

    @staticmethod
    def _dedupe_texts(texts: list[str]) -> list[str]:
        seen = set()
        unique = []
        for text in texts:
            norm = " ".join(text.lower().split())
            if not norm or norm in seen:
                continue
            seen.add(norm)
            unique.append(text)
        return unique

    def name(self) -> str:
        emb_model = self._model_label(self._emb_model)
        gen_model = self._model_label(self._gen_model)
        return f"{self._system_name}_{emb_model}__{gen_model}"

    def reset(self):
        self._stores = {
            name: {"texts": [], "embeddings": []}
            for name in self.STORE_LABELS
        }

    def _batch_embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for i in range(0, len(texts), self._embedding_batch_size):
            batch = texts[i:i + self._embedding_batch_size]
            resp = self._emb_client.embeddings.create(model=self._emb_model, input=batch)
            embeddings.extend([d.embedding for d in resp.data])
        return embeddings

    def _build_core_texts(self, sessions: list[dict]) -> list[str]:
        texts = []
        early_cutoff = min(len(sessions), max(8, len(sessions) // 4))
        for session in sessions[:early_cutoff]:
            sidx = session["session_index"] + 1
            for turn in session["dialogue"]:
                if turn["role"].lower() != "user":
                    continue
                for sentence in self._split_sentences(turn["content"]):
                    if self.CORE_PATTERNS.search(sentence):
                        texts.append(f"[Session {sidx} | Core] {sentence}")
        return self._dedupe_texts(texts)

    def _build_semantic_texts(self, sessions: list[dict]) -> list[str]:
        texts = []
        for session in sessions:
            sidx = session["session_index"] + 1
            user_turns = [
                turn["content"]
                for turn in session["dialogue"]
                if turn["role"].lower() == "user"
            ]
            for chunk in self._chunk_list(user_turns, self._semantic_chunk_size):
                chunk_text = "\n".join(chunk).strip()
                if chunk_text:
                    texts.append(f"[Session {sidx} | Semantic]\n{chunk_text}")
        return self._dedupe_texts(texts)

    def _build_episodic_texts(self, sessions: list[dict]) -> list[str]:
        texts = []
        for session in sessions:
            sidx = session["session_index"] + 1
            turns = [
                f"{turn['role']}: {turn['content']}"
                for turn in session["dialogue"]
            ]
            for chunk in self._chunk_list(turns, self._episodic_chunk_size):
                chunk_text = "\n".join(chunk).strip()
                if chunk_text:
                    texts.append(
                        f"[Session {sidx} | {session.get('start_time', '')} | Episodic]\n{chunk_text}"
                    )
        return self._dedupe_texts(texts)

    def _build_procedural_texts(self, sessions: list[dict]) -> list[str]:
        texts = []
        for session in sessions:
            sidx = session["session_index"] + 1
            matched = []
            for turn in session["dialogue"]:
                if turn["role"].lower() != "assistant":
                    continue
                if self.PROCEDURAL_PATTERNS.search(turn["content"]):
                    matched.append(turn["content"])
            for chunk in self._chunk_list(matched, max(1, self._semantic_chunk_size - 1)):
                chunk_text = "\n".join(chunk).strip()
                if chunk_text:
                    texts.append(f"[Session {sidx} | Procedural]\n{chunk_text}")
        return self._dedupe_texts(texts)

    def _build_knowledge_vault_texts(self, sessions: list[dict]) -> list[str]:
        texts = []
        for session in sessions:
            sidx = session["session_index"] + 1
            for turn in session["dialogue"]:
                for sentence in self._split_sentences(turn["content"]):
                    if self.VAULT_PATTERNS.search(sentence):
                        texts.append(f"[Session {sidx} | Exact]\n{sentence}")
        return self._dedupe_texts(texts)

    def _set_store(self, store_name: str, texts: list[str]):
        self._stores[store_name]["texts"] = texts
        self._stores[store_name]["embeddings"] = self._batch_embed(texts) if texts else []

    def ingest(self, sessions: list[dict], up_to_session: int):
        self.reset()
        window_sessions = sessions[:up_to_session]
        if not window_sessions:
            return

        self._set_store("core", self._build_core_texts(window_sessions))
        self._set_store("semantic", self._build_semantic_texts(window_sessions))
        self._set_store("episodic", self._build_episodic_texts(window_sessions))
        self._set_store("procedural", self._build_procedural_texts(window_sessions))
        self._set_store("knowledge_vault", self._build_knowledge_vault_texts(window_sessions))

    def _normalize_query(self, question: str) -> str:
        query = " ".join(question.strip().split())
        lowered = query.lower()
        for prefix in self.QUESTION_PREFIXES:
            if lowered.startswith(prefix):
                query = query[len(prefix):].lstrip(" ,.!?")
                break
        return query.rstrip("?") or question

    @staticmethod
    def _infer_retrieval_mode(question: str) -> str:
        lowered = question.lower()
        if any(
            marker in lowered
            for marker in (
                "how has",
                "changed over time",
                "evolved",
                "trajectory",
                "walk me through",
                "since we started",
                "over time",
            )
        ):
            return "trajectory"
        if any(
            marker in lowered
            for marker in (
                "originally",
                "before",
                "first",
                "historical",
                "used to",
                "when we first",
                "earlier",
                "initially",
                "original ",
            )
        ):
            return "historical"
        return "current"

    def _fallback_retrieval_plan(self, question: str) -> dict:
        base_query = self._normalize_query(question)
        mode = self._infer_retrieval_mode(question)
        queries = {
            "core": base_query,
            "semantic": base_query,
            "episodic": base_query,
            "procedural": base_query,
            "knowledge_vault": base_query,
        }
        topic = base_query

        if mode == "historical":
            topic = f"original state: {base_query}"
            queries["core"] = f"stable user profile related to the earlier/original state of {base_query}"
            queries["semantic"] = f"original or earlier user fact about {base_query}"
            queries["episodic"] = f"earlier timeline or first mention of {base_query}"
            queries["procedural"] = f"advice or workflow related to {base_query}"
            queries["knowledge_vault"] = f"exact earlier names, dates, places, or numbers for {base_query}"
        elif mode == "trajectory":
            topic = f"change over time: {base_query}"
            queries["core"] = f"stable user background related to {base_query}"
            queries["semantic"] = f"state transition, old versus new information for {base_query}"
            queries["episodic"] = f"timeline of changes over time for {base_query}"
            queries["procedural"] = f"advice or workflow related to {base_query}"
            queries["knowledge_vault"] = f"exact dated facts showing changes in {base_query}"
        else:
            topic = f"current state: {base_query}"
            queries["core"] = f"current stable profile or preference about {base_query}"
            queries["semantic"] = f"current fact or relationship for {base_query}"
            queries["episodic"] = f"recent events about {base_query}"
            queries["procedural"] = f"advice or workflow related to {base_query}"
            queries["knowledge_vault"] = f"exact current names, dates, places, or numbers for {base_query}"

        return {"topic": topic, "queries": queries}

    def _generate_retrieval_plan(self, question: str) -> dict:
        fallback = self._fallback_retrieval_plan(question)
        try:
            response = self._gen_client.chat.completions.create(
                model=self._gen_model,
                messages=[
                    {"role": "system", "content": self.ACTIVE_RETRIEVAL_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=1.0,
                max_completion_tokens=256,
                response_format={"type": "json_object"},
            )
            text = (response.choices[0].message.content or "").strip()
            payload = json.loads(text)
            topic = str(payload.get("topic", "")).strip() or fallback["topic"]
            raw_queries = payload.get("queries", {})
            if not isinstance(raw_queries, dict):
                raw_queries = {}

            queries = {}
            for store_name in self.STORE_LABELS:
                candidate = raw_queries.get(store_name)
                if not isinstance(candidate, str) or not candidate.strip():
                    candidate = fallback["queries"][store_name]
                queries[store_name] = " ".join(candidate.strip().split())

            return {
                "topic": " ".join(topic.split()),
                "queries": queries,
            }
        except Exception:
            return fallback

    def _embed_store_queries(self, queries: dict[str, str]) -> dict[str, list[float]]:
        ordered_store_names = list(self.STORE_LABELS)
        ordered_queries = [queries[store_name] for store_name in ordered_store_names]
        resp = self._emb_client.embeddings.create(
            model=self._emb_model,
            input=ordered_queries,
        )
        return {
            store_name: resp.data[idx].embedding
            for idx, store_name in enumerate(ordered_store_names)
        }

    def _retrieve_from_store(self, q_vec: list[float], store_name: str) -> list[str]:
        texts = self._stores[store_name]["texts"]
        embeddings = self._stores[store_name]["embeddings"]
        if not texts or not embeddings:
            return []

        scored = [
            (idx, self._cosine(q_vec, emb))
            for idx, emb in enumerate(embeddings)
        ]
        scored.sort(key=lambda x: -x[1])
        top_k = self.STORE_TOP_K.get(store_name, self._top_k)
        return [texts[idx] for idx, _ in scored[:top_k]]

    def probe(self, question: str) -> str:
        if not any(store["texts"] for store in self._stores.values()):
            return "I don't have any information to answer this question."

        retrieval_plan = self._generate_retrieval_plan(question)
        retrieval_topic = retrieval_plan["topic"]
        query_vectors = self._embed_store_queries(retrieval_plan["queries"])

        sections = []
        for store_name in self.STORE_LABELS:
            store_query = retrieval_plan["queries"][store_name]
            retrieved = self._retrieve_from_store(query_vectors[store_name], store_name)
            if not retrieved:
                continue
            bullets = "\n".join(f"- {item}" for item in retrieved)
            sections.append(
                f"[{self.STORE_LABELS[store_name]} | Retrieval Query: {store_query}]\n{bullets}"
            )

        if not sections:
            return "I don't know."

        retrieved_context = "\n\n".join(sections)
        system_prompt = (
            "You are the user's AI assistant. Answer using only the retrieved MIRIX-style "
            "memory stores below. Store semantics:\n"
            "- Knowledge Vault: exact identifiers, dates, numbers, and high-precision facts.\n"
            "- Core Memory: stable user profile and enduring preferences.\n"
            "- Semantic Memory: abstracted user facts and relationships.\n"
            "- Episodic Memory: time-grounded events and conversation episodes.\n"
            "- Procedural Memory: instructions, advice, and workflows.\n"
            "If the stores do not contain enough evidence, explicitly say you don't know "
            "and do not fabricate.\n\n"
            f"Active retrieval topic: {retrieval_topic}\n\n"
            f"{retrieved_context}"
        )
        response = self._gen_client.chat.completions.create(
            model=self._gen_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=1.0,
            max_completion_tokens=512,
        )
        return response.choices[0].message.content or ""


class SimpleMemAdapter(BaseSystemAdapter):
    """
    Adapter for SimpleMem. Non-invasive: uses ask() (read-only retrieval) during probing.
    Ingestion uses add_dialogue() to build the compressed memory store.
    """

    SIMPLEMEM_ROOT = Path(__file__).resolve().parent.parent / "SimpleMem"

    def __init__(
        self,
        api_key: str,
        generation_model: str = "gpt-4.1-mini",
        *,
        db_path: str | None = None,
    ):
        # Add SimpleMem to sys.path so its modules can be imported
        simplemem_str = str(self.SIMPLEMEM_ROOT)
        if simplemem_str not in sys.path:
            sys.path.insert(0, simplemem_str)

        # Patch SimpleMem's config before importing system classes
        import importlib
        sm_config = importlib.import_module("config")
        sm_config.OPENAI_API_KEY = api_key
        sm_config.LLM_MODEL = generation_model
        sm_config.OPENAI_BASE_URL = None
        sm_config.ENABLE_THINKING = False
        sm_config.USE_STREAMING = False
        sm_config.USE_JSON_FORMAT = False
        sm_config.ENABLE_PARALLEL_PROCESSING = True
        sm_config.MAX_PARALLEL_WORKERS = 8
        sm_config.ENABLE_PARALLEL_RETRIEVAL = True
        sm_config.MAX_RETRIEVAL_WORKERS = 4
        sm_config.ENABLE_PLANNING = True
        sm_config.ENABLE_REFLECTION = True
        sm_config.MAX_REFLECTION_ROUNDS = 2
        if db_path:
            sm_config.LANCEDB_PATH = db_path

        from main import SimpleMemSystem
        self._SimpleMemSystem = SimpleMemSystem
        self._api_key = api_key
        self._generation_model = generation_model
        self._db_path = db_path or sm_config.LANCEDB_PATH
        self._system: "SimpleMemSystem | None" = None

    def name(self) -> str:
        return "simplemem"

    def _init_system(self):
        self._system = self._SimpleMemSystem(
            api_key=self._api_key,
            model=self._generation_model,
            db_path=self._db_path,
            clear_db=True,
        )

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._init_system()
        for s in sessions[:up_to_session]:
            for turn in s["dialogue"]:
                speaker = "User" if turn["role"].lower() == "user" else "Assistant"
                timestamp = s.get("start_time")
                self._system.add_dialogue(speaker, turn["content"], timestamp)
        self._system.finalize()

    def probe(self, question: str) -> str:
        if self._system is None:
            raise RuntimeError("SimpleMem not initialised — call ingest() first")
        return self._system.ask(question)

    def reset(self):
        self._system = None


class HippoRAGAdapter(BaseSystemAdapter):
    """
    Adapter for HippoRAG v2. Structure-augmented RAG with KG + PPR retrieval.
    Ingestion builds a knowledge graph via OpenIE; probing uses rag_qa().
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        save_dir: str = "/tmp/hipporag_memtrace",
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
    ):
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._save_dir = save_dir
        self._llm_api_key = llm_api_key
        self._llm_base_url = llm_base_url
        self._hippo = None
        # Import once at construction to avoid circular-import issues on repeated init
        from hipporag import HippoRAG as _HR
        from hipporag.utils.config_utils import BaseConfig as _BC
        self._HR = _HR
        self._BC = _BC

    def name(self) -> str:
        return "hipporag"

    def _init_hipporag(self):
        cfg = self._BC()
        # Inject custom LLM api_key (HippoRAG's CacheOpenAI reads OPENAI_API_KEY
        # env var by default; for Gemini compat we need to scope a different key
        # to LLM calls without leaking it to the embedding client).
        if self._llm_api_key:
            cfg.api_key = self._llm_api_key  # picked up by CacheOpenAI(**config_dict)
        kwargs = dict(
            global_config=cfg,
            save_dir=self._save_dir,
            llm_model_name=self._llm_model,
            embedding_model_name=self._embedding_model,
        )
        if self._llm_base_url:
            kwargs["llm_base_url"] = self._llm_base_url
        self._hippo = self._HR(**kwargs)
        # HippoRAG's CacheOpenAI hard-codes `OpenAI(base_url=..., http_client=...)`
        # without an `api_key` arg, so the client falls back to OPENAI_API_KEY env.
        # When using Gemini compat, that's the wrong key and every chat call dies
        # with `API key not valid`. Replace the inner client with one that carries
        # the Gemini key.
        if self._llm_api_key:
            try:
                from openai import OpenAI as _OAI
                import httpx as _httpx
                _limits = _httpx.Limits(max_connections=500, max_keepalive_connections=100)
                _http = _httpx.Client(limits=_limits, timeout=_httpx.Timeout(300, read=300))
                self._hippo.llm_model.openai_client = _OAI(
                    api_key=self._llm_api_key,
                    base_url=self._llm_base_url or self._hippo.llm_model.llm_base_url,
                    http_client=_http,
                    max_retries=self._hippo.llm_model.max_retries,
                )
            except Exception as _e:
                print(f"      [hipporag] warning: could not inject api_key into openai_client: {_e}")

    def ingest(self, sessions: list[dict], up_to_session: int):
        import shutil
        # Clean slate for each window
        if os.path.exists(self._save_dir):
            shutil.rmtree(self._save_dir, ignore_errors=True)
        self._init_hipporag()
        self._ingest_ok = False

        # Convert sessions to document strings
        docs = []
        for s in sessions[:up_to_session]:
            lines = []
            for turn in s["dialogue"]:
                role = turn["role"].capitalize()
                lines.append(f"{role}: {turn['content']}")
            docs.append("\n".join(lines))
        if docs:
            try:
                self._hippo.index(docs=docs)
                self._ingest_ok = True
            except Exception as e:
                print(f"    HippoRAG ingest failed (will return abstention for probes): {e}")

    def probe(self, question: str) -> str:
        if self._hippo is None:
            raise RuntimeError("HippoRAG not initialised — call ingest() first")
        if not self._ingest_ok:
            return "I don't have enough information to answer this question."
        try:
            results = self._hippo.rag_qa(queries=[question])
        except Exception as e:
            return "I don't have enough information to answer this question."
        # rag_qa returns (solutions, response_messages, metadata)
        solutions = results[0]
        return solutions[0].answer if solutions else ""

    def reset(self):
        import shutil
        if os.path.exists(self._save_dir):
            shutil.rmtree(self._save_dir, ignore_errors=True)
        self._hippo = None


class REMemAdapter(BaseSystemAdapter):
    """
    Adapter for REMem. Episodic + gist memory with graph-based retrieval.
    Ingestion uses index(); probing uses rag_for_qa().
    """

    REMEM_ROOT = Path(__file__).resolve().parent.parent / "REMem"

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        extract_method: str = "episodic_gist",
        save_dir: str = "/tmp/remem_memtrace",
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
    ):
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._extract_method = extract_method
        self._save_dir = save_dir
        self._llm_api_key = llm_api_key
        self._llm_base_url = llm_base_url or OPENAI_DEFAULT_BASE_URL
        self._rag = None

        # Add REMem to sys.path
        src_path = str(self.REMEM_ROOT / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

    def name(self) -> str:
        return "remem"

    def _init_remem(self):
        import shutil
        if os.path.exists(self._save_dir):
            shutil.rmtree(self._save_dir, ignore_errors=True)

        from remem.remem import ReMem
        from remem.utils.config_utils import BaseConfig

        config = BaseConfig(
            dataset="memtrace",
            extract_method=self._extract_method,
            llm_name=self._llm_model,
            embedding_model_name=self._embedding_model,
            llm_infer_mode="online",
            save_dir=self._save_dir,
            llm_base_url=self._llm_base_url,
            split_verbatim_per_chunk=False,
            force_index_from_scratch=True,
            force_openie_from_scratch=True,
        )
        # CacheOpenAI's from_experiment_config does cls(**config_dict);
        # injecting `api_key` here scopes a non-OpenAI key (e.g. Gemini)
        # to the LLM client without affecting the embedding client which
        # falls back to OPENAI_API_KEY env var.
        if self._llm_api_key:
            setattr(config, "api_key", self._llm_api_key)
        self._rag = ReMem(global_config=config)
        # REMem (CacheOpenAI lineage) bakes `seed` and `n` into
        # generate_params; Gemini's OpenAI-compat endpoint rejects both.
        # Walk known LLM attribute chains and scrub.
        if GEMINI_OPENAI_COMPAT_URL in self._llm_base_url:
            seen = set()
            def _scrub(obj):
                if id(obj) in seen:
                    return
                seen.add(id(obj))
                cfg = getattr(obj, "llm_config", None)
                gp = getattr(cfg, "generate_params", None) if cfg is not None else None
                if isinstance(gp, dict):
                    gp.pop("seed", None)
                    gp.pop("n", None)
            for a in ("llm_model", "openie", "llm", "extract_llm", "qa_llm"):
                obj = getattr(self._rag, a, None)
                if obj is None:
                    continue
                _scrub(obj)
                inner = getattr(obj, "llm", None)
                if inner is not None:
                    _scrub(inner)

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._init_remem()
        docs = []
        for s in sessions[:up_to_session]:
            lines = []
            for turn in s["dialogue"]:
                role = turn["role"].capitalize()
                lines.append(f"{role}: {turn['content']}")
            docs.append("\n".join(lines))
        if docs:
            self._rag.index(docs)

    def probe(self, question: str) -> str:
        if self._rag is None:
            raise RuntimeError("REMem not initialised — call ingest() first")
        results = self._rag.rag_for_qa(queries=[question])
        solutions = results[0]
        return solutions[0].answer if solutions else ""

    def reset(self):
        import shutil
        if os.path.exists(self._save_dir):
            shutil.rmtree(self._save_dir, ignore_errors=True)
        self._rag = None


class AMemAdapter(BaseSystemAdapter):
    """
    Adapter for A-Mem (Agentic Memory). ChromaDB-backed memory with LLM evolution.
    No built-in QA — uses search() + external LLM for answer generation.

    Optimisations over the naive approach:
    - Incremental ingest: only new sessions are ingested per window (O(N) vs O(N²))
    - Persistent state: ChromaDB + memories dict are saved to disk after each
      window's ingest, so process restarts skip already-ingested turns.
    """

    AMEM_ROOT = Path(__file__).resolve().parent.parent / "AMem"
    _PERSIST_BASE = Path("/tmp/amem_persist")

    def __init__(
        self,
        api_key: str,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
    ):
        self._api_key = api_key
        self._llm_api_key = llm_api_key or api_key
        self._llm_base_url = llm_base_url
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._system = None
        self._ingested_user_id = None
        self._last_session_index = 0
        self.user_id = None  # Set by main loop; needed for hasattr() check

        amem_path = str(self.AMEM_ROOT)
        if amem_path not in sys.path:
            sys.path.insert(0, amem_path)

    def name(self) -> str:
        return "amem"

    def _persist_dir(self, user_id: str) -> Path:
        """Per-user persistence directory."""
        safe = str(user_id).replace("/", "_")[:40]
        return self._PERSIST_BASE / safe

    def _state_path(self, user_id: str) -> Path:
        return self._persist_dir(user_id) / "amem_state.pkl"

    def _ensure_system(self, persist_directory: str = None):
        """Create the AMem system once, reuse across windows."""
        if self._system is None:
            from agentic_memory.memory_system import AgenticMemorySystem
            self._system = AgenticMemorySystem(
                model_name=self._embedding_model,
                llm_backend="openai",
                llm_model=self._llm_model,
                api_key=self._llm_api_key,
                persist_directory=persist_directory,
            )
            # AMem's OpenAIController doesn't expose base_url. Monkey-patch its
            # underlying OpenAI client so memory-evolution LLM calls hit Gemini's
            # OpenAI-compat endpoint (or any other compat layer).
            if self._llm_base_url:
                from openai import OpenAI as _OAI
                import httpx as _httpx
                self._system.llm_controller.llm.client = _OAI(
                    api_key=self._llm_api_key,
                    base_url=self._llm_base_url,
                    timeout=30.0,
                    http_client=_httpx.Client(
                        http2=False,
                        timeout=_httpx.Timeout(30.0, connect=10.0),
                    ),
                )

    def _save_state(self):
        """Persist memories dict + counters to disk (ChromaDB persists itself)."""
        import pickle
        uid = self._ingested_user_id
        if uid is None or self._system is None:
            return
        path = self._state_path(uid)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "memories": self._system.memories,
            "evo_cnt": self._system.evo_cnt,
            "last_session_index": self._last_session_index,
            "user_id": uid,
        }
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(state, f)
        tmp.rename(path)

    def _load_state(self, user_id: str) -> bool:
        """Try to restore memories dict + counters from disk. Returns True on success."""
        import pickle
        path = self._state_path(user_id)
        if not path.exists():
            return False
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
            if state.get("user_id") != user_id:
                return False
            self._system.memories = state["memories"]
            self._system.evo_cnt = state.get("evo_cnt", 0)
            self._last_session_index = state.get("last_session_index", 0)
            self._ingested_user_id = user_id
            return True
        except Exception as e:
            print(f"      [amem] Warning: failed to load state: {e}")
            return False

    def _clear_data(self):
        """Clear memory data by deleting+recreating collection."""
        if self._system is not None:
            self._system.memories.clear()
            self._system.evo_cnt = 0
            try:
                retriever = self._system.retriever
                retriever.client.delete_collection("memories")
                retriever.collection = retriever.client.get_or_create_collection(
                    name="memories",
                    embedding_function=retriever.embedding_function,
                )
            except Exception as e:
                print(f"      [amem] Warning: collection reset failed: {e}")

    def _clear_persist(self, user_id: str):
        """Remove on-disk persistence for a user."""
        import shutil
        d = self._persist_dir(user_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    def ingest(self, sessions: list[dict], up_to_session: int):
        current_user = getattr(self, "user_id", None)

        # User changed → destroy old system, create new one with fresh persist dir
        if current_user != self._ingested_user_id:
            # Clean up old user's persist if system exists
            if self._system is not None:
                self._system = None  # drop old system (closes old PersistentClient)
            # Clear old user's on-disk data
            if current_user is not None:
                self._clear_persist(current_user)
            # Create new system with per-user persist directory
            persist = str(self._persist_dir(current_user)) if current_user else None
            self._ensure_system(persist_directory=persist)
            # Try to restore from checkpoint
            if current_user and self._load_state(current_user):
                print(f"      [amem] Restored state: {len(self._system.memories)} memories, "
                      f"last_session={self._last_session_index}")
            else:
                self._clear_data()
                self._last_session_index = 0
            self._ingested_user_id = current_user

        self._ensure_system(
            persist_directory=str(self._persist_dir(current_user)) if current_user else None
        )

        # Safety: if window went backwards, full reset
        if up_to_session < self._last_session_index:
            self._clear_data()
            self._last_session_index = 0

        # Incremental ingest: only new sessions
        if self._last_session_index < up_to_session:
            for s in sessions[self._last_session_index:up_to_session]:
                timestamp = s.get("start_time", "")
                ts_fmt = ""
                if timestamp:
                    try:
                        dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                        ts_fmt = dt.strftime("%Y%m%d%H%M")
                    except Exception:
                        ts_fmt = ""
                for turn in s["dialogue"]:
                    role = turn["role"].capitalize()
                    content = f"{role}: {turn['content']}"
                    self._system.add_note(
                        content=content,
                        time=ts_fmt or None,
                    )
            self._last_session_index = up_to_session
            # Checkpoint after each window's ingest
            self._save_state()

    def probe(self, question: str) -> str:
        if self._system is None:
            raise RuntimeError("AMem not initialised — call ingest() first")
        # Retrieve memories then generate answer via OpenAI
        results = self._system.search(query=question, k=10)
        memories_str = "\n".join(
            f"- {r['content']}" for r in results
        ) if results else "(no memories found)"

        from openai import OpenAI
        _client_kwargs = {"api_key": self._llm_api_key}
        if self._llm_base_url:
            _client_kwargs["base_url"] = self._llm_base_url
        client = OpenAI(**_client_kwargs)
        system_prompt = (
            "You are the user's AI assistant. Answer the question based on the "
            "provided memories. If the memories don't contain relevant information, "
            "say you don't know.\n\nUser Memories:\n" + memories_str
        )
        _NO_TEMP = {"gpt-5-mini", "o1", "o1-mini", "o1-preview", "o3", "o3-mini"}
        max_tokens = 4096 if self._llm_model in _NO_TEMP else 512
        gen_kwargs = dict(
            model=self._llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            max_completion_tokens=max_tokens,
        )
        if self._llm_model not in _NO_TEMP:
            gen_kwargs["temperature"] = 0.0
        response = client.chat.completions.create(**gen_kwargs)
        return response.choices[0].message.content or ""

    def reset(self):
        # No-op within a user. The actual clear happens lazily in ingest()
        # when user_id changes. This preserves the incremental memory state
        # across window iterations of the same user.
        pass


class MemTAdapter(BaseSystemAdapter):
    """
    Adapter for Mem-T. RL-trained memory manager with structured memory stores.
    Uses MemoryBuilder for ingestion and MemoryRetriever for probing.
    Requires a ChromaDB server running (default localhost:8070).
    """

    MEMT_ROOT = Path(__file__).resolve().parent.parent / "MemT"

    def __init__(
        self,
        api_key: str,
        llm_model: str = "gpt-4o-mini",
        chroma_host: str = "localhost",
        chroma_port: int = 8070,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
    ):
        self._api_key = api_key
        self._llm_api_key = llm_api_key or api_key
        self._llm_base_url = llm_base_url
        self._llm_model = llm_model
        self._chroma_host = chroma_host
        self._chroma_port = chroma_port
        self._sample_id = None
        self._vector_db = None
        self._retriever = None
        # Per-user state for incremental ingest across windows. Without this
        # MemT runs `from_scratch=True` and re-ingests all sessions[0,N) at
        # every window — O(N^2) work that puts W8 of a single user out of
        # reach (~280h). With incremental ingest collections persist across
        # windows of the same user; we feed only sessions[last,now).
        self._ingested_user_id = None
        self._last_session_index = 0
        self._global_turn_idx = 0
        self.user_id = None  # Set by pipeline before ingest(); used for parallel-safe collection naming

        memt_path = str(self.MEMT_ROOT)
        if memt_path not in sys.path:
            sys.path.insert(0, memt_path)

    def name(self) -> str:
        return "memt"

    def _make_config(self):
        from config import SystemConfig, VectorDBConfig, LLMConfig, MemoryConfig
        return SystemConfig(
            vector_db=VectorDBConfig(
                backend="chroma",
                db_type="http",
                host=self._chroma_host,
                port=self._chroma_port,
                # Never auto-wipe at config init — we manage wiping ourselves
                # in ingest() on user-change so within a user, MemoryBuilder
                # appends to existing collections instead of rebuilding.
                from_scratch=False,
            ),
            memory=MemoryConfig(),
            llm=LLMConfig(
                strong_model=self._llm_model,
                strong_api_key=self._api_key,
            ),
            USE_LOCAL_LLM=False,
        )

    def _wipe_collections(self, sample_id: str):
        if self._vector_db is None or not sample_id:
            return
        for suffix in ("turns", "facts", "experiences", "personas", "summary"):
            try:
                self._vector_db.delete_collection(f"{sample_id}_{suffix}")
            except Exception:
                pass

    def ingest(self, sessions: list[dict], up_to_session: int):
        from vector_db import VectorDBFactory
        from memory_formation import MemoryFormation
        from memory_update import MemoryUpdate
        from memory_builder import MemoryBuilder
        from memory_retrieval import MemoryRetriever
        from llm_api import OpenAIAPIClient

        current_user = getattr(self, "user_id", None) or "default"
        _uid_clean = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(current_user))[:60]
        new_sample_id = f"memt_{_uid_clean}"

        config = self._make_config()
        if self._vector_db is None:
            self._vector_db = VectorDBFactory.create_db(config.vector_db)

        # User changed → wipe BOTH the previous user's leftovers AND the new
        # user's collections (in case stale data from a prior process exists)
        # then reset incremental counters.
        if self._ingested_user_id != current_user:
            if self._sample_id and self._sample_id != new_sample_id:
                self._wipe_collections(self._sample_id)
            self._wipe_collections(new_sample_id)
            self._last_session_index = 0
            self._global_turn_idx = 0
            self._ingested_user_id = current_user
        self._sample_id = new_sample_id

        # Defensive: window must monotonically increase. If runner asks for
        # an earlier window for the same user (shouldn't happen in normal
        # flow), full reset to keep semantics correct.
        if up_to_session < self._last_session_index:
            self._wipe_collections(new_sample_id)
            self._last_session_index = 0
            self._global_turn_idx = 0

        # Feed only NEW sessions [last_session_index, up_to_session).
        new_sessions = sessions[self._last_session_index:up_to_session]
        _llm_kwargs = dict(model=self._llm_model, api_key=self._llm_api_key)
        if self._llm_base_url:
            _llm_kwargs["base_url"] = self._llm_base_url
        llm_client = OpenAIAPIClient(**_llm_kwargs)

        if new_sessions:
            formation = MemoryFormation(llm_client)
            update = MemoryUpdate(llm_client, self._vector_db)
            builder = MemoryBuilder(self._vector_db, formation, update, config)

            conversations = []
            for idx_offset, s in enumerate(new_sessions):
                real_idx = self._last_session_index + idx_offset
                session_turns = []
                for turn in s["dialogue"]:
                    speaker = turn["role"]
                    session_turns.append({
                        "turn_id": f"t_{self._global_turn_idx:05d}",
                        "text": turn["content"],
                        "speaker": speaker,
                    })
                    self._global_turn_idx += 1
                conversations.append({
                    "session_id": f"session_{real_idx:03d}",
                    "session_turns": session_turns,
                    "metadata": {
                        "sample_id": new_sample_id,
                        "session_time": s.get("start_time", ""),
                        "speaker_a": "User",
                        "speaker_b": "Assistant",
                    },
                })

            sample = {"conversation": conversations}
            builder.build_from_sample(sample)
            self._last_session_index = up_to_session

        # Always rebuild a fresh retriever pointing at the (possibly grown)
        # collections — MemoryRetriever caches collection handles internally.
        self._retriever = MemoryRetriever(self._vector_db, llm_client, config)

    def probe(self, question: str) -> str:
        if self._retriever is None or self._sample_id is None:
            raise RuntimeError("Mem-T not initialised — call ingest() first")
        result = self._retriever.retrieve_and_answer(
            user_query=question,
            sample_id=self._sample_id,
        )
        return result.get("answer", "")

    def reset(self):
        # IMPORTANT: must NOT wipe collections here. The runner calls reset()
        # before each window's ingest(), but for MemT we want collections to
        # PERSIST across windows of the same user — that is the whole point
        # of incremental ingest. Per-user wipe happens inside ingest() on
        # user-change. Just clear the retriever handle so the next ingest
        # rebuilds it against the (possibly grown) collections.
        self._retriever = None
        self._sample_id = None


class MemMachineCloudAdapter(BaseSystemAdapter):
    """
    Adapter for MemMachine hosted Platform (api.memmachine.ai).

    Per-user isolation is by project (one project per user, not per window),
    because the cloud filter parser rejects hyphenated UUID values and a
    fresh project per window blows the account-wide memory-count quota: each
    new window's project would re-ingest sessions[0..end_window] from scratch,
    summing to ~5× the cumulative W8 message count over a single user. Under
    the shared-project scheme each user pays only W8_cumulative once via
    incremental delta ingest.

    Contract:
      - reset() is a no-op across windows of the same user (the runner calls
        it before every window; we keep the project alive).
      - ingest(sessions, up_to_session) only sends sessions[_cursor.._end].
      - When self.user_id changes between ingest() calls, the previous
        user's project is deleted and a fresh one is allocated with cursor=0.

    Semantic equivalence vs the per-window fresh-project scheme: at the time
    of any window's probes, the project contains exactly sessions[0..end_W]
    in both schemes (we go in window order, and probes for W run after
    ingesting up to end_W and before ingesting W+1). The only deviation is
    that under the shared scheme, earlier sessions sit in the project for
    longer wall-clock time, so any cloud-side background consolidation may
    behave slightly differently from a fresh-project per window.

    The cloud REST surface uses /v2/... but the pypi memmachine-client v0.3.x
    targets /api/v2/...; we therefore use raw requests to keep the path
    contract stable.
    """

    DEFAULT_BASE_URL = "https://api.memmachine.ai"

    def __init__(
        self,
        *,
        api_key: str,
        llm_api_key: str,
        base_url: str | None = None,
        llm_model: str = "gpt-4o-mini",
        retrieval_limit: int = 5,
        namespace: str = "memtrace",
        llm_endpoint: str | None = None,
        answer_base_url: str | None = None,
        request_timeout: int = 120,
    ):
        import requests
        from openai import OpenAI

        self._api_key = api_key
        self._base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self._llm_model = llm_model
        self._retrieval_limit = max(1, retrieval_limit)
        self._namespace = namespace.strip() or "memtrace"
        self._request_timeout = request_timeout
        self._llm_endpoint = llm_endpoint or os.environ.get("OPENAI_BASE_URL") or OPENAI_DEFAULT_BASE_URL
        self._answer_client = OpenAI(
            api_key=llm_api_key,
            base_url=answer_base_url or self._llm_endpoint,
        )

        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "MemTrace-MemMachine/1.0",
            }
        )

        self.user_id = None
        self._project_id = None  # lazily created on first ingest for a user
        self._project_seq = 0  # increments only on user-change (not per window)
        self._active_user_id = None  # user_id of the live project, for change detection
        self._ingested_up_to = 0  # cursor into sessions list; advanced by ingest()

    def name(self) -> str:
        return f"memmachine_{self._llm_model.replace('/', '_')}"

    def _http_post(self, path: str, body: dict, ok_codes: tuple = (200, 201, 204)) -> dict:
        url = f"{self._base_url}{path}"
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                r = self._session.post(url, json=body, timeout=self._request_timeout)
            except Exception as e:
                last_err = e
                time.sleep(2 * attempt)
                continue
            if r.status_code in ok_codes:
                if not r.text:
                    return {}
                try:
                    return r.json()
                except Exception:
                    return {"_raw": r.text}
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"MemMachine POST {path} -> {r.status_code}: {r.text[:200]}")
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"MemMachine POST {path} -> {r.status_code}: {r.text[:400]}")
        raise RuntimeError(f"MemMachine POST {path} retries exhausted: {last_err}")

    def _scoped_project_id(self) -> str:
        if not self.user_id:
            raise ValueError("MemMachineCloudAdapter requires user_id to be set before use.")
        user_slug = self.user_id.split("-")[0]
        return f"{self._namespace}_{user_slug}_{self._project_seq}"

    def _ensure_project(self):
        if self._project_id is not None:
            return
        pid = self._scoped_project_id()
        # Best-effort cleanup of stale state with the same id (e.g. a previous
        # crashed run). The endpoint accepts a missing project gracefully.
        try:
            self._session.post(
                f"{self._base_url}/v2/projects/delete",
                json={"project_id": pid},
                timeout=30,
            )
        except Exception:
            pass
        self._http_post(
            "/v2/projects",
            {
                "project_id": pid,
                "description": f"MemTrace probe run for user {self.user_id}",
            },
        )
        self._project_id = pid

    @staticmethod
    def _normalize_role(role: str) -> str:
        r = (role or "user").strip().lower()
        return "assistant" if "assistant" in r else "user"

    @staticmethod
    def _session_to_messages(session: dict, session_idx: int) -> list[dict]:
        out = []
        for turn in session["dialogue"]:
            content = " ".join(str(turn.get("content", "")).split())
            if not content:
                continue
            out.append(
                {
                    "content": content,
                    "role": MemMachineCloudAdapter._normalize_role(turn.get("role", "user")),
                    "metadata": {"session_idx": str(session_idx)},
                }
            )
        return out

    def _switch_user_if_needed(self):
        # When the runner moves to a new user, retire the previous user's
        # project and allocate a fresh slot. Within a single user the
        # project stays alive across all 8 windows.
        if self.user_id == self._active_user_id and self._project_id is not None:
            return
        if self._project_id is not None:
            try:
                self._session.post(
                    f"{self._base_url}/v2/projects/delete",
                    json={"project_id": self._project_id},
                    timeout=30,
                )
            except Exception:
                pass
        self._project_id = None
        self._ingested_up_to = 0
        self._project_seq += 1
        self._active_user_id = self.user_id

    def ingest(self, sessions: list[dict], up_to_session: int):
        self._switch_user_if_needed()
        self._ensure_project()
        # Incremental: only push sessions we haven't sent yet for this user.
        start = self._ingested_up_to
        if up_to_session <= start:
            return
        for s_idx in range(start, up_to_session):
            messages = self._session_to_messages(sessions[s_idx], s_idx)
            if not messages:
                continue
            self._http_post(
                "/v2/memories",
                {
                    "project_id": self._project_id,
                    "messages": messages,
                    "types": ["episodic"],
                },
            )
        self._ingested_up_to = up_to_session

    @staticmethod
    def _format_episodes(episodes: list[dict]) -> list[str]:
        out = []
        for ep in episodes:
            content = (ep.get("content") or "").strip()
            if not content:
                continue
            ts = ep.get("created_at", "")
            producer = ep.get("producer_role") or ep.get("producer_id") or "user"
            out.append(f"[{ts}] ({producer}) {content}")
        return out

    def _search_payload_to_context(self, payload: dict) -> str:
        content = (payload or {}).get("content", {})
        em = content.get("episodic_memory") or {}
        ltm = (em.get("long_term_memory") or {}).get("episodes") or []
        stm = (em.get("short_term_memory") or {}).get("episodes") or []
        sm = content.get("semantic_memory") or []

        lines = []
        ltm_lines = self._format_episodes(ltm)
        if ltm_lines:
            lines.append("[Long-term episodic]")
            lines.extend(f"- {x}" for x in ltm_lines)
        stm_lines = self._format_episodes(stm)
        if stm_lines:
            lines.append("[Short-term episodic]")
            lines.extend(f"- {x}" for x in stm_lines)
        if sm:
            lines.append("[Semantic]")
            for s in sm:
                if isinstance(s, dict):
                    lines.append(f"- {json.dumps(s)[:300]}")
                else:
                    lines.append(f"- {str(s)[:300]}")
        return "\n".join(lines).strip()

    @staticmethod
    def _supports_explicit_temperature(model_name: str) -> bool:
        return "gpt-5" not in model_name.lower()

    def probe(self, question: str) -> str:
        self._ensure_project()
        payload = self._http_post(
            "/v2/memories/search",
            {
                "project_id": self._project_id,
                "query": question,
                "limit": self._retrieval_limit,
            },
        )
        context = self._search_payload_to_context(payload)
        if not context:
            return "I don't know."

        kwargs = {
            "model": self._llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are answering a benchmark question using memories retrieved from "
                        "the MemMachine memory system. Use only the retrieved memories below. "
                        "If the evidence is insufficient, explicitly say you don't know."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"[Retrieved MemMachine memories]\n{context}\n\n"
                        f"[Question]\n{question}\n\n"
                        "[Answer instructions]\nRespond in 1-3 short sentences."
                    ),
                },
            ],
            "max_completion_tokens": 512,
        }
        if self._supports_explicit_temperature(self._llm_model):
            kwargs["temperature"] = 0.0
        response = self._answer_client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "").strip() or "I don't know."

    def reset(self):
        # No-op for cross-window resets within the same user; the project
        # stays alive and ingest() pushes only the new sessions per window.
        # User-change is detected lazily by _switch_user_if_needed() on the
        # next ingest() call, where self.user_id has already been updated by
        # the runner.
        return


# ─────────────────────── Adapter Factory ───────────────────────


def _get_required_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        print(f"ERROR: Missing required environment variable: {name}")
        sys.exit(1)
    return value


def _get_int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError:
        print(f"ERROR: Environment variable {name} must be an integer, got {value!r}")
        sys.exit(1)


def _get_float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        print(f"ERROR: Environment variable {name} must be a float, got {value!r}")
        sys.exit(1)

SYSTEM_CONFIGS = {
    "gemini": ("longcontext", "gemini", "gemini-3-flash-preview", "GOOGLE_API_KEY"),
    "gpt5nano": ("longcontext", "openai", "gpt-5-nano", "OPENAI_API_KEY"),
    "qwen35": ("longcontext", "qwen", "Qwen/Qwen3.5", "QWEN_API_KEY"),
    "gpt4omini": ("longcontext", "openai", "gpt-4o-mini", "OPENAI_API_KEY"),
    "bm25": ("bm25", None, None, "OPENAI_API_KEY"),
    "mem0": ("mem0", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    "mirix": ("mirix", None, "gpt-4o-mini", "MIRIX_API_KEY"),
    "mirixproxy": ("mirixproxy", None, "text-embedding-3-small", "OPENAI_API_KEY"),
    "denseemb": ("denseemb", None, "text-embedding-3-small", "OPENAI_API_KEY"),
    "qwen3emb": ("qwen3emb", None, "Qwen/Qwen3-Embedding-4B", None),
    "simplemem": ("simplemem", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    "hipporag": ("hipporag", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    "remem": ("remem", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    "amem": ("amem", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    "memt": ("memt", None, "gpt-4o-mini", "OPENAI_API_KEY"),
    # MemMachine hosted Platform (api.memmachine.ai); requires MEMMACHINE_API_KEY.
    # Per-(user, window) isolation is by project; backbone is the shared
    # gpt-4o-mini answer generator, matching other external-memory main rows.
    "memmachine": ("memmachine", None, "gpt-4o-mini", "MEMMACHINE_API_KEY"),
    # Gemini-backbone variants (LLM via Google's OpenAI-compat endpoint;
    # embeddings still go to OpenAI text-embedding-3-small).
    "mem0_gemini": ("mem0", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    "remem_gemini": ("remem", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    "amem_gemini": ("amem", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    "memt_gemini": ("memt", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    "hipporag_gemini": ("hipporag", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    # MIRIX cloud server has its own model whitelist that does not include
    # `gemini-2.5-flash`. Closest supported Gemini Flash is the preview line.
    "mirix_gemini": ("mirix", None, "gemini-3-flash-preview", "MIRIX_API_KEY"),
    # Faster lite Gemini variant for MemT only — used because MemT's
    # per-turn memory-formation pipeline runs ~7 LLM calls/turn making
    # Gemini-2.5-flash impractical for full 8 windows.
    "memt_gemini_lite": ("memt", None, "gemini-2.5-flash-lite", "OPENAI_API_KEY"),
    # H2 intervention: mem0 with retrieval scores surfaced to the answering LLM.
    # Same backbone as mem0_gemini, only difference is the probe-time prompt
    # exposes [score=X.XX] for each memory. Lets us test whether confidence
    # opacity drives backbone-coupling (compare shift between gpt-4o-mini and
    # Gemini for vanilla mem0 vs mem0+score).
    "mem0_score_gemini": ("mem0_score", None, "gemini-2.5-flash", "OPENAI_API_KEY"),
    "mem0_score": ("mem0_score", None, "gpt-4o-mini", "OPENAI_API_KEY"),
}

# Map a system name to its Gemini-backbone overrides. Membership in this
# dict toggles the OpenAI-compat layer pointing at Google.
_GEMINI_BACKBONE_SYSTEMS = {
    "mem0_gemini",
    "mem0_score_gemini",
    "remem_gemini",
    "amem_gemini",
    "memt_gemini",
    "memt_gemini_lite",
    "hipporag_gemini",
    "mirix_gemini",
}


def create_adapter(system_name: str, model_override: str | None = None) -> BaseSystemAdapter:
    if system_name not in SYSTEM_CONFIGS:
        print(f"ERROR: Unknown system '{system_name}'. Available: {list(SYSTEM_CONFIGS.keys())}")
        sys.exit(1)

    kind, provider, model, env_key = SYSTEM_CONFIGS[system_name]
    if model_override:
        model = model_override

    # Gemini-backbone overrides for the OpenAI-compat layer. The constituent
    # adapter still uses provider="openai" toward the Gemini endpoint; only
    # base_url + api_key get rerouted. Embeddings remain on OpenAI.
    _gem_llm_api_key: str | None = None
    _gem_llm_base_url: str | None = None
    if system_name in _GEMINI_BACKBONE_SYSTEMS:
        _gem_llm_api_key = _get_required_env("GOOGLE_API_KEY")
        _gem_llm_base_url = GEMINI_OPENAI_COMPAT_URL

    if kind == "longcontext":
        api_key = _get_required_env(env_key)
        return LongContextAdapter(
            provider,
            model,
            api_key,
            max_input_tokens=_get_int_env("MEMTRACE_LONGCONTEXT_MAX_INPUT_TOKENS", 90000),
            max_output_tokens=_get_int_env("MEMTRACE_LONGCONTEXT_MAX_OUTPUT_TOKENS", 768),
            temperature=_get_float_env("MEMTRACE_LONGCONTEXT_TEMPERATURE", 0.0),
        )
    elif kind == "bm25":
        return BM25Adapter(
            _get_required_env("OPENAI_API_KEY"),
            generation_model=os.environ.get("MEMTRACE_BM25_GENERATION_MODEL", "gpt-4o-mini"),
        )
    elif kind == "mem0" or kind == "mem0_score":
        _surface = (kind == "mem0_score")
        _mem0_model = (
            model
            if _gem_llm_base_url
            else os.environ.get("MEMTRACE_MEM0_GENERATION_MODEL", model or "gpt-4o-mini")
        )
        return Mem0Adapter(
            _get_required_env("OPENAI_API_KEY"),
            generation_model=_mem0_model,
            llm_temperature=_get_float_env("MEMTRACE_MEM0_TEMPERATURE", 0.0),
            llm_max_tokens=_get_int_env("MEMTRACE_MEM0_MAX_TOKENS", 16000),
            llm_api_key=_gem_llm_api_key,
            llm_base_url=_gem_llm_base_url,
            embedding_api_key=_get_required_env("OPENAI_API_KEY"),
            embedding_base_url=None,
            surface_scores=_surface,
        )
    elif kind == "mirix":
        # When using Gemini backbone, both LLM and answer models route to
        # Gemini's OpenAI-compat endpoint with GOOGLE_API_KEY. Embedding
        # endpoint and key are pinned to OpenAI proper.
        _mirix_llm_endpoint = (
            _gem_llm_base_url
            if _gem_llm_base_url
            else os.environ.get("MEMTRACE_MIRIX_LLM_ENDPOINT")
        )
        _mirix_answer_base_url = (
            _gem_llm_base_url
            if _gem_llm_base_url
            else os.environ.get("MEMTRACE_MIRIX_ANSWER_BASE_URL")
        )
        _mirix_llm_api_key = _gem_llm_api_key or _get_required_env("OPENAI_API_KEY")
        _mirix_answer_model = (
            model
            if _gem_llm_base_url
            else os.environ.get("MEMTRACE_MIRIX_GENERATION_MODEL", "gpt-4o-mini")
        )
        return OfficialMirixAdapter(
            mirix_api_key=_get_required_env("MIRIX_API_KEY"),
            llm_api_key=_mirix_llm_api_key,
            mirix_api_url=os.environ.get("MIRIX_API_URL"),
            llm_model=os.environ.get("MEMTRACE_MIRIX_MODEL", model),
            topic_model=os.environ.get("MEMTRACE_MIRIX_TOPIC_MODEL"),
            embedding_model=os.environ.get("MEMTRACE_MIRIX_EMBEDDING_MODEL", "text-embedding-3-small"),
            answer_model=_mirix_answer_model,
            retrieval_limit=_get_int_env("MEMTRACE_MIRIX_LIMIT", 5),
            namespace=os.environ.get("MEMTRACE_MIRIX_NAMESPACE", "memtrace"),
            fade_after_days=(
                _get_int_env("MEMTRACE_MIRIX_FADE_AFTER_DAYS", 30)
                if os.environ.get("MEMTRACE_MIRIX_FADE_AFTER_DAYS") not in (None, "")
                else None
            ),
            expire_after_days=(
                _get_int_env("MEMTRACE_MIRIX_EXPIRE_AFTER_DAYS", 90)
                if os.environ.get("MEMTRACE_MIRIX_EXPIRE_AFTER_DAYS") not in (None, "")
                else None
            ),
            llm_endpoint=_mirix_llm_endpoint,
            answer_base_url=_mirix_answer_base_url,
            embedding_endpoint=OPENAI_DEFAULT_BASE_URL,
            embedding_api_key=_get_required_env("OPENAI_API_KEY"),
            answer_api_key=_mirix_llm_api_key,
        )
    elif kind == "mirixproxy":
        api_key = _get_required_env("OPENAI_API_KEY")
        return MirixAdapter(
            generation_api_key=api_key,
            embedding_api_key=api_key,
            generation_model=os.environ.get("MEMTRACE_MIRIX_GENERATION_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get("MEMTRACE_MIRIX_MODEL", model),
            top_k=_get_int_env("MEMTRACE_MIRIX_TOP_K", 6),
            embedding_batch_size=_get_int_env("MEMTRACE_MIRIX_BATCH_SIZE", 100),
            episodic_chunk_size=_get_int_env("MEMTRACE_MIRIX_EPISODIC_CHUNK_SIZE", 6),
            semantic_chunk_size=_get_int_env("MEMTRACE_MIRIX_SEMANTIC_CHUNK_SIZE", 3),
            system_name="mirixproxy",
        )
    elif kind == "denseemb":
        api_key = _get_required_env("OPENAI_API_KEY")
        return DenseEmbeddingAdapter(
            generation_api_key=api_key,
            embedding_api_key=api_key,
            generation_model=os.environ.get("MEMTRACE_DENSEEMB_GENERATION_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get("MEMTRACE_DENSEEMB_MODEL", model),
            chunk_size=_get_int_env("MEMTRACE_DENSEEMB_CHUNK_SIZE", 5),
            top_k=_get_int_env("MEMTRACE_DENSEEMB_TOP_K", 10),
            embedding_batch_size=_get_int_env("MEMTRACE_DENSEEMB_BATCH_SIZE", 100),
            system_name="denseemb",
        )
    elif kind == "qwen3emb":
        # Local Qwen embedding endpoint + OpenAI generation baseline.
        return DenseEmbeddingAdapter(
            generation_api_key=_get_required_env("OPENAI_API_KEY"),
            generation_model=os.environ.get("MEMTRACE_QWEN3EMB_GENERATION_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get("MEMTRACE_QWEN3EMB_MODEL", model),
            chunk_size=_get_int_env("MEMTRACE_QWEN3EMB_CHUNK_SIZE", 5),
            embedding_api_key=(
                os.environ.get("MEMTRACE_QWEN3EMB_API_KEY")
                or os.environ.get("QWEN_API_KEY")
                or "EMPTY"
            ),
            emb_base_url=os.environ.get("MEMTRACE_QWEN3EMB_BASE_URL", "http://localhost:8000/v1"),
            gen_base_url=os.environ.get("MEMTRACE_QWEN3EMB_GEN_BASE_URL"),
            top_k=_get_int_env("MEMTRACE_QWEN3EMB_TOP_K", 10),
            embedding_batch_size=_get_int_env("MEMTRACE_QWEN3EMB_BATCH_SIZE", 32),
            system_name="qwen3emb",
        )
    elif kind == "simplemem":
        return SimpleMemAdapter(
            api_key=_get_required_env("OPENAI_API_KEY"),
            generation_model=os.environ.get("MEMTRACE_SIMPLEMEM_MODEL", model),
            db_path=os.environ.get("MEMTRACE_SIMPLEMEM_DB_PATH"),
        )
    elif kind == "hipporag":
        _hippo_model = model if _gem_llm_base_url else os.environ.get("MEMTRACE_HIPPORAG_LLM_MODEL", model)
        return HippoRAGAdapter(
            llm_model=_hippo_model,
            embedding_model=os.environ.get("MEMTRACE_HIPPORAG_EMBEDDING_MODEL", "text-embedding-3-small"),
            save_dir=os.environ.get(
                "MEMTRACE_HIPPORAG_SAVE_DIR",
                f"/tmp/hipporag_memtrace_pid{os.getpid()}",
            ),
            llm_api_key=_gem_llm_api_key,
            llm_base_url=_gem_llm_base_url,
        )
    elif kind == "remem":
        _remem_model = model if _gem_llm_base_url else os.environ.get("MEMTRACE_REMEM_LLM_MODEL", model)
        return REMemAdapter(
            llm_model=_remem_model,
            embedding_model=os.environ.get("MEMTRACE_REMEM_EMBEDDING_MODEL", "text-embedding-3-small"),
            extract_method=os.environ.get("MEMTRACE_REMEM_EXTRACT_METHOD", "episodic_gist"),
            save_dir=os.environ.get(
                "MEMTRACE_REMEM_SAVE_DIR",
                f"/tmp/remem_memtrace_pid{os.getpid()}",
            ),
            llm_api_key=_gem_llm_api_key,
            llm_base_url=_gem_llm_base_url,
        )
    elif kind == "amem":
        _amem_model = model if _gem_llm_base_url else os.environ.get("MEMTRACE_AMEM_LLM_MODEL", model)
        return AMemAdapter(
            api_key=_get_required_env("OPENAI_API_KEY"),
            llm_model=_amem_model,
            embedding_model=os.environ.get("MEMTRACE_AMEM_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            llm_api_key=_gem_llm_api_key,
            llm_base_url=_gem_llm_base_url,
        )
    elif kind == "memt":
        _memt_model = model if _gem_llm_base_url else os.environ.get("MEMTRACE_MEMT_LLM_MODEL", model)
        return MemTAdapter(
            api_key=_get_required_env("OPENAI_API_KEY"),
            llm_model=_memt_model,
            chroma_host=os.environ.get("MEMTRACE_MEMT_CHROMA_HOST", "localhost"),
            chroma_port=_get_int_env("MEMTRACE_MEMT_CHROMA_PORT", 8070),
            llm_api_key=_gem_llm_api_key,
            llm_base_url=_gem_llm_base_url,
        )
    elif kind == "memmachine":
        # Hosted MemMachine Platform: base URL defaults to api.memmachine.ai
        # unless MEMMACHINE_API_URL is set (for self-hosted deployments).
        _mm_llm_model = (
            model
            if _gem_llm_base_url
            else os.environ.get("MEMTRACE_MEMMACHINE_LLM_MODEL", model or "gpt-4o-mini")
        )
        _mm_llm_api_key = _gem_llm_api_key or _get_required_env("OPENAI_API_KEY")
        return MemMachineCloudAdapter(
            api_key=_get_required_env("MEMMACHINE_API_KEY"),
            llm_api_key=_mm_llm_api_key,
            base_url=os.environ.get("MEMMACHINE_API_URL") or None,
            llm_model=_mm_llm_model,
            retrieval_limit=_get_int_env("MEMTRACE_MEMMACHINE_LIMIT", 5),
            namespace=os.environ.get("MEMTRACE_MEMMACHINE_NAMESPACE", "memtrace"),
            llm_endpoint=os.environ.get("MEMTRACE_MEMMACHINE_LLM_ENDPOINT"),
            answer_base_url=_gem_llm_base_url,
            request_timeout=_get_int_env("MEMTRACE_MEMMACHINE_TIMEOUT", 120),
        )
    else:
        print(f"ERROR: Adapter '{kind}' not yet implemented.")
        sys.exit(1)


# ─────────────────────── Main Runner ───────────────────────

RETRYABLE_ERROR_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "RATE_LIMIT",
    "TIMEOUT",
)

NON_RETRYABLE_ERROR_MARKERS = (
    "REQUEST TOO LARGE",
    "INPUT OR OUTPUT TOKENS MUST BE REDUCED",
    "MODEL OUTPUT LIMIT WAS REACHED",
    "MAX_TOKENS OR MODEL OUTPUT LIMIT WAS REACHED",
    "CONTEXT_LENGTH_EXCEEDED",
)


def is_retryable_error(exc: Exception) -> bool:
    text = str(exc).upper()
    if any(marker in text for marker in NON_RETRYABLE_ERROR_MARKERS):
        return False
    return any(marker in text for marker in RETRYABLE_ERROR_MARKERS)


def save_probe_result(
    *,
    results: list[dict],
    result_index: dict[tuple[str, str, str], int],
    output_path: Path,
    adapter: BaseSystemAdapter,
    probe: dict,
    window_id: str,
    window_end: int,
    question_type: str,
    question: str,
    response: str,
    elapsed: float,
):
    result = {
        "kp_id": probe["kp_id"],
        "kp_type": probe["kp_type"],
        "window_id": window_id,
        "window_end_session": window_end,
        "question_type": question_type,
        "question": question,
        "response": response,
        "expected_state": probe["expected_state"],
        "ground_truth_current": probe.get("ground_truth_current"),
        "ground_truth_historical": probe.get("ground_truth_historical"),
        "ground_truth_trajectory": probe.get("ground_truth_trajectory"),
        "elapsed_seconds": round(elapsed, 2),
        "system": adapter.name(),
    }
    result.update(adapter.last_probe_metadata())
    r_key = (probe["kp_id"], window_id, question_type)
    if r_key in result_index:
        results[result_index[r_key]] = result
    else:
        result_index[r_key] = len(results)
        results.append(result)

    output_data = {
        "system": adapter.name(),
        "user_id": probe.get("user_id"),
        "probes": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)


def run_probes_for_user(adapter: BaseSystemAdapter, user: dict, sessions: list[dict],
                        question_types: list[str], output_path: Path,
                        kp_types: set[str] | None = None,
                        max_retries: int = 4, retry_base_seconds: float = 1.5) -> list[dict]:
    """Run all probes for a single user on a single system."""
    results = []

    # Load existing results for resume
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        results = existing.get("probes", [])
        result_index = {
            (r["kp_id"], r["window_id"], r["question_type"]): idx
            for idx, r in enumerate(results)
        }
        # Only successful probes are considered done.
        # Failed probes are retried on the next run.
        done_keys = {
            (r["kp_id"], r["window_id"], r["question_type"])
            for r in results
            if not str(r.get("response", "")).startswith("[ERROR:")
        }
    else:
        result_index = {}
        done_keys = set()

    selected_probes = [
        p for p in user["probes"]
        if kp_types is None or p.get("kp_type") in kp_types
    ]

    # Group probes by window (ingest once per window for external memory systems)
    windows_sorted = sorted(set(p["window_end_session"] for p in selected_probes))

    for window_end in windows_sorted:
        window_probes = [p for p in selected_probes if p["window_end_session"] == window_end]
        if not window_probes:
            continue

        window_id = window_probes[0]["window_id"]
        print(f"    Window {window_id} (sessions [0, {window_end}))...")

        # Reset before each window so stateful systems (e.g., Mem0) do not
        # accumulate duplicate ingestion across windows.
        max_ingest_retries = 3
        ingest_ok = False
        last_ingest_err = None
        for _ingest_attempt in range(1, max_ingest_retries + 1):
            try:
                adapter.reset()
                if hasattr(adapter, "user_id"):
                    adapter.user_id = user["user_id"]

                # Ingest up to this window (exclusive index)
                adapter.ingest(sessions, window_end)
                ingest_ok = True
                break
            except Exception as _e:
                last_ingest_err = _e
                print(f"      INGEST ERROR on {window_id} (attempt {_ingest_attempt}/{max_ingest_retries}): {_e}")
                if _ingest_attempt < max_ingest_retries:
                    import time as _time
                    _time.sleep(30)
        if not ingest_ok:
            for probe in window_probes:
                for q_type in question_types:
                    q_key = f"question_{q_type}"
                    question = probe.get(q_key)
                    if not question:
                        continue
                    if (probe["kp_id"], window_id, q_type) in done_keys:
                        continue
                    save_probe_result(
                        results=results,
                        result_index=result_index,
                        output_path=output_path,
                        adapter=adapter,
                        probe={**probe, "user_id": user["user_id"]},
                        window_id=window_id,
                        window_end=window_end,
                        question_type=q_type,
                        question=question,
                        response=f"[ERROR: ingest failed on {window_id}: {last_ingest_err}]",
                        elapsed=0.0,
                    )
            continue

        # Collect all probe tasks for this window
        probe_tasks = []
        for probe in window_probes:
            for q_type in question_types:
                q_key = f"question_{q_type}"
                question = probe.get(q_key)
                if not question:
                    continue
                if (probe["kp_id"], window_id, q_type) in done_keys:
                    continue
                probe_tasks.append((probe, q_type, question))

        # Execute probes in parallel (read-only, thread-safe)
        probe_workers = int(os.environ.get("MEMTRACE_PROBE_WORKERS", "4"))
        save_lock = threading.Lock()

        def _run_one_probe(task):
            p, qt, q = task
            response = ""
            elapsed = 0.0
            last_error = None
            t0 = time.time()
            for attempt in range(max_retries + 1):
                try:
                    response = adapter.probe(q)
                    elapsed = time.time() - t0
                    last_error = None
                    break
                except Exception as e:
                    last_error = e
                    if attempt >= max_retries or not is_retryable_error(e):
                        break
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        wait_s = max(60, retry_base_seconds * (4 ** attempt))
                    else:
                        wait_s = retry_base_seconds * (2 ** attempt)
                    print(
                        f"      RETRY {attempt + 1}/{max_retries} on {p['kp_id']} "
                        f"after error: {e} | sleep {wait_s:.1f}s"
                    )
                    time.sleep(wait_s)
            if last_error is not None:
                print(f"      ERROR on {p['kp_id']}: {last_error}")
                response = f"[ERROR: {last_error}]"
                elapsed = 0.0
            return p, qt, q, response, elapsed

        with ThreadPoolExecutor(max_workers=probe_workers) as executor:
            futures = {executor.submit(_run_one_probe, t): t for t in probe_tasks}
            for future in tqdm(as_completed(futures), total=len(probe_tasks),
                               desc=f"    Probing window {window_id}", leave=False):
                p, qt, q, response, elapsed = future.result()
                with save_lock:
                    save_probe_result(
                        results=results,
                        result_index=result_index,
                        output_path=output_path,
                        adapter=adapter,
                        probe={**p, "user_id": user["user_id"]},
                        window_id=window_id,
                        window_end=window_end,
                        question_type=qt,
                        question=q,
                        response=response,
                        elapsed=elapsed,
                    )

    return results


def validate_user_results(
    results: list[dict], user_index: int, system_name: str,
    error_rate_threshold: float = 0.15,
    abstention_rate_threshold: float = 0.50,
    early_window_error_threshold: float = 0.50,
) -> list[str]:
    """Validate a single user's probe results. Returns list of issue strings (empty = pass)."""
    issues = []
    if not results:
        issues.append("No probe results produced")
        return issues

    n = len(results)

    # Check 1: Error rate — too many [ERROR:...] responses
    errors = [r for r in results if str(r.get("response", "")).startswith("[ERROR:")]
    error_rate = len(errors) / n
    if error_rate > error_rate_threshold:
        issues.append(
            f"High error rate: {len(errors)}/{n} = {error_rate:.1%} "
            f"(threshold {error_rate_threshold:.0%}). "
            f"Sample: {errors[0]['response'][:120] if errors else ''}"
        )

    # Check 2: Abstention rate — model says "I don't know" too often
    non_error = [r for r in results if not str(r.get("response", "")).startswith("[ERROR:")]
    idk_keywords = ["i don't know", "i don't have", "no information", "not mentioned",
                     "i cannot", "i can't", "not enough information"]
    abstentions = [
        r for r in non_error
        if any(kw in r.get("response", "").lower() for kw in idk_keywords)
    ]
    if non_error:
        abstention_rate = len(abstentions) / len(non_error)
        if abstention_rate > abstention_rate_threshold:
            issues.append(
                f"High abstention rate: {len(abstentions)}/{len(non_error)} = {abstention_rate:.1%} "
                f"(threshold {abstention_rate_threshold:.0%}). "
                f"Model may not be receiving context properly."
            )

    # Check 3: Early window performance — W2 (smallest context) should not be mostly errors
    early_probes = [r for r in non_error if r.get("window_end_session", 99) <= 5]
    if early_probes:
        early_idk = sum(
            1 for r in early_probes
            if any(kw in r.get("response", "").lower() for kw in idk_keywords)
        )
        early_idk_rate = early_idk / len(early_probes)
        if early_idk_rate > early_window_error_threshold:
            issues.append(
                f"High early-window abstention: {early_idk}/{len(early_probes)} = {early_idk_rate:.1%} "
                f"in W2-W5 (threshold {early_window_error_threshold:.0%}). "
                f"Context may not be ingested correctly."
            )

    # Check 4: Empty responses
    empty = [r for r in non_error if not r.get("response", "").strip()]
    if empty:
        issues.append(f"Empty responses: {len(empty)}/{n}")

    # Check 5: Response diversity — if all responses are identical, adapter is broken
    unique_responses = set(r.get("response", "")[:100] for r in non_error)
    if len(non_error) > 10 and len(unique_responses) <= 3:
        issues.append(
            f"Very low response diversity: {len(unique_responses)} unique responses "
            f"across {len(non_error)} probes. Adapter may be returning canned answers."
        )

    # Check 6: Probe count — should roughly match expected
    if n < 200:
        issues.append(
            f"Suspiciously few probes: {n} (expected ~280-900 per user). "
            f"Some windows or question types may be missing."
        )

    return issues


def main():
    parser = argparse.ArgumentParser(description="MemTrace: Run probes")
    parser.add_argument("--index", type=str, required=True)
    parser.add_argument("--system", type=str, required=True,
                        help=f"System to evaluate: {list(SYSTEM_CONFIGS.keys())}")
    parser.add_argument("--sessions-dir", type=str, required=True,
                        help="Directory containing user_XX_sessions.json files")
    parser.add_argument("--output-dir", type=str, default="memtrace_results")
    parser.add_argument("--users", type=str, default=None,
                        help="Comma-separated user indices (default: all)")
    parser.add_argument("--question-types", type=str, default="current,historical,trajectory",
                        help="Comma-separated question types to probe")
    parser.add_argument(
        "--kp-types",
        type=str,
        default=None,
        help="Optional comma-separated knowledge-point types to probe",
    )
    parser.add_argument(
        "--model-override",
        type=str,
        default=None,
        help="Override model name for the selected system",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Max retries for retryable API errors (default: 4)",
    )
    parser.add_argument(
        "--retry-base-seconds",
        type=float,
        default=1.5,
        help="Base backoff seconds for retries (default: 1.5)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run sanity checks after each user completes",
    )
    parser.add_argument(
        "--validate-abort",
        action="store_true",
        help="Abort on first validation failure (implies --validate)",
    )
    args = parser.parse_args()
    if args.validate_abort:
        args.validate = True

    with open(args.index, "r", encoding="utf-8") as f:
        master = json.load(f)

    adapter = create_adapter(args.system, model_override=args.model_override)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = Path(args.sessions_dir)
    raw_types = [x.strip() for x in args.question_types.split(",") if x.strip()]
    valid_types = {"current", "historical", "trajectory"}
    invalid = [x for x in raw_types if x not in valid_types]
    if invalid:
        print(f"ERROR: Invalid question types: {invalid}. Valid: {sorted(valid_types)}")
        sys.exit(1)
    question_types = raw_types
    kp_types = None
    if args.kp_types:
        raw_kp_types = [x.strip() for x in args.kp_types.split(",") if x.strip()]
        valid_kp_types = {
            p.get("kp_type")
            for user in master["users"]
            for p in user.get("probes", [])
            if p.get("kp_type")
        }
        invalid_kp_types = [x for x in raw_kp_types if x not in valid_kp_types]
        if invalid_kp_types:
            print(
                f"ERROR: Invalid kp types: {invalid_kp_types}. "
                f"Valid: {sorted(valid_kp_types)}"
            )
            sys.exit(1)
        kp_types = set(raw_kp_types)

    # Select users
    if args.users:
        user_indices = [int(x) for x in args.users.split(",")]
        users_to_run = [u for u in master["users"] if u["user_index"] in user_indices]
    else:
        users_to_run = master["users"]

    print(f"System: {adapter.name()}")
    print(f"Users: {len(users_to_run)}")
    print(f"Question types: {question_types}")
    print(f"KP types: {sorted(kp_types) if kp_types else 'all'}")
    print(f"Output: {output_dir}/")

    total_probes = 0
    for user in tqdm(users_to_run, desc="Overall Progress"):
        print(f"\n  User {user['user_index']}: {user['user_id'][:20]}... "
              f"({len(user['probes'])} probes)")

        # Load sessions
        sessions_path = sessions_dir / user["sessions_file"]
        if not sessions_path.exists():
            print(f"    SKIP: {sessions_path} not found. Run prepare_all_users.py --save-sessions first.")
            continue

        with open(sessions_path, "r", encoding="utf-8") as f:
            sessions = json.load(f)

        adapter.reset()
        if hasattr(adapter, 'user_id'):
            adapter.user_id = user["user_id"]

        output_path = output_dir / f"{args.system}_user_{user['user_index']:02d}.json"
        results = run_probes_for_user(
            adapter,
            user,
            sessions,
            question_types,
            output_path,
            kp_types=kp_types,
            max_retries=args.max_retries,
            retry_base_seconds=args.retry_base_seconds,
        )
        total_probes += len(results)
        print(f"    Done: {len(results)} probes saved to {output_path}")

        # --- Per-user validation ---
        if args.validate:
            issues = validate_user_results(results, user["user_index"], args.system)
            if issues:
                print(f"\n    {'!'*50}")
                print(f"    VALIDATION FAILED for user {user['user_index']:02d}:")
                for issue in issues:
                    print(f"      - {issue}")
                if args.validate_abort:
                    print(f"    ABORTING (--validate-abort). Fix issues before re-running.")
                    print(f"    Completed {total_probes} probes across users so far.")
                    sys.exit(2)
                else:
                    print(f"    WARNING: continuing despite validation issues (use --validate-abort to stop)")
                print(f"    {'!'*50}")
            else:
                print(f"    Validation PASSED for user {user['user_index']:02d}")

    print(f"\n{'='*60}")
    print(f"Complete! Total probes: {total_probes}")
    print(f"Next: python score_probes.py --results-dir {output_dir}")


if __name__ == "__main__":
    main()
