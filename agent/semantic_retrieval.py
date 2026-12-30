"""Local Qwen embedding, BGE reranking and hybrid retrieval utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from matcurvs_patch.runtime.model_runtime import (
    MODEL_RUNTIME,
    ModelLoadRequest,
    TransformersAutoModelAdapter,
)


class Qwen3Embedder:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device_map: str = "auto",
        max_length: int = 1024,
        query_instruction: str = (
            "Given a materials-science query, retrieve relevant paper passages"
        ),
    ) -> None:
        import torch

        self.torch = torch
        self.model_path = str(model_path)
        self.max_length = int(max_length)
        self.query_instruction = query_instruction
        adapter = TransformersAutoModelAdapter(
            model_path,
            task="embedding",
            dtype="bfloat16",
            device_map=device_map,
            tokenizer_kwargs={"padding_side": "left"},
            model_id="qwen3-embedding-0.6b",
            adapter="transformers_embedding",
        )
        loaded = MODEL_RUNTIME.load(
            ModelLoadRequest(
                model_id="qwen3-embedding-0.6b",
                source=model_path,
                device=str(device_map),
                adapter="transformers_embedding",
                cache_key=None,
                loader=lambda: adapter.load({}),
                metadata={
                    "task": "embedding",
                    "dtype": "bfloat16",
                },
            )
        )
        self.tokenizer, self.model = loaded.value

    def _format(self, text: str, is_query: bool) -> str:
        if not is_query:
            return text
        return f"Instruct: {self.query_instruction}\nQuery:{text}"

    def embed(
        self,
        texts: Iterable[str],
        *,
        is_query: bool = False,
        batch_size: int = 16,
    ) -> np.ndarray:
        import torch.nn.functional as F

        values = [self._format(str(text), is_query) for text in texts]
        output = []
        with self.torch.inference_mode():
            for start in range(0, len(values), max(1, batch_size)):
                batch = values[start:start + max(1, batch_size)]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.model.device)
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"]
                left_padding = bool(
                    (mask[:, -1].sum() == mask.shape[0]).item()
                )
                if left_padding:
                    pooled = hidden[:, -1]
                else:
                    sequence_lengths = mask.sum(dim=1) - 1
                    pooled = hidden[
                        self.torch.arange(
                            hidden.shape[0], device=hidden.device
                        ),
                        sequence_lengths,
                    ]
                normalized = F.normalize(pooled.float(), p=2, dim=1)
                output.append(normalized.cpu().numpy())
        if not output:
            return np.zeros((0, 1), dtype=np.float32)
        return np.concatenate(output, axis=0).astype(np.float32)


class BGEReranker:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device_map: str = "auto",
        max_length: int = 512,
    ) -> None:
        import torch

        self.torch = torch
        self.model_path = str(model_path)
        self.max_length = int(max_length)
        adapter = TransformersAutoModelAdapter(
            model_path,
            task="sequence_classification",
            dtype="float16",
            device_map=device_map,
            model_id="bge-reranker-v2-m3",
            adapter="transformers_reranker",
        )
        loaded = MODEL_RUNTIME.load(
            ModelLoadRequest(
                model_id="bge-reranker-v2-m3",
                source=model_path,
                device=str(device_map),
                adapter="transformers_reranker",
                cache_key=None,
                loader=lambda: adapter.load({}),
                metadata={
                    "task": "sequence_classification",
                    "dtype": "float16",
                },
            )
        )
        self.tokenizer, self.model = loaded.value

    def score(
        self,
        query: str,
        passages: Iterable[str],
        *,
        batch_size: int = 16,
        normalize: bool = True,
    ) -> list[float]:
        values = [str(passage) for passage in passages]
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(values), max(1, batch_size)):
                passages_batch = values[start:start + max(1, batch_size)]
                pairs = [[query, passage] for passage in passages_batch]
                encoded = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.model.device)
                logits = self.model(**encoded).logits.view(-1).float()
                if normalize:
                    logits = logits.sigmoid()
                scores.extend(logits.cpu().tolist())
        return scores


def build_dense_index(
    chunks: list[dict[str, Any]],
    embedder: Qwen3Embedder,
    output_dir: str | Path,
    *,
    batch_size: int = 16,
    max_chars: int = 4000,
) -> dict[str, Any]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    texts = [str(chunk.get("text", ""))[:max_chars] for chunk in chunks]
    embeddings = embedder.embed(
        texts, is_query=False, batch_size=batch_size
    )
    np.save(destination / "embeddings.npy", embeddings)
    metadata = {
        "model": embedder.model_path,
        "dimension": int(embeddings.shape[1]) if len(embeddings) else 0,
        "count": len(chunks),
        "chunk_ids": [chunk.get("chunk_id") for chunk in chunks],
        "sources": [chunk.get("source") for chunk in chunks],
        "metric": "cosine",
        "max_chars": max_chars,
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2)
    )
    return metadata


class DenseIndex:
    def __init__(self, index_dir: str | Path) -> None:
        root = Path(index_dir)
        self.metadata = json.loads((root / "metadata.json").read_text())
        self.embeddings = np.load(root / "embeddings.npy").astype(np.float32)
        self.chunk_ids = self.metadata.get("chunk_ids", [])

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 30,
    ) -> list[tuple[Any, float]]:
        vector = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.embeddings.shape[1] or not len(self.embeddings):
            return []
        scores = self.embeddings @ vector
        indices = np.argsort(-scores)[: min(max(1, top_k), len(scores))]
        return [
            (self.chunk_ids[index], float(scores[index]))
            for index in indices
        ]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Any]],
    *,
    rank_constant: int = 60,
) -> list[tuple[Any, float]]:
    scores: dict[Any, float] = {}
    for ranking in ranked_lists:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (
                rank_constant + rank
            )
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def hybrid_search(
    query: str,
    chunks: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    dense_index: DenseIndex | None,
    embedder: Qwen3Embedder | None,
    reranker: BGEReranker | None,
    *,
    top_k: int = 5,
    coarse_k: int = 30,
    rerank_k: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunk_by_id = {
        chunk.get("chunk_id"): chunk for chunk in chunks
    }
    bm25_ids = [
        result.get("chunk_id") for result in bm25_results[:coarse_k]
    ]
    bm25_scores = {
        result.get("chunk_id"): float(result.get("score", 0.0))
        for result in bm25_results
    }
    dense_ids = []
    dense_scores = {}
    if dense_index is not None and embedder is not None:
        query_embedding = embedder.embed(
            [query], is_query=True, batch_size=1
        )[0]
        for chunk_id, value in dense_index.search(query_embedding, coarse_k):
            dense_ids.append(chunk_id)
            dense_scores[chunk_id] = value

    fused = reciprocal_rank_fusion([bm25_ids, dense_ids])
    candidates = [
        chunk_id for chunk_id, _ in fused[: max(rerank_k, top_k)]
        if chunk_id in chunk_by_id
    ]
    if not candidates:
        candidates = [
            chunk_id for chunk_id in bm25_ids if chunk_id in chunk_by_id
        ][:max(rerank_k, top_k)]

    rerank_scores = {}
    if reranker is not None and candidates:
        values = reranker.score(
            query,
            [chunk_by_id[chunk_id].get("text", "") for chunk_id in candidates],
        )
        rerank_scores = dict(zip(candidates, values))
        candidates.sort(
            key=lambda chunk_id: rerank_scores.get(chunk_id, 0.0),
            reverse=True,
        )

    results = []
    for chunk_id in candidates[:top_k]:
        chunk = chunk_by_id[chunk_id]
        row = {
            "text": chunk.get("text", ""),
            "source": chunk.get("source", "unknown"),
            "score": round(rerank_scores.get(
                chunk_id, bm25_scores.get(chunk_id, 0.0)
            ), 6),
            "bm25_score": round(bm25_scores.get(chunk_id, 0.0), 6),
            "dense_score": round(dense_scores.get(chunk_id, 0.0), 6),
            "rerank_score": round(rerank_scores.get(chunk_id, 0.0), 6),
            "chunk_id": chunk_id,
        }
        for key in (
            "title", "authors", "year", "journal", "doi", "section", "page",
            "abstract", "keywords", "source_document",
        ):
            value = chunk.get(key)
            if value not in (None, "", []):
                row[key] = value
        results.append(row)
    # ##20261214 qing.zhou [PROJECT-ONLY]
    # Report only components that actually ran. A dense-only or BM25+rerank
    # fallback must not be labelled as the full hybrid pipeline.
    algorithm = "bm25+dense-rrf" if dense_ids else "bm25"
    if reranker is not None and rerank_scores:
        algorithm += "+bge-rerank"
    return results, {
        "algorithm": algorithm,
        "retrieval_mode": (
            "hybrid_full"
            if dense_ids and rerank_scores
            else "hybrid_dense_only"
            if dense_ids
            else "bm25_rerank"
            if rerank_scores
            else "bm25_only"
        ),
        "bm25_candidates": len(bm25_ids),
        "dense_candidates": len(dense_ids),
        "fused_candidates": len(candidates),
        "dense_available": bool(dense_ids),
        "reranker": bool(rerank_scores),
        "rrf": bool(dense_ids),
        # ##20261220 qing.zhou [PROJECT-ONLY] [OBSERVABILITY]
        # ``dense_available`` / ``reranker`` describe whether candidates were
        # produced.  Keep the actual execution flags separate: a loaded dense
        # model may legitimately execute but return zero candidates, and a
        # result-cache hit executes no model at all.
        "dense_executed": bool(dense_index is not None and embedder is not None),
        "reranker_executed": bool(reranker is not None and candidates),
    }
