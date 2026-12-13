"""Qdrant adapter for horizontally-scaled deployments (HNSW, payload indexes)."""
from __future__ import annotations

import uuid

import numpy as np

from rag.models import Chunk, ScoredChunk
from rag.stores.base import SearchFilter, VectorStore


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantVectorStore(VectorStore):
    def __init__(self, url: str, api_key: str | None, collection: str, dim: int):
        from qdrant_client import QdrantClient, models

        self.m = models
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            for field in ("tenant_id", "doc_id", "acl_groups"):
                self.client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)

    def _filter(self, flt: SearchFilter):
        m = self.m
        must = [m.FieldCondition(key="tenant_id", match=m.MatchValue(value=flt.tenant_id))]
        if "*" not in flt.acl_groups:
            must.append(m.FieldCondition(key="acl_groups", match=m.MatchAny(any=flt.acl_groups)))
        if flt.doc_ids is not None:
            must.append(m.FieldCondition(key="doc_id", match=m.MatchAny(any=flt.doc_ids)))
        for k, v in flt.metadata.items():
            match = m.MatchAny(any=v) if isinstance(v, list) else m.MatchValue(value=v)
            must.append(m.FieldCondition(key=f"metadata.{k}", match=match))
        return m.Filter(must=must)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        points = [
            self.m.PointStruct(id=_point_id(c.chunk_id), vector=v.tolist(), payload=c.model_dump(mode="json"))
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    def delete_doc(self, doc_id: str) -> None:
        m = self.m
        self.client.delete(
            self.collection,
            points_selector=m.FilterSelector(
                filter=m.Filter(must=[m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id))])
            ),
        )

    def search(self, vector: np.ndarray, k: int, flt: SearchFilter) -> list[ScoredChunk]:
        res = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, query_filter=self._filter(flt), with_payload=True
        ).points
        return [
            ScoredChunk(chunk=Chunk.model_validate(p.payload), score=p.score, scores={"dense": p.score}) for p in res
        ]

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        res = self.client.retrieve(self.collection, ids=[_point_id(c) for c in chunk_ids], with_payload=True)
        return [Chunk.model_validate(p.payload) for p in res]

    def neighbors(self, doc_id: str, ordinals: list[int]) -> list[Chunk]:
        m = self.m
        res, _ = self.client.scroll(
            self.collection,
            scroll_filter=m.Filter(
                must=[
                    m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id)),
                    m.FieldCondition(key="ordinal", match=m.MatchAny(any=ordinals)),
                ]
            ),
            limit=len(ordinals) + 1,
            with_payload=True,
        )
        return [Chunk.model_validate(p.payload) for p in res]

    def all_chunks(self) -> list[Chunk]:
        out, offset = [], None
        while True:
            res, offset = self.client.scroll(self.collection, limit=1024, offset=offset, with_payload=True)
            out.extend(Chunk.model_validate(p.payload) for p in res)
            if offset is None:
                return out

    def count(self) -> int:
        return self.client.count(self.collection).count
