"""混合检索模块

结合向量检索和BM25检索，支持父块召回。
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

from langchain_core.documents import Document

from src.config import settings
from src.storage.vector_store import VectorStore
from src.storage.bm25_index import BM25Index

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """检索结果"""
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str  # vector, bm25
    parent_content: Optional[str] = None  # 父块内容


class HybridRetriever:
    """混合检索器

    结合向量检索和BM25检索：
    1. 向量检索 -> Top K (语义匹配)
    2. BM25检索 -> Top K (关键字匹配)
    3. 合并去重 -> Top 10
    4. 父块召回 -> 返回完整上下文
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_index: Optional[BM25Index] = None
    ):
        self.vector_store = vector_store or VectorStore()
        self.bm25_index = bm25_index or BM25Index()

    def index_documents(self, chunks: List) -> None:
        """索引文档"""
        # 索引子块到向量库（用于精确匹配）
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        self.vector_store.add_documents(child_chunks)

        # 索引子块到BM25（用于关键字匹配）
        bm25_docs = [
            {"content": c.content, "metadata": c.metadata}
            for c in child_chunks
        ]
        self.bm25_index.build_index(bm25_docs)

        # 索引父块到向量库（用于召回）
        parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
        self.vector_store.add_documents(parent_chunks)

        logger.info(f"索引完成: {len(child_chunks)} 子块, {len(parent_chunks)} 父块")

    def retrieve(
        self,
        query: str,
        vector_k: int = None,
        bm25_k: int = None,
        final_k: int = None,
        metadata_filter: Optional[Dict] = None
    ) -> List[SearchResult]:
        """混合检索"""
        vector_k = vector_k or settings.vector_top_k
        bm25_k = bm25_k or settings.bm25_top_k
        final_k = final_k or settings.final_top_k

        # 1. 向量检索
        vector_results = self._vector_search(query, vector_k, metadata_filter)

        # 2. BM25检索
        bm25_results = self._bm25_search(query, bm25_k)

        # 3. 合并去重
        merged = self._merge_results(vector_results, bm25_results)

        # 4. 取Top-K
        top_results = merged[:final_k]

        # 5. 父块召回
        results_with_parent = self._recall_parent_chunks(top_results)

        return results_with_parent

    def _vector_search(
        self,
        query: str,
        k: int,
        filter: Optional[Dict] = None
    ) -> List[Tuple[Document, float]]:
        """向量检索"""
        # 构建过滤条件 - Chroma 需要使用 $and 操作符
        if filter:
            # 多条件时使用 $and
            conditions = [{"chunk_type": "child"}]
            for key, value in filter.items():
                conditions.append({key: value})
            child_filter = {"$and": conditions}
        else:
            child_filter = {"chunk_type": "child"}

        results = self.vector_store.similarity_search_with_score(
            query,
            k=k,
            filter=child_filter
        )

        return results

    def _bm25_search(self, query: str, k: int) -> List[Dict]:
        """BM25检索"""
        return self.bm25_index.search(query, k=k)

    def _merge_results(
        self,
        vector_results: List[Tuple[Document, float]],
        bm25_results: List[Dict]
    ) -> List[SearchResult]:
        """合并向量检索和BM25检索结果"""
        merged = []
        seen_content = set()

        # 处理向量结果
        for doc, score in vector_results:
            content_hash = hash(doc.page_content[:100])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                merged.append(SearchResult(
                    content=doc.page_content,
                    metadata=doc.metadata,
                    score=1 - score,  # 转换为相似度
                    source="vector"
                ))

        # 处理BM25结果
        for result in bm25_results:
            content_hash = hash(result["content"][:100])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                merged.append(SearchResult(
                    content=result["content"],
                    metadata=result.get("metadata", {}),
                    score=result.get("score", 0),
                    source="bm25"
                ))

        # 按分数排序
        merged.sort(key=lambda r: r.score, reverse=True)

        return merged

    def _recall_parent_chunks(
        self,
        results: List[SearchResult]
    ) -> List[SearchResult]:
        """父块召回"""
        for result in results:
            parent_id = result.metadata.get("parent_id")
            if parent_id:
                parent_doc = self.vector_store.get_parent_chunk_by_id(parent_id)
                if parent_doc:
                    result.parent_content = parent_doc.page_content

        return results

    def retrieve_by_chapter(
        self,
        query: str,
        chapter: str
    ) -> List[SearchResult]:
        """按章节检索"""
        return self.retrieve(
            query,
            metadata_filter={"chapter": chapter}
        )

    def clear(self) -> None:
        """清空索引"""
        self.vector_store.delete_collection()
        self.bm25_index.clear()