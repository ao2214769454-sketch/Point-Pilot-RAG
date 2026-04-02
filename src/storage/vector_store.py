"""向量存储模块

使用Chroma存储和检索向量。
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.config import settings
from src.embedding.embedder import LocalEmbedder, LangChainEmbedderAdapter

logger = logging.getLogger(__name__)


class VectorStore:
    """向量存储管理

    使用Chroma进行向量索引和检索。
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        embedder: Optional[LocalEmbedder] = None
    ):
        self.persist_directory = persist_directory or settings.vector_db_path
        self.embedder = embedder or LocalEmbedder()
        self.adapter = LangChainEmbedderAdapter(self.embedder)
        self._store: Optional[Chroma] = None

        # 确保目录存在
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

    @property
    def store(self) -> Chroma:
        """懒加载向量存储"""
        if self._store is None:
            self._store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.adapter
            )
        return self._store

    def add_documents(self, chunks: List) -> None:
        """添加文档块到向量库"""
        documents = []

        for chunk in chunks:
            # 跳过空内容
            content = chunk.content.strip() if chunk.content else ""
            if not content:
                continue

            doc = Document(
                page_content=content,
                metadata={
                    "chunk_type": chunk.chunk_type,
                    "parent_id": chunk.parent_id or chunk.metadata.get("parent_id"),
                    **chunk.metadata
                }
            )
            documents.append(doc)

        if documents:
            try:
                self.store.add_documents(documents)
                logger.info(f"添加 {len(documents)} 个文档到向量库")
            except Exception as e:
                logger.error(f"添加文档失败: {e}")
                # 尝试分批添加
                batch_size = 50
                for i in range(0, len(documents), batch_size):
                    batch = documents[i:i+batch_size]
                    try:
                        self.store.add_documents(batch)
                        logger.info(f"批次 {i//batch_size + 1}: 添加 {len(batch)} 个文档")
                    except Exception as batch_e:
                        logger.error(f"批次 {i//batch_size + 1} 失败: {batch_e}")

    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """相似度搜索"""
        k = k or settings.vector_top_k

        if filter:
            results = self.store.similarity_search(
                query,
                k=k,
                filter=filter
            )
        else:
            results = self.store.similarity_search(query, k=k)

        return results

    def similarity_search_with_score(
        self,
        query: str,
        k: int = None,
        filter: Optional[Dict] = None
    ) -> List[tuple]:
        """带分数的相似度搜索"""
        k = k or settings.vector_top_k

        if filter:
            results = self.store.similarity_search_with_score(
                query,
                k=k,
                filter=filter
            )
        else:
            results = self.store.similarity_search_with_score(query, k=k)

        return results

    def delete_collection(self) -> None:
        """删除集合并释放连接"""
        if self._store is not None:
            # 先删除集合
            try:
                self._store.delete_collection()
            except Exception as e:
                logger.warning(f"删除集合时出错: {e}")

            # 尝试释放SQLite连接
            try:
                if hasattr(self._store, '_collection') and self._store._collection:
                    # Chroma内部使用SQLite，需要关闭连接
                    if hasattr(self._store._collection, '_client'):
                        self._store._collection._client = None
            except Exception:
                pass

            self._store = None
            logger.info("向量库已清空")

    def get_retriever(self, k: int = None):
        """获取LangChain Retriever"""
        k = k or settings.vector_top_k
        return self.store.as_retriever(search_kwargs={"k": k})

    def count(self) -> int:
        """获取文档数量"""
        return self.store._collection.count()

    def get_child_chunks(self) -> List[Document]:
        """获取所有子块"""
        return self.store.get(where={"chunk_type": "child"})

    def get_parent_chunk_by_id(self, parent_id: str) -> Optional[Document]:
        """根据ID获取父块"""
        # Chroma 需要使用 $and 操作符组合多个条件
        results = self.store.get(
            where={
                "$and": [
                    {"chunk_type": "parent"},
                    {"parent_id": parent_id}
                ]
            }
        )
        if results and results.get("documents"):
            return Document(
                page_content=results["documents"][0],
                metadata=results["metadatas"][0] if results.get("metadatas") else {}
            )
        return None