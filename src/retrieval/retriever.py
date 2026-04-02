"""检索模块

封装混合检索，提供统一的检索接口。
"""

from typing import List, Dict, Any, Optional
import logging

from src.config import settings
from src.storage.hybrid_retriever import HybridRetriever, SearchResult

logger = logging.getLogger(__name__)


class Retriever:
    """文档检索器

    提供统一的检索接口，支持混合检索和元数据过滤。
    """

    def __init__(self, hybrid_retriever: Optional[HybridRetriever] = None):
        self.hybrid_retriever = hybrid_retriever or HybridRetriever()

    def retrieve(
        self,
        query: str,
        k: int = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """检索相关文档"""
        k = k or settings.final_top_k

        results = self.hybrid_retriever.retrieve(
            query=query,
            final_k=k,
            metadata_filter=filters
        )

        logger.info(f"检索完成，返回 {len(results)} 个结果")
        return results

    def retrieve_by_chapter(
        self,
        query: str,
        chapter: str
    ) -> List[SearchResult]:
        """按章节检索"""
        return self.hybrid_retriever.retrieve_by_chapter(query, chapter)

    def retrieve_by_section(
        self,
        query: str,
        section: str
    ) -> List[SearchResult]:
        """按节检索"""
        return self.retrieve(query, filters={"section": section})

    def get_context_for_llm(
        self,
        results: List[SearchResult],
        use_parent: bool = True
    ) -> str:
        """构建LLM上下文"""
        context_parts = []

        for i, result in enumerate(results, 1):
            # 使用父块内容（如果有）
            content = result.parent_content if use_parent and result.parent_content else result.content

            # 构建引用信息
            source_info = self._format_source_info(result)

            context_parts.append(f"【参考资料{i}】{source_info}\n{content}")

        return "\n\n---\n\n".join(context_parts)

    def _format_source_info(self, result: SearchResult) -> str:
        """格式化来源信息"""
        metadata = result.metadata

        parts = []
        if metadata.get("chapter"):
            parts.append(f"章节: {metadata['chapter']}")
        if metadata.get("section"):
            parts.append(f"节: {metadata['section']}")
        if metadata.get("page"):
            parts.append(f"页码: {metadata['page']}")
        if metadata.get("source"):
            parts.append(f"来源: {metadata['source']}")

        return " | ".join(parts) if parts else "来源未知"

    def get_sources_summary(
        self,
        results: List[SearchResult]
    ) -> List[Dict[str, Any]]:
        """获取来源摘要"""
        sources = []
        for result in results:
            sources.append({
                "content_preview": result.content[:100] + "...",
                "chapter": result.metadata.get("chapter", ""),
                "section": result.metadata.get("section", ""),
                "page": result.metadata.get("page"),
                "score": result.score,
                "source": result.source
            })
        return sources