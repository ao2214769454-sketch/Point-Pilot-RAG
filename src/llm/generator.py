"""LLM生成器模块

调用LLM生成结构化回答。
"""

from typing import List, Dict, Any, Optional
import logging

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from src.config import settings
from src.storage.hybrid_retriever import SearchResult

logger = logging.getLogger(__name__)


# 系统提示模板
QA_PROMPT = """你是一个操作系统考点专家，专门帮助研究生备考操作系统考试。

请根据以下参考内容回答问题。如果参考内容中没有相关信息，请明确说明"参考资料中未找到相关内容"。

参考内容：
{context}

问题：{question}

请按照以下格式回答：
1. **核心概念解释**：简要解释问题中的核心概念
2. **相关考点**：列出相关的考试要点
3. **常考题型**：如有，说明常见的考查方式
4. **记忆要点**：需要重点记忆的内容

回答："""


class Generator:
    """LLM回答生成器

    使用兼容OpenAI API的LLM生成回答。
    """

    def __init__(
        self,
        temperature: float = None,
        model: str = None
    ):
        self.temperature = temperature or settings.llm_temperature
        self.model = model or settings.llm_model

        self.llm = ChatOpenAI(
            model=self.model,
            api_key=settings.api_key,
            base_url=settings.api_base,
            temperature=self.temperature
        )

        self.prompt = PromptTemplate(
            template=QA_PROMPT,
            input_variables=["context", "question"]
        )

    def generate(
        self,
        question: str,
        context: str
    ) -> str:
        """生成回答"""
        logger.info(f"正在生成回答...")

        # 构建prompt
        full_prompt = self.prompt.format(
            context=context,
            question=question
        )

        # 调用LLM
        response = self.llm.invoke(full_prompt)

        logger.info("回答生成完成")
        return response.content

    def generate_with_sources(
        self,
        question: str,
        results: List[SearchResult],
        use_parent: bool = True
    ) -> Dict[str, Any]:
        """生成回答并包含来源"""
        # 构建上下文
        context = self._build_context(results, use_parent)

        # 生成回答
        answer = self.generate(question, context)

        # 构建来源信息
        sources = self._extract_sources(results)

        return {
            "answer": answer,
            "sources": sources,
            "context_used": len(results)
        }

    def _build_context(
        self,
        results: List[SearchResult],
        use_parent: bool = True
    ) -> str:
        """构建上下文"""
        context_parts = []

        for i, result in enumerate(results, 1):
            # 使用父块内容（如果有）
            content = result.parent_content if use_parent and result.parent_content else result.content

            # 构建引用信息
            metadata = result.metadata
            source_info = []
            if metadata.get("chapter"):
                source_info.append(metadata["chapter"])
            if metadata.get("section"):
                source_info.append(metadata["section"])
            if metadata.get("page"):
                source_info.append(f"第{metadata['page']}页")

            source_str = " | ".join(source_info) if source_info else "来源未知"

            context_parts.append(f"【参考资料{i}】({source_str})\n{content}")

        return "\n\n---\n\n".join(context_parts)

    def _extract_sources(self, results: List[SearchResult]) -> List[Dict]:
        """提取来源信息"""
        sources = []
        for result in results:
            sources.append({
                "content_preview": result.content[:150] + "..." if len(result.content) > 150 else result.content,
                "chapter": result.metadata.get("chapter", ""),
                "section": result.metadata.get("section", ""),
                "page": result.metadata.get("page"),
                "score": result.score,
                "source_type": result.source
            })
        return sources

    def generate_summary(
        self,
        chapter: str,
        results: List[SearchResult]
    ) -> str:
        """生成章节考点总结"""
        context = self._build_context(results, use_parent=True)

        summary_prompt = f"""请根据以下参考资料，总结"{chapter}"章节的主要考点：

参考内容：
{context}

请按照以下格式输出：
1. 章节概述
2. 核心考点列表（带重要程度标记）
3. 易混淆概念
4. 建议复习重点

总结："""

        response = self.llm.invoke(summary_prompt)
        return response.content