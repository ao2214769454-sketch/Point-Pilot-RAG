"""层级语义分割器

基于文档标题层级进行语义分割，支持父子块结构。
"""

from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass, field
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """文档块"""
    content: str
    chunk_type: str  # parent, child
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None  # 子块的父块ID


class HierarchicalSplitter:
    """层级语义分割器

    基于标题层级分割文档，创建父子块结构：
    - 父块: 整节内容 (~1500字)，用于LLM上下文
    - 子块: 具体考点 (~200字)，用于向量匹配
    """

    # 标题层级匹配模式
    LEVEL_PATTERNS = {
        1: r'第[一二三四五六七八九十\d]+章\s+[^\n]+',  # 第一章
        2: r'^\d+\.\d+\s+[^\n]+',  # 1.1
        3: r'^\d+\.\d+\.\d+\s+[^\n]+',  # 1.1.1
    }

    def __init__(
        self,
        child_chunk_size: int = 200,
        parent_chunk_size: int = 1500,
        child_overlap: float = 0.15
    ):
        self.child_chunk_size = child_chunk_size
        self.parent_chunk_size = parent_chunk_size
        self.child_overlap = int(child_chunk_size * child_overlap)

    def split(self, elements: List, toc_extractor=None) -> List[Chunk]:
        """分割文档为父子块"""
        chunks = []
        current_parent_content = ""
        current_parent_metadata = {}
        current_parent_id = None
        parent_counter = 0

        for i, elem in enumerate(elements):
            text = str(elem.content).strip()
            elem_type = getattr(elem, 'element_type', 'text')

            # 检测层级变化
            level = self._detect_level(text)

            if level == 1:  # 章级标题
                # 保存之前的父块
                if current_parent_content:
                    parent_chunks = self._create_parent_chunk(
                        current_parent_content,
                        current_parent_metadata,
                        parent_counter
                    )
                    chunks.extend(parent_chunks)

                # 开始新的父块
                parent_counter += 1
                current_parent_id = f"parent_{parent_counter}"
                current_parent_content = text + "\n"
                current_parent_metadata = self._extract_metadata(text, level)

            elif level == 2:  # 节级标题
                # 保存之前的父块（如果超过大小限制）
                if len(current_parent_content) > self.parent_chunk_size:
                    parent_chunks = self._create_parent_chunk(
                        current_parent_content,
                        current_parent_metadata,
                        parent_counter
                    )
                    chunks.extend(parent_chunks)
                    parent_counter += 1
                    current_parent_id = f"parent_{parent_counter}"
                    current_parent_content = ""

                current_parent_content += text + "\n"
                current_parent_metadata = self._update_metadata(
                    current_parent_metadata,
                    text,
                    level
                )

            else:  # 普通文本
                current_parent_content += text + "\n"

                # 创建子块
                child_chunks = self._create_child_chunks(
                    text,
                    current_parent_metadata,
                    current_parent_id,
                    getattr(elem, 'page_number', None)
                )
                chunks.extend(child_chunks)

        # 保存最后的父块
        if current_parent_content:
            parent_chunks = self._create_parent_chunk(
                current_parent_content,
                current_parent_metadata,
                parent_counter
            )
            chunks.extend(parent_chunks)

        logger.info(f"分割完成: {len(chunks)} 个块")
        return chunks

    def _detect_level(self, text: str) -> int:
        """检测标题层级"""
        for level, pattern in self.LEVEL_PATTERNS.items():
            if re.match(pattern, text):
                return level
        return 0  # 非标题

    def _extract_metadata(self, text: str, level: int) -> Dict[str, Any]:
        """提取标题元数据"""
        metadata = {
            "chapter": "",
            "section": "",
            "subsection": "",
            "type": "概念"
        }

        if level == 1:
            metadata["chapter"] = text
        elif level == 2:
            metadata["section"] = text
        elif level == 3:
            metadata["subsection"] = text

        return metadata

    def _update_metadata(
        self,
        metadata: Dict[str, Any],
        text: str,
        level: int
    ) -> Dict[str, Any]:
        """更新元数据"""
        if level == 1:
            metadata["chapter"] = text
            metadata["section"] = ""
            metadata["subsection"] = ""
        elif level == 2:
            metadata["section"] = text
            metadata["subsection"] = ""
        elif level == 3:
            metadata["subsection"] = text

        return metadata

    def _create_parent_chunk(
        self,
        content: str,
        metadata: Dict[str, Any],
        counter: int
    ) -> List[Chunk]:
        """创建父块"""
        if not content.strip():
            return []

        # 如果内容过大，分割为多个父块
        chunks = []
        if len(content) > self.parent_chunk_size * 1.5:
            # 分割大内容
            parts = self._split_large_content(content, self.parent_chunk_size)
            for i, part in enumerate(parts):
                chunk = Chunk(
                    content=part,
                    chunk_type="parent",
                    metadata={
                        **metadata,
                        "parent_id": f"parent_{counter}_{i}",
                        "part": i
                    }
                )
                chunks.append(chunk)
        else:
            chunk = Chunk(
                content=content,
                chunk_type="parent",
                metadata={
                    **metadata,
                    "parent_id": f"parent_{counter}"
                }
            )
            chunks.append(chunk)

        return chunks

    def _create_child_chunks(
        self,
        content: str,
        metadata: Dict[str, Any],
        parent_id: Optional[str],
        page_number: Optional[int]
    ) -> List[Chunk]:
        """创建子块"""
        if len(content) < self.child_chunk_size * 0.5:
            # 小内容直接作为一个子块
            chunk = Chunk(
                content=content,
                chunk_type="child",
                metadata={
                    **metadata,
                    "parent_id": parent_id,
                    "page": page_number
                },
                parent_id=parent_id
            )
            return [chunk]

        # 分割为多个子块（带重叠）
        chunks = []
        start = 0
        while start < len(content):
            end = start + self.child_chunk_size
            chunk_content = content[start:end]

            chunk = Chunk(
                content=chunk_content,
                chunk_type="child",
                metadata={
                    **metadata,
                    "parent_id": parent_id,
                    "page": page_number,
                    "start_pos": start,
                    "end_pos": end
                },
                parent_id=parent_id
            )
            chunks.append(chunk)

            # 下一个子块起始位置（考虑重叠）
            start = end - self.child_overlap

        return chunks

    def _split_large_content(
        self,
        content: str,
        max_size: int
    ) -> List[str]:
        """分割大内容"""
        parts = []
        start = 0
        while start < len(content):
            end = start + max_size
            # 尝试在句子边界分割
            if end < len(content):
                # 找最近的句子结束
                for sep in ["\n\n", "\n", "。", "；", "。"]:
                    last_sep = content.rfind(sep, start, end)
                    if last_sep > start + max_size // 2:
                        end = last_sep + len(sep)
                        break

            parts.append(content[start:end])
            start = end

        return parts

    def get_parent_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """获取所有父块"""
        return [c for c in chunks if c.chunk_type == "parent"]

    def get_child_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """获取所有子块"""
        return [c for c in chunks if c.chunk_type == "child"]

    def find_parent_for_child(
        self,
        child: Chunk,
        all_chunks: List[Chunk]
    ) -> Optional[Chunk]:
        """根据子块找到对应的父块"""
        parent_id = child.parent_id
        if not parent_id:
            return None

        for chunk in all_chunks:
            if chunk.chunk_type == "parent":
                if chunk.metadata.get("parent_id") == parent_id:
                    return chunk

        return None