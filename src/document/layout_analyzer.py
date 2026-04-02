"""Layout Analysis模块

使用Unstructured进行PDF布局分析，分离文本块、表格。
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class LayoutBlock:
    """布局块"""
    block_type: str  # text, table, title
    content: str
    page_number: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class LayoutAnalyzer:
    """布局分析器

    对PDF文档进行布局分析，识别不同的布局元素。
    """

    def analyze(self, pdf_path: str) -> List[LayoutBlock]:
        """分析PDF布局"""
        from .loader import PDFLoader

        loader = PDFLoader(pdf_path=pdf_path)
        elements = loader.load()
        blocks = self._convert_to_blocks(elements)

        logger.info(f"布局分析完成: {len(blocks)} 个块")
        return blocks

    def _convert_to_blocks(self, elements) -> List[LayoutBlock]:
        """将文档元素转换为布局块"""
        blocks = []

        for elem in elements:
            block = LayoutBlock(
                block_type=elem.element_type,
                content=elem.content,
                page_number=elem.page_number or 0,
                metadata=elem.metadata
            )
            blocks.append(block)

        return blocks

    def separate_content(self, blocks: List[LayoutBlock]) -> Dict[str, List[LayoutBlock]]:
        """分离不同类型的内容"""
        separated = {
            "text": [],
            "titles": [],
            "tables": []
        }

        for block in blocks:
            if block.block_type in ["title", "header"]:
                separated["titles"].append(block)
            elif block.block_type == "table":
                separated["tables"].append(block)
            else:
                separated["text"].append(block)

        return separated