"""目录层级提取模块

从文档中提取目录层级结构，为每个元素标记章节元数据。
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class TOCEntry:
    """目录条目"""
    title: str
    level: int  # 1=章, 2=节, 3=小节
    page: Optional[int] = None
    number: str = ""  # 编号如 "1.1", "1.1.1"


class TOCExtractor:
    """目录层级提取器

    从文档标题中识别章节层级结构。
    """

    # 章节标题匹配模式
    CHAPTER_PATTERNS = [
        # 第一章 操作系统概述 (中文数字)
        (r'第([一二三四五六七八九十百]+)章\s+(.+)', 1),
        # 第1章 操作系统概述 (阿拉伯数字)
        (r'第(\d+)章\s+(.+)', 1),
        # Chapter 1 Operating System
        (r'Chapter\s+(\d+)\s+(.+)', 1),
        # 1.1 操作系统特征
        (r'^(\d+)\.(\d+)\s+(.+)$', 2),
        # 1.1.1 并发性
        (r'^(\d+)\.(\d+)\.(\d+)\s+(.+)$', 3),
        # 一、操作系统概述
        (r'^[一二三四五六七八九十百]+、\s*(.+)$', 1),
    ]

    def __init__(self):
        self._toc: List[TOCEntry] = []
        self._current_context: Dict[int, str] = {}  # 当前各层级标题

    def extract(self, text_elements: List) -> List[TOCEntry]:
        """从文本元素中提取目录"""
        self._toc = []

        # 调试：记录所有包含"章"的内容
        chapter_keywords = []

        for elem in text_elements:
            text = str(elem.content).strip()

            # 记录所有包含"章"的内容
            if '章' in text and len(text) < 100:
                chapter_keywords.append(text)

            # 检查是否匹配章节模式
            result = self._parse_title(text)

            if result:
                level, number, title = result
                entry = TOCEntry(
                    title=title,
                    level=level,
                    page=elem.page_number,
                    number=number
                )
                self._toc.append(entry)

        # 输出调试信息
        if chapter_keywords:
            logger.info(f"包含'章'的内容共 {len(chapter_keywords)} 条:")
            for t in chapter_keywords:
                logger.info(f"  -> {t[:80]}")

        logger.info(f"提取目录完成，共 {len(self._toc)} 个条目")
        return self._toc

    def _parse_title(self, text: str) -> Optional[Tuple[int, str, str]]:
        """解析标题文本，返回 (层级, 编号, 标题内容)"""
        for pattern, level in self.CHAPTER_PATTERNS:
            match = re.match(pattern, text)
            if match:
                groups = match.groups()
                number = self._extract_number(groups)
                title = groups[-1] if groups else text
                return (level, number, title.strip())

        return None

    def _extract_number(self, groups: tuple) -> str:
        """从匹配组中提取编号"""
        # 过滤掉None值
        parts = [g for g in groups[:-1] if g is not None]
        return ".".join(parts) if parts else ""

    def get_metadata_for_position(
        self,
        position: int,
        elements: List
    ) -> Dict[str, Any]:
        """根据位置获取当前章节元数据"""
        metadata = {
            "chapter": "",
            "section": "",
            "subsection": "",
            "chapter_number": "",
            "section_number": ""
        }

        # 找到当前位置之前的最近标题
        current_level_1 = ""
        current_level_2 = ""
        current_level_3 = ""

        for i, elem in enumerate(elements):
            if i > position:
                break

            text = str(elem.content).strip()
            result = self._parse_title(text)

            if result:
                level, number, title = result
                if level == 1:
                    current_level_1 = title
                    current_level_2 = ""
                    current_level_3 = ""
                elif level == 2:
                    current_level_2 = title
                    current_level_3 = ""
                elif level == 3:
                    current_level_3 = title

        metadata["chapter"] = current_level_1
        metadata["section"] = current_level_2
        metadata["subsection"] = current_level_3

        return metadata

    def build_toc_tree(self) -> Dict[str, Any]:
        """构建目录树结构"""
        tree = {"children": {}}

        for entry in self._toc:
            if entry.level == 1:
                tree["children"][entry.number] = {
                    "title": entry.title,
                    "level": 1,
                    "children": {}
                }
            elif entry.level == 2:
                # 找到父章节
                parent_num = entry.number.split(".")[0] if "." in entry.number else ""
                if parent_num in tree["children"]:
                    tree["children"][parent_num]["children"][entry.number] = {
                        "title": entry.title,
                        "level": 2,
                        "children": {}
                    }
            elif entry.level == 3:
                # 找到父节
                parts = entry.number.split(".")
                if len(parts) >= 2:
                    parent_num = f"{parts[0]}.{parts[1]}"
                    grandparent_num = parts[0]
                    if grandparent_num in tree["children"]:
                        if parent_num in tree["children"][grandparent_num]["children"]:
                            tree["children"][grandparent_num]["children"][parent_num]["children"][entry.number] = {
                                "title": entry.title,
                                "level": 3
                            }

        return tree

    def print_toc(self) -> str:
        """打印目录结构"""
        lines = []
        for entry in self._toc:
            indent = "  " * (entry.level - 1)
            lines.append(f"{indent}{entry.number} {entry.title}")
        return "\n".join(lines)