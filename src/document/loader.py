"""PDF加载器

使用Unstructured进行PDF解析，提取文本内容。
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import logging

from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import (
    Element,
    Title,
    Header,
    NarrativeText,
    ListItem,
    Table,
    Image,
)

logger = logging.getLogger(__name__)


@dataclass
class DocumentElement:
    """文档元素"""
    content: str
    element_type: str  # title, header, text, table, image
    metadata: Dict[str, Any] = field(default_factory=dict)
    page_number: Optional[int] = None
    image_path: Optional[str] = None


class PDFLoader:
    """PDF文档加载器

    使用Unstructured解析PDF，提取文本内容。
    使用fast模式，不依赖OCR。
    """

    def __init__(
        self,
        pdf_path: str,
        extract_images: bool = False,  # 默认不提取图像
        image_output_dir: Optional[str] = None
    ):
        self.pdf_path = Path(pdf_path)
        self.extract_images = extract_images
        self.image_output_dir = Path(image_output_dir) if image_output_dir else None
        self._elements: List[DocumentElement] = []

    def load(self) -> List[DocumentElement]:
        """加载PDF并解析"""
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF文件不存在: {self.pdf_path}")

        logger.info(f"正在解析PDF: {self.pdf_path}")
        logger.info(f"解析模式: fast (快速文本提取)")

        # 使用fast模式解析PDF，不依赖OCR
        elements = partition_pdf(
            str(self.pdf_path),
            extract_images_in_pdf=False,
            infer_table_structure=True,
            strategy="fast",
        )

        # 转换为DocumentElement
        self._elements = self._convert_elements(elements)

        # 统计各类型元素数量
        type_counts = {}
        for elem in self._elements:
            type_counts[elem.element_type] = type_counts.get(elem.element_type, 0) + 1

        logger.info(f"解析完成，共 {len(self._elements)} 个元素:")
        for elem_type, count in type_counts.items():
            logger.info(f"  - {elem_type}: {count} 个")

        return self._elements

    def _convert_elements(self, raw_elements: List[Element]) -> List[DocumentElement]:
        """将Unstructured元素转换为DocumentElement"""
        converted = []

        for elem in raw_elements:
            element_type = self._get_element_type(elem)

            # 提取元数据
            metadata = {}
            if hasattr(elem, 'metadata') and elem.metadata:
                meta = elem.metadata
                if hasattr(meta, 'page_number'):
                    metadata['page_number'] = meta.page_number
                if hasattr(meta, 'filename'):
                    metadata['filename'] = meta.filename
                if hasattr(meta, 'file_directory'):
                    metadata['file_directory'] = meta.file_directory
                if hasattr(meta, 'to_dict'):
                    metadata.update(meta.to_dict())

            doc_elem = DocumentElement(
                content=str(elem),
                element_type=element_type,
                metadata=metadata,
                page_number=metadata.get('page_number'),
            )

            converted.append(doc_elem)

        return converted

    def _get_element_type(self, element: Element) -> str:
        """判断元素类型"""
        if isinstance(element, Title):
            return "title"
        elif isinstance(element, Header):
            return "header"
        elif isinstance(element, NarrativeText):
            return "text"
        elif isinstance(element, ListItem):
            return "list_item"
        elif isinstance(element, Table):
            return "table"
        elif isinstance(element, Image):
            return "image"
        else:
            return "text"

    def get_text_elements(self) -> List[DocumentElement]:
        """获取所有文本元素"""
        return [e for e in self._elements if e.element_type in ["title", "header", "text", "list_item"]]

    def get_table_elements(self) -> List[DocumentElement]:
        """获取所有表格元素"""
        return [e for e in self._elements if e.element_type == "table"]

    def get_image_elements(self) -> List[DocumentElement]:
        """获取所有图像元素"""
        return [e for e in self._elements if e.element_type == "image"]

    def get_title_elements(self) -> List[DocumentElement]:
        """获取所有标题元素（用于目录提取）"""
        return [e for e in self._elements if e.element_type in ["title", "header"]]