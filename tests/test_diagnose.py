"""测试模块

用于诊断PDF解析和导入过程中的问题。
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.document.loader import PDFLoader
from src.document.layout_analyzer import LayoutAnalyzer
from src.document.toc_extractor import TOCExtractor
from src.document.splitter import HierarchicalSplitter


def test_pdf_parsing(pdf_path: str):
    """测试PDF解析"""
    print("\n" + "="*60)
    print("测试1: PDF解析")
    print("="*60)

    loader = PDFLoader(pdf_path, extract_images=False)
    elements = loader.load()

    print(f"\n总共解析出 {len(elements)} 个元素")

    # 统计各类型元素
    type_counts = {}
    for e in elements:
        t = e.element_type
        type_counts[t] = type_counts.get(t, 0) + 1

    print("\n元素类型统计:")
    for t, count in type_counts.items():
        print(f"  - {t}: {count}")

    # 搜索包含关键词的内容
    keywords = ["进程", "线程", "第二章", "第2章"]
    print("\n关键词搜索:")
    for kw in keywords:
        found = [e for e in elements if kw in e.content]
        print(f"  '{kw}': 找到 {len(found)} 个元素")
        if found and len(found) <= 3:
            for e in found[:3]:
                print(f"    -> {e.content[:60]}...")

    return elements


def test_toc_extraction(elements):
    """测试目录提取"""
    print("\n" + "="*60)
    print("测试2: 目录提取")
    print("="*60)

    toc_extractor = TOCExtractor()

    # 从所有文本元素提取
    text_elements = [e for e in elements if e.element_type in ["text", "title", "header"]]
    print(f"\n从 {len(text_elements)} 个文本元素中提取目录")

    toc = toc_extractor.extract(text_elements)

    print(f"\n提取到 {len(toc)} 个目录条目:")
    for entry in toc:
        print(f"  - [{entry.level}] {entry.number} {entry.title}")

    # 显示所有包含"章"的内容
    print("\n所有包含'章'的内容:")
    chapter_contents = []
    for e in elements:
        if '章' in e.content and len(e.content) < 100:
            chapter_contents.append(e.content.strip())

    for c in chapter_contents:
        print(f"  -> {c}")

    return toc_extractor


def test_splitter(elements, toc_extractor):
    """测试分割器"""
    print("\n" + "="*60)
    print("测试3: 层级分割")
    print("="*60)

    splitter = HierarchicalSplitter(
        child_chunk_size=settings.child_chunk_size,
        parent_chunk_size=settings.parent_chunk_size,
        child_overlap=settings.child_chunk_overlap
    )

    chunks = splitter.split(elements, toc_extractor)

    child_chunks = [c for c in chunks if c.chunk_type == "child"]
    parent_chunks = [c for c in chunks if c.chunk_type == "parent"]

    print(f"\n分割结果:")
    print(f"  - 总块数: {len(chunks)}")
    print(f"  - 子块: {len(child_chunks)}")
    print(f"  - 父块: {len(parent_chunks)}")

    # 显示父块元数据
    print("\n父块元数据:")
    for i, p in enumerate(parent_chunks[:10]):
        chapter = p.metadata.get("chapter", "")
        section = p.metadata.get("section", "")
        print(f"  {i+1}. 章节: {chapter[:30]} | 节: {section[:30]}")

    # 检查空内容
    empty_count = sum(1 for c in chunks if not c.content or not c.content.strip())
    if empty_count > 0:
        print(f"\n⚠ 警告: 发现 {empty_count} 个空内容块!")

    return chunks


def test_embedding_service():
    """测试Embedding服务连接"""
    print("\n" + "="*60)
    print("测试4: Embedding服务")
    print("="*60)

    from src.embedding.embedder import LocalEmbedder

    embedder = LocalEmbedder()

    try:
        print(f"\n服务地址: {embedder.base_url}{embedder.endpoint}")
        print("正在测试...")

        result = embedder.embed_query("测试文本")

        if result:
            print(f"✓ 成功! 向量维度: {len(result)}")
            return True
        else:
            print("✗ 失败: 返回空结果")
            return False

    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


def run_all_tests(pdf_path: str = None):
    """运行所有测试"""
    if not pdf_path:
        # 查找PDF文件
        pdf_dir = Path(settings.pdf_dir)
        pdf_files = list(pdf_dir.glob("*.pdf"))

        if not pdf_files:
            print("错误: 未找到PDF文件，请将PDF放入 data/pdfs/ 目录")
            return

        pdf_path = str(pdf_files[0])
        print(f"使用PDF文件: {pdf_path}")

    print("\n" + "#"*60)
    print("# Point-Pilot 诊断测试")
    print("#"*60)

    # 运行测试
    elements = test_pdf_parsing(pdf_path)
    toc_extractor = test_toc_extraction(elements)
    chunks = test_splitter(elements, toc_extractor)
    embedding_ok = test_embedding_service()

    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)

    # 检查第二章问题
    chapter_contents = [e.content for e in elements if '章' in e.content and len(e.content) < 100]
    has_chapter_2 = any('第二' in c or '2章' in c for c in chapter_contents)

    print(f"\n1. PDF解析: ✓ {len(elements)} 个元素")
    print(f"2. 目录提取: {'✓' if len(chapter_contents) > 0 else '✗'} {len(chapter_contents)} 个章节")
    print(f"3. 第二章检测: {'✓ 已检测到' if has_chapter_2 else '✗ 未检测到'}")
    print(f"4. 分割功能: ✓ {len(chunks)} 个块")
    print(f"5. Embedding服务: {'✓' if embedding_ok else '✗'}")

    if not has_chapter_2:
        print("\n⚠ 第二章问题诊断:")
        print("  - 可能是PDF解析时第二章内容未被提取")
        print("  - 可能是第二章标题格式不符合预期")
        print("  - 建议检查PDF原文第二章标题格式")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Point-Pilot 诊断测试")
    parser.add_argument("pdf_path", nargs="?", help="PDF文件路径（可选）")

    args = parser.parse_args()
    run_all_tests(args.pdf_path)