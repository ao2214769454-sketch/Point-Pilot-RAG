"""CLI交互界面

提供命令行交互功能：导入PDF、查询、交互模式。
"""

import argparse
import shutil
from pathlib import Path
from typing import Optional
import logging

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.config import settings
from src.document.layout_analyzer import LayoutAnalyzer
from src.document.toc_extractor import TOCExtractor
from src.document.splitter import HierarchicalSplitter
from src.storage.hybrid_retriever import HybridRetriever
from src.retrieval.retriever import Retriever
from src.llm.generator import Generator

console = Console()
logger = logging.getLogger(__name__)


class CLI:
    """命令行界面"""

    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def ingest(self, pdf_path: str) -> None:
        """导入PDF文档"""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            console.print(f"[red]错误: PDF文件不存在: {pdf_path}[/red]")
            return

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            # Step 1: Layout Analysis
            task = progress.add_task("[cyan]正在解析PDF...", total=None)

            analyzer = LayoutAnalyzer()
            blocks = analyzer.analyze(str(pdf_path))

            separated = analyzer.separate_content(blocks)
            progress.update(task, description=f"[green]PDF解析完成[/green]")

            # Step 2: 目录层级提取
            progress.update(task, description="[cyan]正在提取目录层级...")
            toc_extractor = TOCExtractor()
            all_text_elements = separated["text"] + separated["titles"]
            toc = toc_extractor.extract(all_text_elements)
            progress.update(task, description=f"[green]目录提取完成: {len(toc)} 个条目[/green]")

            # Step 3: 层级语义分割
            progress.update(task, description="[cyan]正在进行层级语义分割...")
            all_elements = separated["text"] + separated["titles"] + separated["tables"]

            splitter = HierarchicalSplitter(
                child_chunk_size=settings.child_chunk_size,
                parent_chunk_size=settings.parent_chunk_size,
                child_overlap=settings.child_chunk_overlap
            )

            chunks = splitter.split(all_elements, toc_extractor)

            child_chunks = splitter.get_child_chunks(chunks)
            parent_chunks = splitter.get_parent_chunks(chunks)

            progress.update(task, description=f"[green]分割完成: {len(child_chunks)} 子块, {len(parent_chunks)} 父块[/green]")

            # Step 4: 构建混合索引
            progress.update(task, description="[cyan]正在构建混合索引...")
            hybrid_retriever = HybridRetriever()
            hybrid_retriever.index_documents(chunks)
            self.retriever = Retriever(hybrid_retriever)

            progress.update(task, description="[bold green]导入完成![/bold green]")

        # 显示结果摘要
        console.print(Panel(
            f"[green]成功导入: {pdf_path.name}[/green]\n"
            f"  - 文本块: {len(separated['text'])}\n"
            f"  - 表格块: {len(separated['tables'])}\n"
            f"  - 目录条目: {len(toc)}\n"
            f"  - 子块: {len(child_chunks)}\n"
            f"  - 父块: {len(parent_chunks)}",
            title="导入结果",
            border_style="green"
        ))

        # 显示目录结构
        if toc:
            console.print("\n[bold]目录结构:[/bold]")
            toc_str = toc_extractor.print_toc()
            console.print(toc_str)

    def query(
        self,
        question: str,
        chapter: Optional[str] = None
    ) -> None:
        """查询问题"""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("[cyan]正在检索...", total=None)

            # 检索相关文档
            if chapter:
                results = self.retriever.retrieve_by_chapter(question, chapter)
            else:
                results = self.retriever.retrieve(question)

            progress.update(task, description="[cyan]正在生成回答...")

            # 生成回答
            response = self.generator.generate_with_sources(question, results)

            progress.update(task, description="[bold green]完成![/bold green]")

        # 显示回答
        console.print(Panel(
            Markdown(response["answer"]),
            title="回答",
            border_style="blue"
        ))

        # 显示来源
        console.print("\n[bold]参考来源:[/bold]")
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("序号", style="dim")
        table.add_column("章节")
        table.add_column("内容预览")
        table.add_column("匹配类型")

        for i, source in enumerate(response["sources"], 1):
            table.add_row(
                str(i),
                source.get("section", source.get("chapter", "")),
                source["content_preview"][:50] + "...",
                source["source_type"]
            )

        console.print(table)

    def interactive(self) -> None:
        """交互式问答模式"""
        console.print(Panel(
            "[bold green]操作系统考点查询系统[/bold green]\n"
            "输入问题进行查询，支持以下命令:\n"
            "  - 直接输入问题进行查询\n"
            "  - `/chapter 章节名 问题` 按章节查询\n"
            "  - `/help` 显示帮助\n"
            "  - `/quit` 或 `/exit` 退出",
            title="Point-Pilot",
            border_style="green"
        ))

        while True:
            try:
                user_input = console.input("\n[bold blue]请输入问题:[/bold blue] ").strip()

                if not user_input:
                    continue

                # 处理命令
                if user_input.startswith("/"):
                    self._handle_command(user_input)
                    continue

                # 普通查询
                self.query(user_input)

            except KeyboardInterrupt:
                console.print("\n[yellow]再见![/yellow]")
                break
            except Exception as e:
                console.print(f"[red]错误: {e}[/red]")
                logger.error(f"查询错误: {e}")

    def _handle_command(self, command: str) -> None:
        """处理特殊命令"""
        parts = command.split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd in ["/quit", "/exit", "/q"]:
            console.print("[yellow]再见![/yellow]")
            raise KeyboardInterrupt

        elif cmd == "/help":
            console.print(Panel(
                "可用命令:\n"
                "  /quit, /exit, /q - 退出程序\n"
                "  /help - 显示帮助\n"
                "  /chapter 章节名 问题 - 按章节查询\n"
                "  /clear - 清空向量库",
                title="帮助",
                border_style="yellow"
            ))

        elif cmd == "/chapter":
            if len(parts) < 3:
                console.print("[red]用法: /chapter 章节名 问题[/red]")
                return
            chapter = parts[1]
            question = parts[2]
            self.query(question, chapter=chapter)

        elif cmd == "/clear":
            self.retriever.hybrid_retriever.clear()
            console.print("[yellow]向量库已清空[/yellow]")

        else:
            console.print(f"[red]未知命令: {cmd}[/red]")

    def clear(self) -> None:
        """清空所有数据"""
        try:
            self.retriever.hybrid_retriever.vector_store.embedder.close()
        except Exception:
            pass

        self.retriever.hybrid_retriever.clear()
        console.print("[yellow]向量库和BM25索引已清空[/yellow]")

        # 清空向量数据库文件夹
        vector_db_dir = Path(settings.vector_db_path)
        if vector_db_dir.exists():
            import gc
            gc.collect()

            try:
                shutil.rmtree(vector_db_dir)
                vector_db_dir.mkdir(parents=True, exist_ok=True)
                console.print("[yellow]向量数据库文件夹已清空[/yellow]")
            except PermissionError:
                console.print("[red]警告: 部分文件仍被锁定，将在下次导入时自动清理[/red]")

        console.print("[green]✓ 所有数据已清空，可以重新导入[/green]")

    def status(self) -> None:
        """显示系统状态"""
        console.print(Panel(
            f"[bold]系统配置[/bold]\n"
            f"  LLM模型: {settings.llm_model}\n"
            f"  Embedding服务: {settings.embedding_base}{settings.embedding_endpoint}\n"
            f"  向量库路径: {settings.vector_db_path}\n"
            f"  子块大小: {settings.child_chunk_size}\n"
            f"  父块大小: {settings.parent_chunk_size}\n"
            f"  检索Top-K: {settings.final_top_k}",
            title="系统状态",
            border_style="blue"
        ))

        try:
            doc_count = self.retriever.hybrid_retriever.vector_store.count()
            bm25_count = self.retriever.hybrid_retriever.bm25_index.get_document_count()
            console.print(f"\n[bold]索引状态[/bold]")
            console.print(f"  向量库文档数: {doc_count}")
            console.print(f"  BM25文档数: {bm25_count}")
        except Exception:
            console.print("[yellow]向量库未初始化[/yellow]")


def main():
    """CLI入口"""
    parser = argparse.ArgumentParser(
        description="Point-Pilot - 操作系统考点查询系统"
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # ingest 命令
    ingest_parser = subparsers.add_parser("ingest", help="导入PDF文档")
    ingest_parser.add_argument("pdf_path", help="PDF文件路径")

    # query 命令
    query_parser = subparsers.add_parser("query", help="查询问题")
    query_parser.add_argument("question", help="查询内容")
    query_parser.add_argument("-c", "--chapter", help="指定章节", default=None)

    # interactive 命令
    subparsers.add_parser("interactive", help="交互式问答模式")

    # clear 命令
    subparsers.add_parser("clear", help="清空向量库")

    # status 命令
    subparsers.add_parser("status", help="显示系统状态")

    args = parser.parse_args()
    cli = CLI()

    if args.command == "ingest":
        cli.ingest(args.pdf_path)
    elif args.command == "query":
        cli.query(args.question, chapter=args.chapter)
    elif args.command == "interactive":
        cli.interactive()
    elif args.command == "clear":
        cli.clear()
    elif args.command == "status":
        cli.status()
    else:
        parser.print_help()