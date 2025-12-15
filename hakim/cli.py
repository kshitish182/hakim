"""Command-line interface for Hakim RAG system."""

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from hakim.config import config
from hakim.rag_pipeline import RAGPipeline

console = Console()


@click.group()
def cli():
    """Hakim - Document RAG System powered by AWS Bedrock."""
    pass


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--directory", "-d", is_flag=True, help="Ingest all documents from a directory")
def ingest(path: str, directory: bool):
    """Ingest documents into the RAG system."""
    try:
        # Validate AWS credentials
        config.validate()

        pipeline = RAGPipeline()

        with console.status("[bold green]Processing documents...", spinner="dots"):
            if directory:
                result = pipeline.ingest_directory(path)
            else:
                result = pipeline.ingest_document(path)

        if result["status"] == "success":
            console.print(
                Panel(
                    f"[green]✓ Successfully ingested documents[/green]\n\n"
                    f"Files: {result.get('num_files', 1)}\n"
                    f"Chunks: {result['num_chunks']}",
                    title="Ingestion Complete",
                    border_style="green",
                )
            )
        else:
            console.print(f"[yellow]Warning: {result.get('status')}[/yellow]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.argument("question")
@click.option("--top-k", "-k", type=int, help="Number of chunks to retrieve")
@click.option("--verbose", "-v", is_flag=True, help="Show detailed retrieval information")
def query(question: str, top_k: int, verbose: bool):
    """Query the RAG system with a question."""
    try:
        # Validate AWS credentials
        config.validate()

        pipeline = RAGPipeline()

        # Check if documents are ingested
        stats = pipeline.get_stats()
        if stats["num_documents"] == 0:
            console.print(
                "[yellow]No documents ingested yet. Use 'ingest' command first.[/yellow]"
            )
            sys.exit(1)

        with console.status("[bold green]Processing query...", spinner="dots"):
            result = pipeline.query(question, top_k=top_k, verbose=verbose)

        # Display answer
        console.print("\n")
        console.print(Panel(Markdown(result["answer"]), title="Answer", border_style="blue"))

        # Display sources
        if result.get("sources"):
            console.print(f"\n[dim]Sources: {', '.join(result['sources'])}[/dim]")
            console.print(
                f"[dim]Retrieved chunks: {result.get('retrieved_chunks', 0)}[/dim]\n"
            )

        # Display detailed retrieval info if verbose
        if verbose and isinstance(result.get("retrieved_chunks"), list):
            console.print("\n[bold]Retrieved Chunks:[/bold]")
            for chunk in result["retrieved_chunks"]:
                console.print(
                    f"\n[cyan]{chunk['source']}[/cyan] "
                    f"(Chunk {chunk['chunk_id']}, Similarity: {chunk['similarity']:.3f})"
                )
                console.print(f"[dim]{chunk['content_preview']}[/dim]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
def interactive():
    """Start an interactive query session."""
    try:
        # Validate AWS credentials
        config.validate()

        pipeline = RAGPipeline()

        # Check if documents are ingested
        stats = pipeline.get_stats()
        if stats["num_documents"] == 0:
            console.print(
                "[yellow]No documents ingested yet. Use 'ingest' command first.[/yellow]"
            )
            sys.exit(1)

        console.print(
            Panel(
                f"[bold]Hakim Interactive Mode[/bold]\n\n"
                f"Documents loaded: {stats['num_documents']} chunks\n"
                f"Type your questions below. Type 'quit' or 'exit' to end the session.",
                border_style="green",
            )
        )

        while True:
            try:
                question = Prompt.ask("\n[bold cyan]Your question[/bold cyan]")

                if question.lower() in ["quit", "exit", "q"]:
                    console.print("[green]Goodbye![/green]")
                    break

                if not question.strip():
                    continue

                with console.status("[bold green]Thinking...", spinner="dots"):
                    result = pipeline.query(question)

                console.print("\n")
                console.print(
                    Panel(Markdown(result["answer"]), title="Answer", border_style="blue")
                )

                if result.get("sources"):
                    console.print(f"\n[dim]Sources: {', '.join(result['sources'])}[/dim]")

            except KeyboardInterrupt:
                console.print("\n[green]Goodbye![/green]")
                break

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
def stats():
    """Show statistics about the RAG system."""
    try:
        pipeline = RAGPipeline()
        stats = pipeline.get_stats()

        console.print(
            Panel(
                f"[bold]RAG System Statistics[/bold]\n\n"
                f"Documents: {stats['num_documents']} chunks\n"
                f"Embedding dimension: {stats.get('dimension', 'N/A')}\n"
                f"Index initialized: {stats['index_initialized']}",
                border_style="cyan",
            )
        )

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.confirmation_option(prompt="Are you sure you want to clear all documents?")
def clear():
    """Clear all ingested documents from the vector store."""
    try:
        pipeline = RAGPipeline()
        pipeline.clear()
        console.print("[green]✓ All documents cleared[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    cli()
