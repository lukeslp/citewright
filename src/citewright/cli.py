"""
Command Line Interface for CiteWright.

Provides commands for renaming PDFs, media files, and managing configuration.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.text import Text

from . import __version__
from .pdf_renamer import PDFRenamer
from .media_renamer import MediaRenamer
from .bibtex_manager import BibTeXManager
from .utils.config import get_config, update_config, CONFIG_FILE

console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Configure logging based on verbosity (quiet unless -v, so the tables stay readable)."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


@click.group()
@click.version_option(version=__version__, prog_name="citewright")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """
    CiteWright - Intelligent academic paper and media renaming tool.

    Renames files using metadata from multiple academic sources (arXiv,
    Semantic Scholar, Crossref, PubMed, OpenLibrary) with optional LLM enhancement.
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    setup_logging(verbose)


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("-r", "--recursive", is_flag=True, help="Process subdirectories")
@click.option("-n", "--dry-run", is_flag=True, help="Preview changes without renaming (the default; wins over --execute)")
@click.option("--execute", is_flag=True, help="Actually perform the renames")
@click.option("--ai", is_flag=True, help="Enable LLM analysis for difficult files")
@click.option("-b", "--bibtex", type=click.Path(), help="Output BibTeX file path")
@click.pass_context
def pdf(
    ctx: click.Context,
    path: str,
    recursive: bool,
    dry_run: bool,
    execute: bool,
    ai: bool,
    bibtex: Optional[str],
) -> None:
    """
    Rename academic documents based on metadata.
    
    PATH can be a single file or a directory. Supports: PDF, TXT, MD, DOCX, PY
    
    By default, runs in dry-run mode (preview only). Use --execute to perform renames.
    
    \b
    Examples:
        citewright pdf ~/papers/                    # Preview renames
        citewright pdf ~/papers/ --execute          # Actually rename
        citewright pdf ~/papers/ -r --execute       # Recursive
        citewright pdf paper.pdf --execute          # Single file
        citewright pdf ~/papers/ --ai --execute     # Use LLM for difficult files
    """
    target = Path(path)
    
    # Dry run unless --execute is given; an explicit --dry-run always wins
    actual_dry_run = dry_run or not execute
    
    # Update config if AI requested
    if ai:
        config = get_config()
        config.ai_enabled = True
    
    renamer = PDFRenamer()
    bibtex_manager = None
    
    if bibtex:
        try:
            bibtex_manager = BibTeXManager(Path(bibtex))
        except RuntimeError as e:
            console.print(Text(str(e), style="red"))
            raise SystemExit(1)
    
    console.print(Panel.fit(
        Text.assemble(
            ("CiteWright PDF Renamer", "bold blue"),
            f"\nTarget: {target}\nMode: ",
            ("DRY RUN", "yellow") if actual_dry_run else ("EXECUTE", "green"),
            "\nLLM: ",
            ("Enabled", "green") if renamer.config.ai_enabled else ("Disabled", "dim"),
        ),
        title="Configuration"
    ))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        if target.is_file():
            task = progress.add_task("Processing file...", total=1)
            operations = [renamer.process_file(target, dry_run=actual_dry_run)]
            progress.update(task, completed=1)
        else:
            task = progress.add_task("Scanning directory...", total=None)
            operations = renamer.process_directory(
                target,
                recursive=recursive,
                dry_run=actual_dry_run,
            )
            progress.update(task, completed=len(operations))
    
    # Display results
    table = Table(title="Rename Operations")
    table.add_column("Original", style="dim", overflow="fold")
    table.add_column("New Name", style="green", overflow="fold")
    table.add_column("Strategy", style="cyan")
    table.add_column("Status")
    
    success_count = 0
    for op in operations:
        if op.error:
            status = Text(f"error: {op.error}", style="red")
        elif op.new_path == op.original_path:
            status = "[dim]unchanged[/dim]"
        elif actual_dry_run:
            status = "[yellow]preview[/yellow]"
            success_count += 1
        else:
            status = "[green]renamed[/green]"
            success_count += 1
        
        table.add_row(
            Text(op.original_path.name),
            Text(op.new_path.name),
            Text(op.strategy),
            status,
        )
        
        # Add to BibTeX if we have metadata
        if bibtex_manager and op.metadata:
            bibtex_manager.add(op.metadata)
    
    console.print(table)
    
    # Save BibTeX
    if bibtex_manager:
        bibtex_manager.save()
        console.print(Text(f"\nBibTeX saved to: {bibtex}", style="green"))
    
    # Summary
    console.print(f"\n[bold]Summary:[/bold] {success_count}/{len(operations)} files processed")
    
    if actual_dry_run:
        console.print("\n[yellow]This was a dry run. Use --execute to perform actual renames.[/yellow]")


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("-r", "--recursive", is_flag=True, help="Process subdirectories")
@click.option("-n", "--dry-run", is_flag=True, help="Preview changes without renaming (the default; wins over --execute)")
@click.option("--execute", is_flag=True, help="Actually perform the renames")
@click.option("--ai", is_flag=True, help="Use vision model for image descriptions")
@click.pass_context
def media(
    ctx: click.Context,
    path: str,
    recursive: bool,
    dry_run: bool,
    execute: bool,
    ai: bool,
) -> None:
    """
    Rename media files (images, videos) based on metadata.
    
    PATH can be a single file or a directory.
    
    Uses EXIF data, file properties, and optionally vision models to generate
    descriptive filenames.
    
    \b
    Examples:
        citewright media ~/photos/                  # Preview renames
        citewright media ~/photos/ --execute        # Actually rename
        citewright media ~/photos/ --ai --execute   # Use vision model
    """
    target = Path(path)
    actual_dry_run = dry_run or not execute
    
    if ai:
        config = get_config()
        config.ai_enabled = True
    
    renamer = MediaRenamer()
    use_ai = renamer.config.ai_enabled
    
    console.print(Panel.fit(
        Text.assemble(
            ("CiteWright Media Renamer", "bold blue"),
            f"\nTarget: {target}\nMode: ",
            ("DRY RUN", "yellow") if actual_dry_run else ("EXECUTE", "green"),
            "\nVision model: ",
            ("Enabled", "green") if use_ai else ("Disabled", "dim"),
        ),
        title="Configuration"
    ))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        if target.is_file():
            task = progress.add_task("Processing file...", total=1)
            operations = [renamer.process_file(target, use_ai=use_ai, dry_run=actual_dry_run)]
            progress.update(task, completed=1)
        else:
            task = progress.add_task("Scanning directory...", total=None)
            operations = renamer.process_directory(
                target,
                recursive=recursive,
                use_ai=use_ai,
                dry_run=actual_dry_run,
            )
            progress.update(task, completed=len(operations))
    
    # Display results
    table = Table(title="Rename Operations")
    table.add_column("Original", style="dim", overflow="fold")
    table.add_column("New Name", style="green", overflow="fold")
    table.add_column("Method", style="cyan")
    table.add_column("Status")
    
    for op in operations:
        if op.error:
            status = Text(f"error: {op.error}", style="red")
        elif op.new_path == op.original_path:
            status = "[dim]unchanged[/dim]"
        elif actual_dry_run:
            status = "[yellow]preview[/yellow]"
        else:
            status = "[green]renamed[/green]"
        
        table.add_row(
            Text(op.original_path.name),
            Text(op.new_path.name),
            Text(op.method),
            status,
        )
    
    console.print(table)
    
    if actual_dry_run:
        console.print("\n[yellow]This was a dry run. Use --execute to perform actual renames.[/yellow]")


@main.command()
@click.pass_context
def undo(ctx: click.Context) -> None:
    """
    Undo the most recent run of renames.
    
    Works for both PDF and media renames. Only the latest run is reverted;
    run it again to step further back. A file is left alone if its old name
    has been taken by another file since.
    """
    renamers = [PDFRenamer(), MediaRenamer()]
    batches = [r.latest_batch() for r in renamers]
    latest = max((b for b in batches if b is not None), default=None)
    
    if latest is None:
        console.print("[yellow]No operations to undo.[/yellow]")
        return
    
    total = 0
    skipped = []
    for renamer, batch in zip(renamers, batches):
        if batch == latest:
            total += renamer.undo_last(batch)
            skipped.extend(renamer.undo_skipped)
    
    if total > 0:
        console.print(f"[green]Successfully undid {total} rename operations.[/green]")
    for op in skipped:
        reason = op.error or "the old name is taken or the file moved"
        console.print(Text(
            f"Left as {op.new_path.name}: could not restore {op.original_path} ({reason}).",
            style="yellow",
        ))
    if total == 0 and not skipped:
        console.print("[yellow]No operations to undo.[/yellow]")


@main.command()
@click.option("--show", is_flag=True, help="Show current configuration")
@click.option("--ai-provider", type=click.Choice(["ollama", "openai", "anthropic", "gemini"]), help="Set LLM provider")
@click.option("--ai-enabled/--ai-disabled", default=None, help="Enable/disable LLM features")
@click.option("--max-title-words", type=click.IntRange(min=1), help="Maximum words in title for filename")
@click.option("--unpaywall-email", type=str, help="Email for Unpaywall API")
@click.pass_context
def config(
    ctx: click.Context,
    show: bool,
    ai_provider: Optional[str],
    ai_enabled: Optional[bool],
    max_title_words: Optional[int],
    unpaywall_email: Optional[str],
) -> None:
    """
    View or modify CiteWright configuration.
    
    \b
    Examples:
        citewright config --show
        citewright config --ai-provider ollama
        citewright config --ai-enabled
        citewright config --max-title-words 5
    """
    options = {
        "ai_provider": ai_provider,
        "ai_enabled": ai_enabled,
        "max_title_words": max_title_words,
        "unpaywall_email": unpaywall_email,
    }
    changes = {key: value for key, value in options.items() if value is not None}
    if changes:
        cfg = update_config(**changes)
        console.print("[green]Configuration saved.[/green]")
    else:
        cfg = get_config()
    
    if show or not changes:
        table = Table(title="CiteWright Configuration")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Config file", Text(str(CONFIG_FILE)))
        table.add_row("LLM Provider", Text(cfg.ai_provider))
        table.add_row("LLM Enabled", Text(str(cfg.ai_enabled)))
        table.add_row("Max Title Words", Text(str(cfg.max_title_words)))
        table.add_row("Filename Format", Text(cfg.filename_format))
        table.add_row("Generate BibTeX", Text(str(cfg.generate_bibtex)))
        table.add_row("Unpaywall Email", Text(cfg.unpaywall_email))
        table.add_row("Log Level", Text(cfg.log_level))
        
        console.print(table)


@main.command()
@click.pass_context
def sources(ctx: click.Context) -> None:
    """
    List available metadata sources and their status.
    """
    table = Table(title="Metadata Sources")
    table.add_column("Source", style="cyan")
    table.add_column("Type", style="dim")
    table.add_column("API Key", style="yellow")
    table.add_column("Status")
    
    sources_info = [
        ("Crossref", "DOI lookup", "Not required", "[green]Available[/green]"),
        ("Semantic Scholar", "Paper search", "Optional", "[green]Available[/green]"),
        ("arXiv", "Preprint search", "Not required", "[green]Available[/green]"),
        ("PubMed", "Biomedical papers", "Not required", "[green]Available[/green]"),
        ("OpenLibrary", "ISBN lookup", "Not required", "[green]Available[/green]"),
        ("Unpaywall", "Open access", "Email only", "[green]Available[/green]"),
    ]
    
    for name, type_, api_key, status in sources_info:
        table.add_row(name, type_, api_key, status)
    
    console.print(table)
    
    # LLM providers
    console.print("\n")
    ai_table = Table(title="LLM Providers (Optional)")
    ai_table.add_column("Provider", style="cyan")
    ai_table.add_column("Env Variable", style="dim")
    ai_table.add_column("Status")
    
    ai_providers = [
        ("Ollama", "N/A (local)", "[dim]Unchecked[/dim]"),
        ("OpenAI", "OPENAI_API_KEY", "[green]Configured[/green]" if os.getenv("OPENAI_API_KEY") else "[dim]Not configured[/dim]"),
        ("Anthropic", "ANTHROPIC_API_KEY", "[green]Configured[/green]" if os.getenv("ANTHROPIC_API_KEY") else "[dim]Not configured[/dim]"),
        ("Google Gemini", "GEMINI_API_KEY", "[green]Configured[/green]" if os.getenv("GEMINI_API_KEY") else "[dim]Not configured[/dim]"),
    ]
    
    for name, env_var, status in ai_providers:
        ai_table.add_row(name, env_var, status)
    
    console.print(ai_table)


if __name__ == "__main__":
    main()
