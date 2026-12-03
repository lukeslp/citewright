"""
PDF Renamer for CiteWright.

Handles renaming PDF files based on extracted metadata.
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from .aggregator import MetadataAggregator
from .api.clients import PaperMetadata
from .utils.config import get_config, LOG_DIR
from .utils.extractors import clean_text_for_filename, extract_author_lastname
from .utils.fileops import (
    MAX_FILENAME_BYTES,
    UnsafeFilenameError,
    choose_target,
    find_files,
    is_safe_filename,
    name_key,
    safe_rename,
    target_in_same_folder,
)

logger = logging.getLogger(__name__)

# Rename log file
RENAME_LOG_FILE = LOG_DIR / "pdf_rename_log.json"

# Document types the pdf command looks at
DOCUMENT_EXTENSIONS = (".pdf", ".txt", ".md", ".docx", ".py")


class RenameOperation:
    """Represents a single rename operation."""
    
    def __init__(
        self,
        original_path: Path,
        new_path: Path,
        metadata: Optional[PaperMetadata],
        strategy: str,
        dry_run: bool = True,
        batch: str = "",
    ):
        self.original_path = original_path
        self.new_path = new_path
        self._undo_paths = original_path, new_path
        self.metadata = metadata
        self.strategy = strategy
        self.dry_run = dry_run
        self.batch = batch
        self.timestamp = datetime.now().isoformat()
        self.executed = False
        self.error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging."""
        original_path, new_path = self._undo_paths
        return {
            "original_path": str(original_path),
            "new_path": str(new_path),
            "metadata": self.metadata.to_dict() if self.metadata else None,
            "strategy": self.strategy,
            "dry_run": self.dry_run,
            "batch": self.batch,
            "timestamp": self.timestamp,
            "executed": self.executed,
            "error": self.error,
        }
    
    def execute(self) -> bool:
        """Execute the rename operation. Never replaces an existing file."""
        if self.dry_run:
            self.executed = False
            return True
        
        try:
            original_path = self.original_path.absolute()
            new_path = self.new_path.absolute()
            safe_rename(original_path, new_path)
            self._undo_paths = original_path, new_path
            self.executed = True
            return True
        except Exception as e:
            self.error = str(e)
            logger.error(f"Failed to rename {self.original_path}: {e}")
            return False
    
    def undo(self) -> bool:
        """Undo the rename operation. Skips it if the old name is now taken."""
        if not self.executed or self.dry_run:
            return False

        original_path, new_path = self._undo_paths
        if not original_path.is_absolute() or not new_path.is_absolute():
            self.error = "relative paths in the undo log, so the original directory is unknown"
            logger.warning(self.error)
            return False
        
        try:
            if not new_path.exists():
                raise FileNotFoundError(f"renamed file is gone: {new_path}")
            safe_rename(new_path, original_path)
            self.executed = False
            return True
        except Exception as e:
            logger.error(f"Failed to undo rename: {e}")
            return False


class PDFRenamer:
    """
    Renames PDF files based on metadata from multiple sources.
    
    Uses the MetadataAggregator to find the best metadata for each file,
    then generates a standardized filename.
    """
    
    def __init__(self):
        self.config = get_config()
        self.aggregator = MetadataAggregator()
        self.operations: List[RenameOperation] = []
        # One batch per run, so undo can revert just the most recent run
        self.batch_id = datetime.now().isoformat()
        # Names claimed during this run (new names, plus old names of renamed files)
        self._reserved: Set[str] = set()
        self.undo_skipped: List[RenameOperation] = []
        self._load_log()
    
    def _load_log(self) -> None:
        """Load the rename log from disk."""
        if RENAME_LOG_FILE.exists():
            try:
                with open(RENAME_LOG_FILE, "r") as f:
                    data = json.load(f)
                    # Restore operations for undo functionality
                    for op_data in data.get("operations", []):
                        if op_data.get("executed") and not op_data.get("error"):
                            op = RenameOperation(
                                original_path=Path(op_data["original_path"]),
                                new_path=Path(op_data["new_path"]),
                                metadata=None,  # Metadata not needed for undo
                                strategy=op_data.get("strategy", "unknown"),
                                dry_run=False,
                                batch=op_data.get("batch", ""),
                            )
                            op.executed = True
                            op.timestamp = op_data.get("timestamp", "")
                            self.operations.append(op)
            except (json.JSONDecodeError, IOError, KeyError):
                pass
    
    def _save_log(self) -> None:
        """Save the rename log to disk (executed renames only; that is all undo needs)."""
        log_data = {
            "last_updated": datetime.now().isoformat(),
            "operations": [op.to_dict() for op in self.operations if op.executed],
        }
        
        RENAME_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RENAME_LOG_FILE, "w") as f:
            json.dump(log_data, f, indent=2)
    
    def generate_filename(self, metadata: PaperMetadata, original_path: Path) -> str:
        """
        Generate a standardized filename from metadata.
        
        Joins the first author's last name, the year, and the shortened title
        with underscores, omitting unavailable parts. Falls back to the cleaned
        original stem if needed. Uses the lowercase extension or .pdf.
        
        Args:
            metadata: Paper metadata.
            original_path: Original file path (for extension).
            
        Returns:
            Generated filename.
        
        Raises:
            UnsafeFilenameError: if no usable, visible name can be built.
        """
        parts = []
        
        # Every part goes through clean_text_for_filename (a-z, 0-9, "_" only)
        
        # Author (first author's last name)
        if metadata.authors:
            author = extract_author_lastname(metadata.authors[0])
            if author:
                author = clean_text_for_filename(author, max_words=1)
            if author:
                parts.append(author)
        
        # Year (already normalized to a plain int by PaperMetadata)
        if metadata.year:
            parts.append(clean_text_for_filename(str(metadata.year), max_words=1))
        
        # Title (first N words)
        if metadata.title:
            title_clean = clean_text_for_filename(
                metadata.title,
                max_words=self.config.max_title_words
            )
            if title_clean:
                parts.append(title_clean)
        
        # Fallback if we have nothing
        if not parts:
            stem = original_path.stem.replace("_", " ")
            parts.append(clean_text_for_filename(stem, max_words=5))
        
        # Join parts and add extension
        filename = "_".join(parts)
        
        # Clean up multiple underscores
        filename = re.sub(r"_+", "_", filename)
        filename = filename.strip("_")
        
        # Add extension
        extension = original_path.suffix.lower()
        if not extension:
            extension = ".pdf"

        # The cleaned stem is ASCII. Truncate from the end, where the title is.
        stem_budget = max(0, MAX_FILENAME_BYTES - len(extension.encode("utf-8")))
        filename = filename[:stem_budget].rstrip("_")
        if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", filename):
            filename += "_"

        result = f"{filename}{extension}"
        if not filename or len(filename) > stem_budget or not is_safe_filename(result):
            raise UnsafeFilenameError(f"no usable filename for {original_path.name}")
        return result
    
    def process_file(
        self,
        pdf_path: Path,
        dry_run: bool = True,
    ) -> RenameOperation:
        """
        Process a single PDF file.
        
        Args:
            pdf_path: Path to the PDF file.
            dry_run: If True, don't actually rename.
            
        Returns:
            RenameOperation with the result.
        """
        logger.info(f"Processing: {pdf_path.name}")
        
        # Aggregate metadata
        result = self.aggregator.aggregate(pdf_path)
        
        if not result.success:
            logger.warning(f"No metadata found for: {pdf_path.name}")
            # Create a failed operation
            return RenameOperation(
                original_path=pdf_path,
                new_path=pdf_path,
                metadata=None,
                strategy="failed",
                dry_run=dry_run,
            )
        
        # Generate new filename; it must stay in the file's own folder
        try:
            new_filename = self.generate_filename(result.metadata, pdf_path)
            desired = target_in_same_folder(pdf_path, new_filename)
            new_path = choose_target(desired, pdf_path, self._reserved)
        except UnsafeFilenameError as e:
            logger.error(f"Skipping {pdf_path.name}: {e}")
            skipped = RenameOperation(
                original_path=pdf_path,
                new_path=pdf_path,
                metadata=result.metadata,
                strategy=result.strategy,
                dry_run=dry_run,
                batch=self.batch_id,
            )
            skipped.error = str(e)
            return skipped
        # Skip if filename unchanged
        if new_path == pdf_path:
            logger.info(f"Filename unchanged: {pdf_path.name}")
            return RenameOperation(
                original_path=pdf_path,
                new_path=pdf_path,
                metadata=result.metadata,
                strategy=result.strategy,
                dry_run=dry_run,
            )
        
        # Create operation
        operation = RenameOperation(
            original_path=pdf_path,
            new_path=new_path,
            metadata=result.metadata,
            strategy=result.strategy,
            dry_run=dry_run,
            batch=self.batch_id,
        )
        
        # Claim the new name (and keep the old one) for the rest of this run,
        # so the preview and the real run pick the same names
        self._reserved.add(name_key(new_path))
        self._reserved.add(name_key(pdf_path))
        
        # Execute if not dry run, and log each rename as it happens
        if not dry_run:
            operation.execute()
            if operation.executed:
                self.operations.append(operation)
                self._save_log()
            return operation
        
        self.operations.append(operation)
        return operation
    
    def process_directory(
        self,
        directory: Path,
        recursive: bool = False,
        dry_run: bool = True,
    ) -> List[RenameOperation]:
        """
        Process all document files in a directory.
        
        Args:
            directory: Directory to process.
            recursive: If True, process subdirectories.
            dry_run: If True, don't actually rename.
            
        Returns:
            List of RenameOperations.
        """
        files = find_files(directory, DOCUMENT_EXTENSIONS, recursive=recursive)
        
        logger.info(f"Found {len(files)} document files in {directory}")
        
        operations = []
        for file_path in files:
            operation = self.process_file(file_path, dry_run=dry_run)
            operations.append(operation)
        
        return operations
    
    def latest_batch(self) -> Optional[str]:
        """Batch id of the most recent run that renamed something, or None."""
        batches = [op.batch for op in self.operations if op.executed]
        return max(batches) if batches else None
    
    def undo_last(self, batch: Optional[str] = None) -> int:
        """
        Undo the most recent batch of rename operations.
        
        Args:
            batch: Batch id to undo. Defaults to the most recent one.
        
        Returns:
            Number of operations undone. Renames that could not be undone
            (the old name is taken again, or the file was moved) are left
            in place and listed in ``self.undo_skipped``.
        """
        if batch is None:
            batch = self.latest_batch()
        self.undo_skipped = []
        if batch is None:
            return 0
        
        undone = 0
        for operation in reversed(self.operations):
            if not operation.executed or operation.batch != batch:
                continue
            if operation.undo():
                undone += 1
            else:
                self.undo_skipped.append(operation)
        
        skipped = set(self.undo_skipped)
        self.operations = [op for op in self.operations if op not in skipped]
        self._save_log()
        return undone
    
    def get_stats(self) -> Dict:
        """Get statistics about processed files."""
        total = len(self.operations)
        executed = sum(1 for op in self.operations if op.executed)
        failed = sum(1 for op in self.operations if op.error)
        
        strategies = {}
        for op in self.operations:
            strategies[op.strategy] = strategies.get(op.strategy, 0) + 1
        
        return {
            "total": total,
            "executed": executed,
            "failed": failed,
            "strategies": strategies,
        }
