"""
Media Renamer for CiteWright.

Handles renaming image and video files using metadata extraction
and optional vision-model-based description.
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from .utils.config import get_config, LOG_DIR
from .utils.extractors import clean_text_for_filename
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
MEDIA_LOG_FILE = LOG_DIR / "media_rename_log.json"


def extract_image_metadata(image_path: Path) -> Dict:
    """
    Extract metadata from an image file.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        Dictionary with extracted metadata.
    """
    metadata = {
        "filename": image_path.name,
        "extension": image_path.suffix.lower(),
        "size": image_path.stat().st_size if image_path.exists() else 0,
    }
    
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        
        with Image.open(image_path) as img:
            metadata["width"] = img.width
            metadata["height"] = img.height
            metadata["format"] = img.format
            metadata["mode"] = img.mode
            
            # Extract EXIF data
            exif_data = img._getexif()
            if exif_data:
                exif = {}
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if isinstance(value, bytes):
                        continue  # Skip binary data
                    exif[tag] = value
                
                metadata["exif"] = exif
                
                # Extract useful fields
                if "DateTimeOriginal" in exif:
                    metadata["date_taken"] = exif["DateTimeOriginal"]
                elif "DateTime" in exif:
                    metadata["date_taken"] = exif["DateTime"]
                
                if "Make" in exif:
                    metadata["camera_make"] = exif["Make"]
                if "Model" in exif:
                    metadata["camera_model"] = exif["Model"]
    except ImportError:
        logger.debug("PIL not available for image metadata extraction")
    except Exception as e:
        logger.debug(f"Failed to extract image metadata: {e}")
    
    return metadata


def extract_video_metadata(video_path: Path) -> Dict:
    """
    Extract metadata from a video file.
    
    Args:
        video_path: Path to the video file.
        
    Returns:
        Dictionary with extracted metadata.
    """
    metadata = {
        "filename": video_path.name,
        "extension": video_path.suffix.lower(),
        "size": video_path.stat().st_size if video_path.exists() else 0,
    }
    
    try:
        import cv2
        
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            metadata["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            metadata["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            metadata["fps"] = cap.get(cv2.CAP_PROP_FPS)
            metadata["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if metadata["fps"] > 0:
                metadata["duration"] = metadata["frame_count"] / metadata["fps"]
        
        cap.release()
    except ImportError:
        logger.debug("OpenCV not available for video metadata extraction")
    except Exception as e:
        logger.debug(f"Failed to extract video metadata: {e}")
    
    return metadata


class MediaRenameOperation:
    """Represents a single media rename operation."""
    
    def __init__(
        self,
        original_path: Path,
        new_path: Path,
        metadata: Dict,
        method: str,
        dry_run: bool = True,
        batch: str = "",
    ):
        self.original_path = original_path
        self.new_path = new_path
        self._undo_paths = original_path, new_path
        self.metadata = metadata
        self.method = method
        self.dry_run = dry_run
        self.batch = batch
        self.timestamp = datetime.now().isoformat()
        self.executed = False
        self.error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging.

        Raw EXIF is left out: it can hold GPS coordinates, and some of its
        values are not JSON-serializable.
        """
        original_path, new_path = self._undo_paths
        return {
            "original_path": str(original_path),
            "new_path": str(new_path),
            "metadata": {k: v for k, v in (self.metadata or {}).items() if k != "exif"},
            "method": self.method,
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


class MediaRenamer:
    """
    Renames media files (images, videos) based on metadata.

    Uses EXIF data, file properties, and optionally vision models
    to generate descriptive filenames.
    """
    
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".heic"}
    VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    
    def __init__(self):
        self.config = get_config()
        self.operations: List[MediaRenameOperation] = []
        self._ai_analyzer = None
        # One batch per run, so undo can revert just the most recent run
        self.batch_id = datetime.now().isoformat()
        self._reserved: Set[str] = set()
        self.undo_skipped: List[MediaRenameOperation] = []
        self._load_log()
    
    def _load_log(self) -> None:
        """Load executed renames from disk so undo works across runs."""
        if not MEDIA_LOG_FILE.exists():
            return
        try:
            with open(MEDIA_LOG_FILE, "r") as f:
                data = json.load(f)
            for op_data in data.get("operations", []):
                if op_data.get("executed") and not op_data.get("error"):
                    op = MediaRenameOperation(
                        original_path=Path(op_data["original_path"]),
                        new_path=Path(op_data["new_path"]),
                        metadata=op_data.get("metadata") or {},
                        method=op_data.get("method", "unknown"),
                        dry_run=False,
                        batch=op_data.get("batch", ""),
                    )
                    op.executed = True
                    op.timestamp = op_data.get("timestamp", "")
                    self.operations.append(op)
        except (json.JSONDecodeError, IOError, KeyError):
            pass
    
    def _save_log(self) -> None:
        """Save executed renames to disk."""
        log_data = {
            "last_updated": datetime.now().isoformat(),
            "operations": [op.to_dict() for op in self.operations if op.executed],
        }
        MEDIA_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(MEDIA_LOG_FILE, "w") as f:
            json.dump(log_data, f, indent=2, default=str)

    @property
    def ai_analyzer(self):
        """Lazy load LLM analyzer."""
        if self._ai_analyzer is None and self.config.ai_enabled:
            from .ai_analyzer import AIAnalyzer
            self._ai_analyzer = AIAnalyzer()
        return self._ai_analyzer
    
    def _is_image(self, path: Path) -> bool:
        """Check if file is an image."""
        return path.suffix.lower() in self.IMAGE_EXTENSIONS
    
    def _is_video(self, path: Path) -> bool:
        """Check if file is a video."""
        return path.suffix.lower() in self.VIDEO_EXTENSIONS
    
    def generate_filename(
        self,
        metadata: Dict,
        original_path: Path,
        ai_description: Optional[str] = None,
    ) -> str:
        """
        Generate a filename from metadata.
        
        Args:
            metadata: Extracted metadata.
            original_path: Original file path.
            ai_description: Optional vision-model-generated description.
            
        Returns:
            Generated filename.
        
        Raises:
            UnsafeFilenameError: if no usable, visible name can be built.
        """
        parts = []
        
        # Every part goes through clean_text_for_filename (a-z, 0-9, "_" only)
        
        # Use vision model description if available
        if ai_description:
            # Extract suggested filename from vision model response
            clean_desc = clean_text_for_filename(ai_description, max_words=5)
            if clean_desc:
                parts.append(clean_desc)
        
        # Use date if available
        date_str = metadata.get("date_taken")
        if date_str:
            try:
                # Parse common date formats
                for fmt in ["%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d"]:
                    try:
                        dt = datetime.strptime(str(date_str), fmt)
                        parts.insert(0, clean_text_for_filename(dt.strftime("%Y%m%d"), max_words=1))
                        break
                    except ValueError:
                        continue
            except Exception:
                pass
        
        # Use camera info if available
        camera = metadata.get("camera_model") or metadata.get("camera_make")
        if camera and not ai_description:
            parts.append(clean_text_for_filename(camera, max_words=2))
        
        # Use dimensions for images/videos
        width = metadata.get("width")
        height = metadata.get("height")
        if width and height and not ai_description:
            parts.append(clean_text_for_filename(f"{width}x{height}", max_words=1))
        
        # Fallback to original stem
        if not parts:
            parts.append(clean_text_for_filename(original_path.stem, max_words=5))
        
        filename = "_".join(parts)
        filename = re.sub(r"_+", "_", filename).strip("_")
        
        extension = original_path.suffix.lower()
        stem_budget = max(0, MAX_FILENAME_BYTES - len(extension.encode("utf-8")))
        filename = filename[:stem_budget].rstrip("_")
        if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", filename):
            filename += "_"

        result = f"{filename}{extension}"
        if not filename or not is_safe_filename(result):
            raise UnsafeFilenameError(f"no usable filename for {original_path.name}")
        return result
    
    def process_file(
        self,
        file_path: Path,
        use_ai: bool = False,
        dry_run: bool = True,
    ) -> MediaRenameOperation:
        """
        Process a single media file.
        
        Args:
            file_path: Path to the media file.
            use_ai: Whether to use vision model for description.
            dry_run: If True, don't actually rename.
            
        Returns:
            MediaRenameOperation with the result.
        """
        logger.info(f"Processing media: {file_path.name}")
        
        # Extract metadata
        if self._is_image(file_path):
            metadata = extract_image_metadata(file_path)
            method = "image_metadata"
        elif self._is_video(file_path):
            metadata = extract_video_metadata(file_path)
            method = "video_metadata"
        else:
            metadata = {"filename": file_path.name}
            method = "fallback"
        
        # Try vision model analysis if enabled
        ai_description = None
        if use_ai and self.ai_analyzer and self._is_image(file_path):
            try:
                result = self.ai_analyzer.analyze_image(file_path)
                if result and "description" in result:
                    ai_description = result["description"]
                    method = "vision_model"
            except Exception as e:
                logger.debug(f"vision model analysis failed: {e}")
        
        # Generate new filename; it must stay in the file's own folder
        try:
            if not self._is_image(file_path) and not self._is_video(file_path):
                raise UnsafeFilenameError("unsupported file extension")
            new_filename = self.generate_filename(metadata, file_path, ai_description)
            desired = target_in_same_folder(file_path, new_filename)
        except UnsafeFilenameError as e:
            logger.error(f"Skipping {file_path.name}: {e}")
            skipped = MediaRenameOperation(
                original_path=file_path,
                new_path=file_path,
                metadata=metadata,
                method=method,
                dry_run=dry_run,
                batch=self.batch_id,
            )
            skipped.error = str(e)
            return skipped
        new_path = choose_target(desired, file_path, self._reserved)
        
        # Create operation
        operation = MediaRenameOperation(
            original_path=file_path,
            new_path=new_path,
            metadata=metadata,
            method=method,
            dry_run=dry_run,
            batch=self.batch_id,
        )
        
        if new_path == file_path:
            return operation
        
        # Claim the new name (and keep the old one) for the rest of this run
        self._reserved.add(name_key(new_path))
        self._reserved.add(name_key(file_path))
        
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
        use_ai: bool = False,
        dry_run: bool = True,
    ) -> List[MediaRenameOperation]:
        """
        Process all media files in a directory.
        
        Args:
            directory: Directory to process.
            recursive: If True, process subdirectories.
            use_ai: Whether to use vision model for descriptions.
            dry_run: If True, don't actually rename.
            
        Returns:
            List of MediaRenameOperations.
        """
        all_extensions = self.IMAGE_EXTENSIONS | self.VIDEO_EXTENSIONS
        media_files = find_files(directory, all_extensions, recursive=recursive)
        
        logger.info(f"Found {len(media_files)} media files in {directory}")
        
        operations = []
        for file_path in media_files:
            operation = self.process_file(file_path, use_ai=use_ai, dry_run=dry_run)
            operations.append(operation)
        
        return operations
    
    def latest_batch(self) -> Optional[str]:
        """Batch id of the most recent run that renamed something, or None."""
        batches = [op.batch for op in self.operations if op.executed]
        return max(batches) if batches else None
    
    def undo_last(self, batch: Optional[str] = None) -> int:
        """Undo the most recent batch of operations (or the given batch)."""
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
