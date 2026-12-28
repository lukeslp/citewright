"""
Text and identifier extraction utilities for CiteWright.

Handles extracting text, DOIs, arXiv IDs, ISBNs, and metadata from PDF files.
"""

import re
import unicodedata
from datetime import date
from itertools import chain
from pathlib import Path
from typing import Any, Optional, List
from dataclasses import dataclass

# Oldest year accepted as a publication year
MIN_YEAR = 1400


def normalize_year(value: Any) -> Optional[int]:
    """Return a plausible publication year, or None.

    Accepts an int, or a string of exactly four digits, between 1400 and next
    year. Anything else is dropped. Years come from APIs and from LLM output
    based on untrusted document text, and they end up in filenames, so a value
    like "../../x" must never get through.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        year = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]{4}", value.strip()):
        year = int(value.strip())
    else:
        return None
    return year if MIN_YEAR <= year <= date.today().year + 1 else None


def _open_pdf(pdf_path: Path):
    """Open a PDF with PyMuPDF (new ``pymupdf`` import name, old ``fitz`` as fallback)."""
    try:
        import pymupdf
    except ImportError:  # PyMuPDF older than 1.24
        import fitz as pymupdf
    return pymupdf.open(pdf_path)


@dataclass
class ExtractedIdentifiers:
    """Container for extracted identifiers from a document."""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    isbn: Optional[str] = None
    pmid: Optional[str] = None


@dataclass
class ExtractedMetadata:
    """Container for extracted metadata from a document."""
    title: Optional[str] = None
    authors: List[str] = None
    year: Optional[int] = None
    abstract: Optional[str] = None
    
    def __post_init__(self):
        if self.authors is None:
            self.authors = []
        self.year = normalize_year(self.year)


# Regex patterns for identifier extraction
# DOIs always start with "10." followed by a registrant code of 4+ digits
DOI_PATTERNS = [
    r'(?:doi[:\s]*)?(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,}(?:\.\d+)*/[^\s\]>"\']+)',
]

ARXIV_PATTERNS = [
    r'arXiv[:\s]*(\d{4}\.\d{4,5}(?:v\d+)?)',
    r'arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)',
    r'arxiv\.org/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)',
    # Old-style arXiv IDs
    r'arXiv[:\s]*([a-z-]+(?:\.[a-z-]+)?/\d{7}(?:v\d+)?)',
    r'arxiv\.org/(?:abs|pdf)/([a-z-]+(?:\.[a-z-]+)?/\d{7}(?:v\d+)?)',
]

ISBN_PATTERNS = [
    r'\bISBN[:\s-]*(?:13[:\s-]*)?(\d(?:[-\s]?\d){12})(?![\dX]|-\d)',
    r'\bISBN[:\s-]*(?:10[:\s-]*)?(\d(?:[-\s]?\d){8}[-\s]?[\dX])(?![\dX]|-\d)',
    r'\b(978[-\s]?\d[-\s]?\d{3}[-\s]?\d{5}[-\s]?\d)(?![\dX]|-\d)',
]

PMID_PATTERNS = [
    r'PMID[:\s]*(\d{7,8})',
    r'PubMed[:\s]*ID[:\s]*(\d{7,8})',
]

YEAR_PATTERN = r'\b(19\d{2}|20[0-3]\d)\b'
PDF_DATE_PATTERN = re.compile(
    r"(?:D:)?([0-9]{4})(?:[0-9]{2}){0,5}(?:Z|[+-][0-9]{2}(?:'?[0-9]{2})?'?)?"
)

# Embedded PDF titles that are really leftovers from the authoring tool
JUNK_TITLE_PATTERN = re.compile(
    r'^\s*(microsoft (word|powerpoint|excel) - |untitled\b)'
    r'|\.(docx?|pdf|tex|dvi|ps|pptx?|rtf|odt)\s*$',
    re.IGNORECASE,
)


def extract_text_from_file(file_path: Path, max_chars: int = 5000) -> Optional[str]:
    """
    Extract text from various file formats.
    
    Args:
        file_path: Path to the file.
        max_chars: Maximum characters to return.
        
    Returns:
        Extracted text or None if extraction fails.
    """
    suffix = file_path.suffix.lower()
    
    if suffix == '.pdf':
        return extract_text_from_pdf(file_path, max_chars=max_chars)
    elif suffix in ['.txt', '.md', '.py']:
        return extract_text_from_text_file(file_path, max_chars=max_chars)
    elif suffix == '.docx':
        return extract_text_from_docx(file_path, max_chars=max_chars)
    else:
        return None


def extract_text_from_pdf(pdf_path: Path, max_pages: int = 3, max_chars: int = 5000) -> Optional[str]:
    """
    Extract text from the first few pages of a PDF.
    
    Args:
        pdf_path: Path to the PDF file.
        max_pages: Maximum number of pages to extract.
        max_chars: Maximum characters to return.
        
    Returns:
        Extracted text or None if extraction fails.
    """
    try:
        doc = _open_pdf(pdf_path)
        text_parts = []
        
        for page_num in range(min(max_pages, len(doc))):
            page = doc[page_num]
            text_parts.append(page.get_text())
            if len("".join(text_parts)) >= max_chars:
                break
        
        doc.close()
        text = "".join(text_parts)[:max_chars]
        return text.strip() if text.strip() else None
        
    except Exception:
        return None


def extract_text_from_text_file(file_path: Path, max_chars: int = 5000) -> Optional[str]:
    """
    Extract text from text-based files (.txt, .md, .py).
    
    Args:
        file_path: Path to the text file.
        max_chars: Maximum characters to return.
        
    Returns:
        Extracted text or None if extraction fails.
    """
    try:
        # Try UTF-8 first
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read(max_chars)
        return text.strip() if text.strip() else None
    except UnicodeDecodeError:
        # Try alternative encodings
        for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    text = f.read(max_chars)
                return text.strip() if text.strip() else None
            except UnicodeDecodeError:
                continue
    except Exception:
        pass
    return None


def extract_text_from_docx(file_path: Path, max_chars: int = 5000) -> Optional[str]:
    """
    Extract text from Word documents (.docx; python-docx cannot read old .doc files).
    
    Args:
        file_path: Path to the Word document.
        max_chars: Maximum characters to return.
        
    Returns:
        Extracted text or None if extraction fails.
    """
    try:
        from docx import Document
        doc = Document(file_path)
        text_parts = []
        
        paragraphs = (para.text for para in doc.paragraphs)
        cells = (cell.text for table in doc.tables for row in table.rows for cell in row.cells)
        for part in chain(paragraphs, cells):
            text_parts.append(part)
            if len('\n'.join(text_parts)) >= max_chars:
                break
        
        text = '\n'.join(text_parts)[:max_chars]
        return text.strip() if text.strip() else None
    except ImportError:
        # python-docx not installed
        return None
    except Exception:
        return None


def extract_pdf_metadata(pdf_path: Path) -> ExtractedMetadata:
    """
    Extract embedded metadata from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file.
        
    Returns:
        ExtractedMetadata object with any found metadata.
    """
    metadata = ExtractedMetadata()
    
    try:
        doc = _open_pdf(pdf_path)
        pdf_meta = doc.metadata
        doc.close()
        
        if not pdf_meta:
            return metadata
        
        # Extract title
        title = (pdf_meta.get("title") or "").strip()
        # Ignore very short titles and authoring-tool leftovers like "Microsoft Word - draft.docx"
        if title and len(title) > 5 and not JUNK_TITLE_PATTERN.search(title):
            metadata.title = title
        
        # Extract author
        author = (pdf_meta.get("author") or "").strip()
        if author:
            # Split on common separators
            authors = re.split(r'[,;&]|\band\b', author)
            metadata.authors = [a.strip() for a in authors if a.strip()]
        
        # Extract year from various fields
        for field in ["creationDate", "modDate", "subject"]:
            field_value = pdf_meta.get(field, "")
            if field_value:
                match = PDF_DATE_PATTERN.fullmatch(field_value.strip()) if field != "subject" else None
                year = normalize_year(match.group(1)) if match else None
                year = year or extract_year(field_value)
                if year:
                    metadata.year = year
                    break
        
    except Exception:
        pass
    
    return metadata


def _valid_isbn(isbn: str) -> bool:
    if len(isbn) == 10:
        check = 10 if isbn[-1] == "X" else int(isbn[-1])
        total = sum(weight * int(digit) for weight, digit in zip(range(10, 1, -1), isbn))
        return (total + check) % 11 == 0
    total = sum((1 if index % 2 == 0 else 3) * int(digit) for index, digit in enumerate(isbn))
    return total % 10 == 0


def extract_identifiers(text: str) -> ExtractedIdentifiers:
    """
    Extract all identifiers (DOI, arXiv ID, ISBN, PMID) from text.
    
    Args:
        text: Text to search for identifiers.
        
    Returns:
        ExtractedIdentifiers object with any found identifiers.
    """
    identifiers = ExtractedIdentifiers()
    
    # Extract DOI
    for pattern in DOI_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            doi = match.group(1)
            # Strip sentence punctuation and retain closing parentheses that belong to the DOI.
            punctuation = ',;.\t\r\n ]>"\''
            doi = doi.rstrip(punctuation)
            if doi.endswith(")"):
                depth = 0
                unmatched = set()
                for index, char in enumerate(doi):
                    if char == "(":
                        depth += 1
                    elif char == ")":
                        if depth:
                            depth -= 1
                        else:
                            unmatched.add(index)
                while len(doi) - 1 in unmatched:
                    doi = doi[:-1].rstrip(punctuation)
            identifiers.doi = doi
            break
    
    # Extract arXiv ID
    for pattern in ARXIV_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            identifiers.arxiv_id = match.group(1)
            break
    
    # Extract ISBN
    checked_starts = set()
    for pattern in ISBN_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            # A longer candidate that failed its checksum cannot be retried as a shorter ISBN.
            if match.start() in checked_starts:
                continue
            checked_starts.add(match.start())
            # Normalize ISBN (remove hyphens/spaces)
            isbn = re.sub(r'[-\s]', '', match.group(1)).upper()
            if _valid_isbn(isbn):
                identifiers.isbn = isbn
                break
        if identifiers.isbn:
            break
    
    # Extract PMID
    for pattern in PMID_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            identifiers.pmid = match.group(1)
            break
    
    return identifiers


def extract_year(text: str) -> Optional[int]:
    """
    Extract a 4-digit year from text.
    
    Args:
        text: Text to search for a year.
        
    Returns:
        Year as integer or None if not found.
    """
    years = re.findall(YEAR_PATTERN, text)
    if years:
        # Prefer years in reasonable range (1990-2030)
        for year in years:
            year_int = int(year)
            if 1990 <= year_int <= 2030:
                return year_int
        # Fall back to first found year
        return int(years[0])
    return None


def clean_text_for_filename(text: str, max_words: int = 5) -> str:
    """
    Clean and format text for use in a filename.
    
    Args:
        text: Text to clean.
        max_words: Maximum number of words to include.
        
    Returns:
        Cleaned text suitable for a filename.
    """
    # Fold accents so "Müller" becomes "muller" rather than "mller"
    text = unicodedata.normalize('NFKD', str(text))
    text = ''.join(ch for ch in text if not unicodedata.combining(ch))
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, keep alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Take first N words
    words = text.split()[:max_words]
    
    # Join with underscores
    return '_'.join(words)


def extract_author_lastname(author_string: str) -> Optional[str]:
    """
    Extract the last name from an author string.
    
    Args:
        author_string: Author name in various formats.
        
    Returns:
        Last name or None if extraction fails.
    """
    if not author_string:
        return None
    
    author_string = author_string.strip()
    
    # Handle "Last, First" format
    if ',' in author_string:
        parts = author_string.split(',')
        return parts[0].strip()
    
    # Handle "First Last" format
    parts = author_string.split()
    if parts:
        return parts[-1].strip()
    
    return None


def guess_title_from_filename(filename: str) -> Optional[str]:
    """
    Attempt to extract a title from a filename.
    
    Args:
        filename: The filename to parse.
        
    Returns:
        Guessed title or None.
    """
    # Remove extension
    name = Path(filename).stem
    
    # Replace common separators with spaces
    name = re.sub(r'[-_.]', ' ', name)
    
    # Remove common prefixes like numbers, dates
    name = re.sub(r'^\d+\s*', '', name)
    name = re.sub(r'^\d{4}[-_\s]', '', name)
    
    # Clean up
    name = re.sub(r'\s+', ' ', name).strip()
    
    if len(name) > 10:  # Reasonable title length
        return name
    
    return None
