# CiteWright

CiteWright is a Python CLI for renaming academic documents and media using metadata, with optional model assistance and BibTeX export. It requires Python 3.9 or later.

Anybody else have a huge folder full of files with names like `235680_download.PDF` and `smith_et_al_2008_full.pdf(2)`?

... yeah.

I wrote this because I got mass-downloading papers from Sci-Hub and then staring at a folder of cryptic filenames wondering which one was the paper about transformer attention mechanisms and which one was about soil bacteria. Life's too short.

## What It Does

- Strips text from documents and uses **arXiv, Semantic Scholar, Crossref, PubMed, OpenLibrary, and Unpaywall** to find the actual source
- Renames files to `Author_Year_Title.ext` like a civilized person
- Handles **PDF, TXT, Markdown, DOCX, and Python files** - throw it at it, let's find out
- Maintains a BibTeX database so you don't have to
- Previews renames by default, logs executed renames for undo, and never overwrites an existing file
- **Optionally** uses a local LLM (Ollama) or cloud providers (OpenAI, Anthropic, Gemini) if the free APIs come up empty

## The Philosophy

I built this with a "try the free stuff first" approach. Why pay for API calls when CrossRef is right there?

| Tier | What Happens |
| :--- | :--- |
| **1** | Check if the PDF already has metadata embedded. Usually garbage, but sometimes you get lucky. |
| **2** | Extract DOIs, arXiv IDs, ISBNs from the text and look them up. This is where the magic happens. |
| **3** | Search academic APIs using a usable title embedded in the PDF metadata. This does not infer a title from body text or the filename. |
| **4** | (Optional) Throw the text at an LLM and ask nicely. Costs money unless you're running Ollama locally. |

Documents without recognized identifiers or usable embedded titles generally need the optional model fallback. TXT, Markdown, DOCX, and Python files have no embedded PDF metadata, so they rely on identifiers in their text or model analysis. Embedded PDF author metadata can still provide a limited fallback. Scanned PDFs without extractable text cannot use text-based identifier lookup or model analysis; there is no OCR step.

## Installation

```bash
git clone https://github.com/lukeslp/citewright.git
cd citewright
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install .
```

Want the LLM-powered features and media processing?

```bash
pip install ".[all]"
```

## Usage

**Preview renames (dry run):**
```bash
citewright pdf ~/papers
```

**Actually rename things:**
```bash
citewright pdf ~/papers --execute
```

**Go recursive and spit out a BibTeX file:**
```bash
citewright pdf ~/papers -r --execute --bibtex library.bib
```

`--bibtex` writes or updates the specified file even during a rename dry run. A dry run prevents renaming; it does not suppress metadata lookups, optional model requests, or BibTeX output. An explicit `--dry-run` takes precedence over `--execute`.

**Let the LLM analyze the stubborn ones:**
```bash
citewright pdf ~/papers --ai --execute
```

**Rename photos and videos too (uses EXIF data):**
```bash
citewright media ~/photos --execute
```

**Use vision models to describe images:**
```bash
citewright media ~/photos --ai --execute
```

**Oh no go back (reverts the most recent run; run it again to step further back):**
```bash
citewright undo
```

## Configuration

Config lives at `~/.config/citewright/config.json`, or use the CLI:

```bash
citewright config --show
citewright config --ai-provider openai  # Select LLM provider
citewright config --ai-enabled
citewright config --unpaywall-email "you@example.com"
```

The Unpaywall email is optional but they appreciate it. Be cool.

Model analysis is disabled by default. Enable it for one command with `--ai`, or persist the setting with `citewright config --ai-enabled`. Install the optional clients with `pip install ".[ai]"` (also included in `.[all]`).

| Provider | Configuration |
| :--- | :--- |
| Ollama (default) | No API key. Requires a running server at `http://localhost:11434/v1` with `llama3.2` for text and `llava` for images. |
| OpenAI | Set `OPENAI_API_KEY` and select `openai`. |
| Anthropic | Set `ANTHROPIC_API_KEY` and select `anthropic`. |
| Gemini | Set `GEMINI_API_KEY` and select `gemini`. |

`CITEWRIGHT_AI_PROVIDER` overrides the saved provider. `CITEWRIGHT_AI_ENABLED=true` enables model analysis through the environment. Metadata lookups also accept `SEMANTIC_SCHOLAR_API_KEY` and `UNPAYWALL_EMAIL`.

With a cloud provider selected and model analysis enabled, document fallback sends the original filename and up to 4,000 characters of extracted text to that provider. Image analysis sends the image contents to the selected provider. Ollama sends these inputs to the local server instead. Regular metadata lookups send extracted identifiers or embedded PDF titles to external metadata services even when model analysis is disabled.

`citewright sources` lists providers and whether cloud API keys are set. Ollama connectivity is unchecked; this command does not verify that a server is running or that models are installed.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests make their own sample PDFs and never touch the network.

## License

[MIT](LICENSE). Do whatever.
