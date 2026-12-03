import re

HEADER = re.compile(r"@([A-Za-z]+)\s*\{\s*([^\s,{}]+)\s*,")
FIELD = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*\{")
SPACE = re.compile(r"\s*")
SPECIAL = "&%$#_{}~^\\"
ESCAPES = {
    **{"\\" + char: char for char in "&%$#_{}"},
    r"\textasciitilde{}": "~",
    r"\textasciicircum{}": "^",
    r"\textbackslash{}": "\\",
    r"{\textasciitilde}": "~",
    r"{\textasciicircum}": "^",
    r"{\textbackslash}": "\\",
}
ESCAPE = re.compile("|".join(re.escape(token) for token in ESCAPES))


def braced_value(text, start):
    """Read an emitted braced field. Escaped braces are literal text."""
    depth = 1
    pos = start
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos], pos + 1
        pos += 1
    raise ValueError("unclosed field")


def parse_generated_bibtex(text):
    """Parse the braced citation subset emitted by CiteWright."""
    pos = SPACE.match(text).end()
    entries = {}
    while pos < len(text):
        if text[pos] == "%":
            newline = text.find("\n", pos)
            pos = len(text) if newline == -1 else SPACE.match(text, newline).end()
            continue
        header = HEADER.match(text, pos)
        if header is None:
            raise ValueError(f"invalid entry at offset {pos}")
        key = header[2]
        if key in entries:
            raise ValueError(f"duplicate citation key {key}")
        fields = {}
        pos = SPACE.match(text, header.end()).end()
        while text[pos:pos + 1] != "}":
            field = FIELD.match(text, pos)
            if field is None:
                raise ValueError(f"invalid field at offset {pos}")
            if field[1] in fields:
                raise ValueError(f"duplicate field {field[1]}")
            fields[field[1]], pos = braced_value(text, field.end())
            pos = SPACE.match(text, pos).end()
            if text[pos:pos + 1] == ",":
                pos = SPACE.match(text, pos + 1).end()
            elif text[pos:pos + 1] != "}":
                raise ValueError(f"expected comma or end of entry at offset {pos}")
        entries[key] = fields
        pos = SPACE.match(text, pos + 1).end()
    return entries


def decode_latex_text(value):
    """Decode escaped literals and ignore internal TeX grouping braces."""
    result = []
    pos = 0
    while pos < len(value):
        escaped = ESCAPE.match(value, pos)
        if escaped:
            result.append(ESCAPES[escaped[0]])
            pos = escaped.end()
            continue
        char = value[pos]
        if char not in "{}":
            if char in SPECIAL:
                raise ValueError(f"unescaped character {char!r}")
            result.append(char)
        pos += 1
    return "".join(result)
