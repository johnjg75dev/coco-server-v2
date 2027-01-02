"""AST-aware chunking for source code via tree-sitter grammars.

Splits source files at syntactic boundaries (class/function/impl/... decls)
instead of fixed windows, so a function is never cut in the middle and gets
the right symbol lineage. Languages are loaded lazily from the individual
`tree-sitter-<lang>` wheels; anything unsupported or unparseable returns
``None`` so the caller can fall back to line-aware windows.

Strategy (in the spirit of Continue/LlamaIndex code splitters):

1. Decode the file to bytes and parse it once.
2. Walk the tree emitting *units*: a subtree that fits ``max_chars`` is one
   unit. Oversized subtrees are re-split by packing their named children up
   to the budget; a child that still exceeds the budget recurses. Leaves too
   big for the tree depth cap fall back to line windows.
3. Chunk symbols are dotted lineages: the nearest enclosing declaration-like
   ancestor (class/struct/trait/...) prefixes each child, e.g.
   ``BillingService.ChargeCard`` for a method chunk.
"""

from __future__ import annotations

import logging

from .chunking import TextChunk

logger = logging.getLogger(__name__)

_MAX_DEPTH = 10
_NAME_TYPES = (
    "identifier",
    "property_identifier",
    "field_identifier",
    "constant_identifier",
    "name",
    "type_identifier",
)
_CONTAINER_HINTS = (
    "class",
    "interface",
    "struct",
    "enum",
    "trait",
    "impl",
    "namespace",
    "object",
    "union",
    "record",
    "protocol",
    "mixin",
)
_GRAMMAR_LOADERS = {
    "python": ("tree_sitter_python", "language"),
    "go": ("tree_sitter_go", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "rust": ("tree_sitter_rust", "language"),
    "java": ("tree_sitter_java", "language"),
    "kotlin": ("tree_sitter_kotlin", "language"),
    "swift": ("tree_sitter_swift", "language"),
    "ruby": ("tree_sitter_ruby", "language"),
    "php": ("tree_sitter_php", "language_php"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "csharp": ("tree_sitter_c_sharp", "language"),
    "bash": ("tree_sitter_bash", "language"),
}

_parser_cache: dict[str, object] = {}


def _load_parser(language: str):
    if language in _parser_cache:
        return _parser_cache[language]
    parser = None
    loader = _GRAMMAR_LOADERS.get(language)
    if loader:
        module_name, attr = loader
        try:
            import importlib

            from tree_sitter import Language, Parser

            module = importlib.import_module(module_name)
            pointer = getattr(module, attr)()
            parser = Parser()
            parser.language = Language(pointer)
        except Exception:
            logger.warning("Could not load tree-sitter grammar for %s", language, exc_info=True)
            parser = None
    _parser_cache[language] = parser
    return parser


def _text(node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


_DECL_HINTS = (
    "function",
    "method",
    "class",
    "struct",
    "interface",
    "enum",
    "impl",
    "trait",
    "module",
    "namespace",
    "object",
    "declaration",
    "definition",
    "item",
)


def _name_of(node, source: bytes) -> str | None:
    """Best-effort declaration name: the first name-like identifier in the node."""
    if node is None:
        return None

    def scan(current, depth: int):
        if current is None or depth > 3:
            return None
        children = current.named_children
        preferred = [
            c for c in children if any(h in c.type.lower() for h in _DECL_HINTS)
        ]
        ordered = preferred + [c for c in children if c not in preferred]
        for child in ordered:
            if child.type in _NAME_TYPES:
                candidate = _text(child, source).strip()
                if candidate and len(candidate) <= 80 and all(c.isprintable() for c in candidate):
                    return candidate
        for child in ordered:
            found = scan(child, depth + 1)
            if found:
                return found
        return None

    return scan(node, 0)


def _qualified_name(node, prefix: str, source: bytes) -> str | None:
    own = _name_of(node, source)
    if prefix and own:
        return f"{prefix}.{own}"
    return own or (prefix or None)


def _is_container(node_type: str) -> bool:
    lowered = node_type.lower()
    return any(hint in lowered for hint in _CONTAINER_HINTS)


_NON_SIGNIFICANT_HINTS = (
    "import",
    "use_declaration",
    "use_clause",
    "include",
    "package",
    "preproc",
    "using_",
)


def _is_significant(node, source: bytes) -> bool:
    """True for declaration-like named entities that deserve their own chunk."""
    if _name_of(node, source) is None:
        return False
    lowered = node.type.lower()
    if any(hint in lowered for hint in _NON_SIGNIFICANT_HINTS):
        return False
    return any(hint in lowered for hint in _DECL_HINTS)


def _first_significant_name(nodes, source: bytes, name_prefix: str):
    for node in nodes:
        if _is_significant(node, source):
            return _qualified_name(node, name_prefix, source)
    return None


def _line_fallback(
    source: bytes, start_byte: int, end_byte: int, *, max_chars: int, symbol: str | None
) -> list[tuple[int, int, str | None]]:
    """Line-aware windows for a single unsplittable subtree, absolute positions."""
    units: list[tuple[int, int, str | None]] = []
    current_start: int | None = None
    current_end: int = start_byte
    current_len = 0
    offset = start_byte
    for line in source[start_byte:end_byte].splitlines(keepends=True):
        line_len = len(line)
        if current_start is not None and current_len + line_len > max_chars:
            units.append((current_start, current_end, symbol))
            current_start, current_len = None, 0
        if current_start is None:
            current_start = offset
        current_len += line_len
        current_end = offset + line_len
        offset += line_len
    if current_start is not None:
        units.append((current_start, end_byte, symbol))
    return units


def _split(
    node,
    source: bytes,
    units: list[tuple[int, int, str | None]],
    *,
    max_chars: int,
    name_prefix: str,
    depth: int,
) -> None:
    span = node.end_byte - node.start_byte
    if span <= max_chars:
        units.append((node.start_byte, node.end_byte, _qualified_name(node, name_prefix, source)))
        return
    children = node.named_children
    if not children or depth >= _MAX_DEPTH:
        units.extend(
            _line_fallback(
                source, node.start_byte, node.end_byte,
                max_chars=max_chars,
                symbol=_qualified_name(node, name_prefix, source),
            )
        )
        return
    child_prefix = name_prefix
    if _is_container(node.type):
        child_prefix = _qualified_name(node, name_prefix, source) or name_prefix
    _pack_siblings(children, source, units, max_chars=max_chars, name_prefix=child_prefix, depth=depth + 1)


def _pack_siblings(
    nodes,
    source: bytes,
    units: list[tuple[int, int, str | None]],
    *,
    max_chars: int,
    name_prefix: str,
    depth: int,
) -> None:
    buffer: list = []
    buffer_start: int | None = None
    buffer_end: int | None = None
    buffer_len = 0

    def flush() -> None:
        nonlocal buffer, buffer_start, buffer_end, buffer_len
        if buffer:
            symbol = _first_significant_name(buffer, source, name_prefix)
            units.append((buffer_start, buffer_end, symbol))
        buffer, buffer_start, buffer_end, buffer_len = [], None, None, 0

    for node in nodes:
        span = node.end_byte - node.start_byte
        if span > max_chars:
            flush()
            _split(node, source, units, max_chars=max_chars, name_prefix=name_prefix, depth=depth)
            continue
        if _is_significant(node, source):
            flush()
            units.append(
                (node.start_byte, node.end_byte, _qualified_name(node, name_prefix, source))
            )
            continue
        if buffer and (buffer_end - buffer_start) + span > max_chars:
            flush()
        buffer.append(node)
        buffer_start = node.start_byte if buffer_start is None else buffer_start
        buffer_end = node.end_byte

    flush()


def chunk_code(
    text: str,
    language: str | None,
    *,
    max_chars: int = 6000,
) -> list[TextChunk] | None:
    if not language:
        return None
    parser = _load_parser(language)
    if parser is None:
        return None
    source = text.encode("utf-8", errors="replace")
    try:
        tree = parser.parse(source)
    except Exception:
        logger.warning("tree-sitter parse failed for language %s", language, exc_info=True)
        return None
    root = tree.root_node
    units: list[tuple[int, int, str | None]] = []
    children = root.named_children
    if not children:
        return None
    _pack_siblings(children, source, units, max_chars=max_chars, name_prefix="", depth=0)
    if not units:
        return None
    chunks: list[TextChunk] = []
    for start_byte, end_byte, symbol in units:
        content = source[start_byte:end_byte].decode("utf-8", errors="replace")
        if not content.strip():
            continue
        start_line = source.count(b"\n", 0, start_byte) + 1
        end_line = start_line + content.count("\n")
        chunks.append(
            TextChunk(content=content, start_line=start_line, end_line=end_line, symbol=symbol)
        )
    return chunks
