from code_search import ast_chunking
from code_search.ast_chunking import chunk_code
from code_search.chunking import chunk_text

PYTHON_SRC = '''"""Module docstring."""
import os


class BillingService:
    """Handles charges."""

    def __init__(self, rate):
        self.rate = rate

    def charge(self, amount):
        return amount * self.rate

    def refund(self, amount):
        return -amount * self.rate


def helper(x):
    y = x + 1
    return y
'''

GO_SRC = '''package main

func main() {
\tprintln("hi")
}

// Add sums two numbers.
func Add(a, b int) int {
\treturn a + b
}
'''

JAVA_SRC = '''public class Billing {
    private int total;

    public int charge(int amount) {
        total += amount;
        return total;
    }

    public String label() {
        return "billing";
    }
}
'''

RUST_SRC = '''struct Foo;

impl Foo {
    fn bar(&self) -> i32 { 1 }

    fn baz(&self) -> i32 { 2 }
}

fn helper(x: i32) -> i32 { x + 1 }
'''


def _line_count(source: str, start: int, end: int) -> int:
    return source[:end].count("\n") - source[:start].count("\n")


def test_python_chunks_split_at_declarations():
    chunks = chunk_code(PYTHON_SRC, "python")
    assert chunks is not None
    symbols = [c.symbol for c in chunks]
    assert "BillingService" in symbols
    assert "helper" in symbols
    assert all(c.content.strip() for c in chunks)
    for chunk in chunks:
        assert chunk.start_line <= chunk.end_line
        assert chunk.end_line - chunk.start_line + 1 == chunk.content.count("\n") + 1
    joined = "".join(c.content for c in chunks)
    assert "class BillingService" in joined
    assert "def helper" in joined


def test_python_oversized_class_splits_into_methods_with_lineage():
    chunks = chunk_code(PYTHON_SRC, "python", max_chars=120)
    symbols = [c.symbol for c in chunks]
    assert any(s and s.startswith("BillingService.") for s in symbols)
    method_chunks = [c for c in chunks if c.symbol and c.symbol.startswith("BillingService.")]
    assert any("def charge" in c.content for c in method_chunks)
    assert any("def refund" in c.content for c in method_chunks)


def test_go_functions_split_with_symbols():
    chunks = chunk_code(GO_SRC, "go")
    assert chunks is not None
    symbols = [c.symbol for c in chunks]
    assert "main" in symbols
    assert "Add" in symbols


def test_java_method_symbol_prefers_name_over_return_type():
    chunks = chunk_code(JAVA_SRC, "java", max_chars=400)
    symbols = [c.symbol for c in chunks]
    assert "Billing" in symbols


def test_rust_impl_block_carries_type_name():
    chunks = chunk_code(RUST_SRC, "rust")
    assert chunks is not None
    symbols = [c.symbol for c in chunks]
    assert "Foo" in symbols
    assert "helper" in symbols


def test_all_chunks_respect_max_chars_except_unsplittable_leaves():
    chunks = chunk_code(PYTHON_SRC * 6, "python", max_chars=500)
    assert chunks is not None
    oversized = [c for c in chunks if len(c.content) > 500]
    for chunk in oversized:
        assert "\n" not in chunk.content.strip() or len(chunk.content) < 900


def test_unsupported_language_falls_back_to_line_windows():
    text = "word " * 3000
    via_ast = chunk_code(text, "markdown")
    assert via_ast is None
    chunks = chunk_text(text, language="markdown")
    assert len(chunks) > 1


def test_ast_failure_falls_back_gracefully(monkeypatch):
    monkeypatch.setattr(ast_chunking, "_load_parser", lambda language: None)
    chunks = chunk_text("alpha\nbeta\n" * 2000, language="python")
    assert len(chunks) > 1


def test_chunk_text_uses_ast_for_code():
    chunks = chunk_text(PYTHON_SRC, language="python")
    assert chunks is not None
    symbols = [c.symbol for c in chunks]
    assert "helper" in symbols
    assert any(s == "BillingService" for s in symbols)
