import type { SearchResultFileType } from "../types";

const CODE_EXTENSIONS = new Set([
  "aidl",
  "asm",
  "bash",
  "bp",
  "c",
  "cc",
  "cfg",
  "cmake",
  "conf",
  "cpp",
  "cs",
  "csharp",
  "cxx",
  "fish",
  "go",
  "gradle",
  "h",
  "hh",
  "hpp",
  "hxx",
  "ini",
  "java",
  "js",
  "json",
  "jsx",
  "kt",
  "kts",
  "m",
  "make",
  "mk",
  "mm",
  "php",
  "proto",
  "py",
  "pyi",
  "rb",
  "rs",
  "sh",
  "soong",
  "swift",
  "toml",
  "ts",
  "tsx",
  "xml",
  "yaml",
  "yml"
]);

const CODE_LANGUAGES = new Set([
  "bash",
  "c",
  "cpp",
  "csharp",
  "go",
  "groovy",
  "java",
  "javascript",
  "kotlin",
  "make",
  "markdown",
  "php",
  "protobuf",
  "python",
  "ruby",
  "rust",
  "shell",
  "soong",
  "swift",
  "typescript"
]);

export function normalizeFileType(input?: string): SearchResultFileType | undefined {
  const value = input?.trim().toLowerCase();
  if (!value) return undefined;
  if (value === "pdf") return "pdf";
  if (value === "doc" || value === "docx" || value === "word") return "doc";
  if (value === "ppt" || value === "pptx") return "ppt";
  if (value === "xls" || value === "xlsx" || value === "excel") return "xls";
  if (value === "link" || value === "url" || value === "html") return "link";
  if (value === "txt" || value === "text") return "text";
  if (value === "code") return "code";
  const extension = value.replace(/^\./, "");
  if (CODE_EXTENSIONS.has(extension) || CODE_LANGUAGES.has(extension)) return "code";
  return "unknown";
}
