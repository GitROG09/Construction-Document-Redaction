"""Export the project directory tree and source files to one text file."""


from pathlib import Path




ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT_DIR / "codebase_dump.txt"


CODE_EXTENSIONS = {
    ".bat",
    ".c",
    ".cfg",
    ".cpp",
    ".cs",
    ".css",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".jsx",
    ".json",
    ".md",
    ".py",
    ".rs",
    ".sql",
    ".sh",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


CODE_FILENAMES = {
    "Dockerfile",
    "Makefile",
    "Procfile",
    "requirements.txt",
}


IGNORE_DIRS = {
    ".claude",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
    "temp",
    "data/intermediate/llm_cache",
    "data/intermediate/profile_cache",
    "data/intermediate/visual_identity",
    "data/reports",
    "data/sessions",
    
}




def is_ignored(path: Path) -> bool:
    """Return whether a path is inside an excluded directory."""
    return any(part in IGNORE_DIRS for part in path.parts)




def included_files() -> list[Path]:
    """Return source and project-text files included in the export."""
    return sorted(
        path
        for path in ROOT_DIR.rglob("*")
        if path.is_file()
        and path != OUTPUT_FILE
        and not is_ignored(path.relative_to(ROOT_DIR))
        and (path.name in CODE_FILENAMES or path.suffix.lower() in CODE_EXTENSIONS)
    )




def render_tree(files: list[Path]) -> str:
    """Render a compact tree containing the exported files and directories."""
    tree: dict[str, dict] = {}
    for file_path in files:
        current = tree
        for part in file_path.relative_to(ROOT_DIR).parts:
            current = current.setdefault(part, {})


    lines = [ROOT_DIR.name]


    def walk(branch: dict[str, dict], prefix: str = "") -> None:
        entries = sorted(branch.items(), key=lambda item: (not bool(item[1]), item[0].lower()))
        for index, (name, children) in enumerate(entries):
            is_last = index == len(entries) - 1
            connector = "`-- " if is_last else "|-- "
            lines.append(f"{prefix}{connector}{name}")
            if children:
                walk(children, prefix + ("    " if is_last else "|   "))


    walk(tree)
    return "\n".join(lines)




def write_export() -> None:
    files = included_files()


    with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as output:
        output.write("CODEBASE DIRECTORY TREE\n")
        output.write("=" * 100 + "\n\n")
        output.write(render_tree(files))
        output.write("\n\n\nCODEBASE FILE CONTENTS\n")
        output.write("=" * 100 + "\n")


        for file_path in files:
            relative_path = file_path.relative_to(ROOT_DIR)
            output.write(f"\n\n{'=' * 100}\n")
            output.write(f"FILE: {relative_path}\n")
            output.write(f"{'-' * 100}\n")
            try:
                output.write(file_path.read_text(encoding="utf-8", errors="replace"))
                output.write("\n")
            except OSError as error:
                output.write(f"[ERROR READING FILE: {error}]\n")


    print(f"Export completed: {OUTPUT_FILE}")
    print(f"Included {len(files)} files.")




if __name__ == "__main__":
    write_export()
