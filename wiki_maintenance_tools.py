import argparse
import os
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

DEFAULT_WIKI_DIR = os.environ.get(
    "NOTES_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes"),
)
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queue.db")
CANONICAL_CATEGORIES = ("내신", "수행평가", "학생자치", "프로젝트", "인사이트")
SKIP_DIRS = {
    ".obsidian",
    ".archive",
    ".git",
    ".trash",
    ".raw",
    ".sub",
    "attachments",
    "assets",
    "node_modules",
    "__pycache__",
    "대화기록",
}
ASSET_EXTS = (".png", ".jpg", ".jpeg", ".pdf", ".svg", ".webp", ".gif", ".hwpx", ".hwp", ".docx")
WIKILINK_RE = re.compile(r"\[\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\]")


def _list_category_stems(wiki_dir: str, category: str) -> list[str]:
    cat_dir = Path(wiki_dir) / category
    if not cat_dir.is_dir():
        return []
    stems = [
        p.stem
        for p in cat_dir.glob("*.md")
        if not p.name.startswith("_") and not p.name.endswith("_ERROR_Fallback.md")
    ]
    return sorted(stems)


def _update_frontmatter_timestamp(text: str, ts_str: str) -> str:
    if re.search(r'(?m)^updated:\s*.*$', text):
        return re.sub(r'(?m)^updated:\s*.*$', f'updated: "{ts_str}"', text, count=1)
    return text


def append_wiki_log(
    action: str,
    title: str,
    category: str = "",
    details: str = "",
    wiki_dir: str = DEFAULT_WIKI_DIR,
) -> str:
    """Append a chronological entry to C:\\local wiki\\_LOG.md."""
    log_path = Path(wiki_dir) / "_LOG.md"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    if not log_path.exists():
        header = (
            "---\n"
            'title: "📜 로컬 위키 활동 로그 (LOG)"\n'
            'tags: ["Log", "Meta", "LLM_Wiki"]\n'
            f'updated: "{now_str}"\n'
            "---\n\n"
            "# 📜 로컬 위키 활동 로그 (Append-Only)\n"
        )
        log_path.write_text(header, encoding="utf-8")

    lines = [f"\n## [{now_str}] {action} | {title}"]
    if category:
        lines.append(f"- **카테고리**: {category}")
    if details:
        lines.append(f"- **상세**: {details}")
    entry = "\n".join(lines) + "\n"

    existing = log_path.read_text(encoding="utf-8", errors="replace")
    updated = _update_frontmatter_timestamp(existing, now_str).rstrip() + "\n" + entry
    log_path.write_text(updated, encoding="utf-8")
    return str(log_path)


def _sync_single_moc(wiki_dir: str, category: str, stems: list[str], ts_str: str) -> bool:
    moc_path = Path(wiki_dir) / category / f"_{category}_지도.md"
    if not moc_path.is_file():
        return False

    original = moc_path.read_text(encoding="utf-8", errors="replace")
    list_block = f"### 📚 {category} 문서 목록 (총 {len(stems)}건)\n\n" + "\n".join(
        f"- [[{s}]]" for s in stems
    ) + "\n"

    pattern = re.compile(rf"(?ms)^### 📚 {re.escape(category)} 문서 목록 \(총 \d+건\).*\Z")
    if pattern.search(original):
        updated = pattern.sub(list_block, original)
    else:
        updated = original.rstrip() + "\n\n" + list_block

    if updated != original:
        updated = _update_frontmatter_timestamp(updated, ts_str)
        moc_path.write_text(updated, encoding="utf-8")
        return True
    return False


def _sync_master_dashboard(wiki_dir: str, counts_by_cat: dict[str, list[str]], ts_str: str) -> bool:
    dash_path = Path(wiki_dir) / "_전체_대시보드.md"
    if not dash_path.is_file():
        return False

    original = dash_path.read_text(encoding="utf-8", errors="replace")
    updated = original

    for cat, stems in counts_by_cat.items():
        header_pat = re.compile(
            rf"(?ms)^(?P<hdr>## [^\n]*\[\[_{re.escape(cat)}_지도\|[^\]]+\]\]) \(총 \d+건\)\r?\n.*?(?=\r?\n## |\Z)"
        )
        m = header_pat.search(updated)
        if not m:
            continue
        hdr_prefix = m.group("hdr")
        preview = "\n".join(f"- [[{s}]]" for s in stems[:6])
        more_line = (
            f"\n- *... 외 {len(stems) - 6}건 더보기 ➔ [[_{cat}_지도|전체 보기]]*"
            if len(stems) > 6
            else ""
        )
        replacement = f"{hdr_prefix} (총 {len(stems)}건)\n{preview}{more_line}\n"
        updated = updated[: m.start()] + replacement + updated[m.end() :]

    updated = updated.rstrip() + "\n"
    if updated != original:
        updated = _update_frontmatter_timestamp(updated, ts_str)
        dash_path.write_text(updated, encoding="utf-8")
        return True
    return False


def sync_wiki_indexes(wiki_dir: str = DEFAULT_WIKI_DIR) -> dict:
    """Synchronize all 5 category MOC files and _전체_대시보드.md with actual files."""
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    stems_by_cat = {cat: _list_category_stems(wiki_dir, cat) for cat in CANONICAL_CATEGORIES}

    updated_files = []
    for cat, stems in stems_by_cat.items():
        if _sync_single_moc(wiki_dir, cat, stems, ts_str):
            updated_files.append(f"_{cat}_지도.md")

    if _sync_master_dashboard(wiki_dir, stems_by_cat, ts_str):
        updated_files.append("_전체_대시보드.md")

    return {
        "counts": {cat: len(stems) for cat, stems in stems_by_cat.items()},
        "total_notes": sum(len(stems) for stems in stems_by_cat.values()),
        "updated_files": updated_files,
    }


def _collect_active_markdown_files(wiki_dir: str) -> list[Path]:
    root = Path(wiki_dir)
    md_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if rel.parts and rel.parts[0] in SKIP_DIRS:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(".md") and not fname.endswith("_ERROR_Fallback.md"):
                md_files.append(Path(dirpath) / fname)
    return md_files


def _check_and_vacuum_db(db_path: str, auto_vacuum: bool) -> dict:
    db = Path(db_path)
    if not db.is_file():
        return {"exists": False}

    before_mb = round(db.stat().st_size / (1024 * 1024), 2)
    conn = sqlite3.connect(db, timeout=15)
    try:
        freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        wasted_mb = round((freelist * page_size) / (1024 * 1024), 2)
        vacuumed = False
        vacuum_error = None
        after_mb = before_mb

        if auto_vacuum and wasted_mb >= 20.0:
            try:
                conn.execute("VACUUM")
                conn.commit()
                vacuumed = True
                after_mb = round(db.stat().st_size / (1024 * 1024), 2)
            except Exception as exc:
                vacuum_error = str(exc)
    finally:
        conn.close()

    return {
        "exists": True,
        "before_mb": before_mb,
        "after_mb": after_mb,
        "wasted_mb": wasted_mb,
        "vacuumed": vacuumed,
        "vacuum_error": vacuum_error,
    }


def lint_wiki(
    wiki_dir: str = DEFAULT_WIKI_DIR,
    db_path: str = DEFAULT_DB_PATH,
    auto_vacuum: bool = False,
    write_log: bool = False,
) -> dict:
    """Audit wikilink integrity, orphan notes, duplicate H1 headings, MOC sync, and DB bloat."""
    root = Path(wiki_dir)
    md_files = _collect_active_markdown_files(wiki_dir)
    stems = {p.stem: p for p in md_files}

    in_links = defaultdict(list)
    broken_links = []
    duplicate_h1_notes = []
    underscore_notes = []

    for p in md_files:
        rel = str(p.relative_to(root))
        text = p.read_text(encoding="utf-8", errors="replace")

        if not p.stem.startswith("_"):
            if "_" in p.stem:
                underscore_notes.append(rel)
            if len(re.findall(r"^# .+", text, re.M)) > 1:
                duplicate_h1_notes.append(rel)

        text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        text_no_code = re.sub(r"`[^`\r\n]+`", "", text_no_code)
        for m in WIKILINK_RE.finditer(text_no_code):
            raw_target = m.group(1).strip()
            target = raw_target.split("|")[0].split("#")[0].strip()
            target_name = target.split("/")[-1]
            if target_name.endswith(".md"):
                target_name = target_name[:-3]
            if target_name in stems:
                in_links[target_name].append(p.stem)
            elif not target.lower().endswith(ASSET_EXTS):
                broken_links.append((rel, target))

    non_moc = [p for p in md_files if not p.stem.startswith("_")]
    orphan_notes = [str(p.relative_to(root)) for p in non_moc if len(in_links[p.stem]) == 0]

    missing_in_moc = {}
    for cat in CANONICAL_CATEGORIES:
        moc_path = root / cat / f"_{cat}_지도.md"
        moc_txt = moc_path.read_text(encoding="utf-8", errors="replace") if moc_path.is_file() else ""
        miss = [s for s in _list_category_stems(wiki_dir, cat) if s not in moc_txt]
        if miss:
            missing_in_moc[cat] = miss

    db_stats = _check_and_vacuum_db(db_path, auto_vacuum=auto_vacuum)

    report = {
        "total_md_files": len(md_files),
        "non_moc_notes": len(non_moc),
        "broken_links": broken_links,
        "orphan_notes": orphan_notes,
        "duplicate_h1_notes": duplicate_h1_notes,
        "underscore_notes": underscore_notes,
        "missing_in_moc": missing_in_moc,
        "db_stats": db_stats,
    }

    if write_log:
        db_msg = (
            f"queue.db {db_stats.get('after_mb', '?')}MB (낭비 {db_stats.get('wasted_mb', 0)}MB"
            + (", VACUUM 완료" if db_stats.get("vacuumed") else "")
            + ")"
            if db_stats.get("exists")
            else "queue.db 없음"
        )
        details = (
            f"전체 {len(non_moc)}건 | 깨진 링크 {len(broken_links)}건 | 고아 노트 {len(orphan_notes)}건 | "
            f"중복 H1 {len(duplicate_h1_notes)}건 | 언더바 파일명 {len(underscore_notes)}건 | "
            f"지도 누락 {sum(len(v) for v in missing_in_moc.values())}건 | {db_msg}"
        )
        append_wiki_log("lint", "정기 위키 건강검진", details=details, wiki_dir=wiki_dir)

    return report


def main():
    parser = argparse.ArgumentParser(description="Local Wiki Index Sync & Lint Tool")
    parser.add_argument("--wiki-dir", default=DEFAULT_WIKI_DIR)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--sync", action="store_true", help="Sync category MOCs and master dashboard")
    parser.add_argument("--lint", action="store_true", help="Run wiki health check")
    parser.add_argument("--vacuum", action="store_true", help="Auto-VACUUM queue.db if wasted >= 20MB")
    parser.add_argument("--log", action="store_true", help="Write lint summary to _LOG.md")
    args = parser.parse_args()

    if not args.sync and not args.lint:
        args.sync = True
        args.lint = True

    if args.sync:
        sync_res = sync_wiki_indexes(args.wiki_dir)
        print(
            f"[SYNC] total={sync_res['total_notes']} | counts={sync_res['counts']} | updated={sync_res['updated_files']}"
        )

    if args.lint:
        lint_res = lint_wiki(
            wiki_dir=args.wiki_dir,
            db_path=args.db_path,
            auto_vacuum=args.vacuum,
            write_log=args.log,
        )
        print(
            f"[LINT] notes={lint_res['non_moc_notes']} | broken_links={len(lint_res['broken_links'])} | "
            f"orphans={len(lint_res['orphan_notes'])} | dup_h1={len(lint_res['duplicate_h1_notes'])} | "
            f"underscore={len(lint_res['underscore_notes'])} | missing_moc={lint_res['missing_in_moc']} | "
            f"db={lint_res['db_stats']}"
        )


if __name__ == "__main__":
    main()
