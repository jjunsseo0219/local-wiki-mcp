import os
import re
import sys
import json
import sqlite3
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from mcp import types as mcp_types
from mcp.server.mcpserver import MCPServer
import rag_engine
import knowledge_upsert

WIKI_APP_URI = "ui://local-wiki/app.html"
WIKI_APP_HTML_PATH = os.environ.get(
    "WIKI_APP_HTML",
    os.path.join(BASE_DIR, "wiki_app", "dist", "wiki_app.html"),
)
WIKI_ROOT = os.environ.get(
    "NOTES_DIR",
    r"C:\local wiki" if os.path.exists(r"C:\local wiki") else os.path.join(BASE_DIR, "notes"),
)
WIKI_SKIP_DIRS = {
    ".obsidian",
    ".raw",
    ".archive",
    ".sub",
    ".git",
    "attachments",
    "node_modules",
    "__pycache__",
    "대화기록",
}
KNOWN_CATEGORIES = ("내신", "수행평가", "학생자치", "프로젝트", "인사이트")
SENSITIVE_NAME_KEYWORDS = ("2fa", "비밀번호", "password", "secret", "credential", "백업_코드")

# Initialize MCP Server
server = MCPServer("local-wiki")

# ⚡ Pre-warm binary chunk cache for 0.002s instant response on first query
try:
    rag_engine.get_cached_chunk_matrix(force_reload=False)
except Exception:
    pass

# ⚡ Pre-warm local EmbeddingGemma 2 model asynchronously in background
import threading
def _prewarm_embedder():
    try:
        import embedder
        embedder.get_embedding_model()
    except Exception:
        pass
threading.Thread(target=_prewarm_embedder, daemon=True).start()

def _extract_matched_section(filepath: str, section_title: str, max_chars: int = 2000) -> str:
    """Extract the full matched markdown section (up to max_chars) so 1-turn answers need no extra read_wiki_note call."""
    if not filepath or not os.path.isfile(filepath):
        return ""
    try:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in (".pdf", ".hwpx", ".hwp"):
            raw = rag_engine.extract_non_md_markdown(filepath)
        else:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read(120_000)
        body = re.sub(r"^---\r?\n.*?\r?\n---\r?\n?", "", raw, flags=re.DOTALL).strip()
        if section_title and section_title not in ("개요", "본문"):
            sec_esc = re.escape(section_title.strip())
            m = re.search(rf"(?m)^(#{{1,4}})\s+.*{sec_esc}.*$", body)
            if m:
                level = len(m.group(1))
                start = m.start()
                next_h = re.search(rf"(?m)^#{{1,{level}}}\s+", body[m.end():])
                end = m.end() + next_h.start() if next_h else len(body)
                sec_text = body[start:end].strip()
                if len(sec_text) > max_chars:
                    return sec_text[:max_chars] + "\n...(이하 생략 — 전체 열람 시 read_wiki_note 호출)"
                return sec_text
        if len(body) > max_chars:
            return body[:max_chars] + "\n...(이하 생략 — 전체 열람 시 read_wiki_note 호출)"
        return body
    except Exception:
        return ""


@server.tool()
def search_wiki(query: str, top_k: int = 5, category: str = "", use_graph: bool = True, compact: bool = False) -> str:
    """
    Search the user's local Obsidian LLM Wiki using v4.0 Graph-Aware Hybrid RRF (BM25F + EmbeddingGemma 2 + 1~2 Hop Graph PPR).
    Optionally filter by category (내신, 수행평가, 학생자치, 프로젝트, 인사이트), toggle graph ranking, or set compact=True for lightweight metadata-only output.
    """
    try:
        results = rag_engine.hybrid_search_notes(
            query,
            top_k=top_k,
            candidate_k=25,
            category=category,
            use_graph=use_graph,
        )

        if not results:
            cat_msg = f", 카테고리: '{category}'" if category else ""
            return f"관련된 위키 노트를 찾지 못했습니다 (검색어: '{query}'{cat_msg})."

        cat_badge = f" | 카테고리: `{category}`" if category else ""
        engine_label = "BM25F + EmbeddingGemma 2 + Graph PPR" if use_graph else "BM25F + EmbeddingGemma 2"
        mode_badge = " | compact" if compact else ""
        output_lines = [f"### 🔍 위키 검색 결과: '{query}' ({engine_label}{cat_badge}{mode_badge}, 상위 {len(results)}건)"]
        for idx, r in enumerate(results, 1):
            title = r.get("title", "제목 없음")
            summary = r.get("summary", "").strip()
            section = r.get("matched_section", "개요")
            matched_chunk = r.get("matched_chunk", "").strip()
            sim = r.get("similarity", 0.0)
            rrf = r.get("rrf_score", 0.0)
            path = r.get("path", "")
            tags = r.get("tags", [])
            tag_str = f" `#{' #'.join(tags)}`" if tags else ""
            graph_badge = " `🕸️Graph+`" if r.get("graph_boosted") else ""

            related = r.get("related_notes", [])
            rel_line = ""
            if related:
                rel_str = ", ".join(f"[[{rn['title']}]] ({rn['direction']})" for rn in related)
                rel_line = f"\n   - **연결 노트 (1-Hop)**: {rel_str}"

            if compact:
                short_sum = (summary[:120] + "...") if len(summary) > 120 else summary
                entry = (
                    f"{idx}. **{title}** > `[{section}]` (유사도: {sim:.2f} | RRF: {rrf:.4f}){graph_badge}\n"
                    f"   - **요약**: {short_sum or '(요약 없음)'}\n"
                    f"   - **경로**: `{path}`{rel_line}"
                )
            else:
                preview = matched_chunk if matched_chunk else summary
                if len(preview) > 800:
                    preview = preview[:800] + "..."
                entry = (
                    f"{idx}. **{title}** > `[{section}]` (유사도: {sim:.2f} | RRF: {rrf:.4f}){graph_badge}{tag_str}\n"
                    f"   - **핵심 청크 내용**: {preview}\n"
                    f"   - **요약**: {summary}\n"
                    f"   - **경로**: `{path}`{rel_line}"
                )
                if idx == 1:
                    top_section = _extract_matched_section(path, section, max_chars=2000)
                    if top_section:
                        entry += f"\n\n   **[1순위 매칭 섹션 본문]**\n```markdown\n{top_section}\n```"

            output_lines.append(entry)

        bridge_paths = results[0].get("bridge_paths") if results else []
        if bridge_paths:
            path_lines = ["### 🕸️ 지식 그래프 연결 경로 (1~2 Hop)"]
            for bp in bridge_paths:
                chain = " ➔ ".join(f"[[{node}]]" for node in bp.get("nodes", []))
                path_lines.append(f"- ({bp.get('hops', 1)}-Hop) {chain}")
            output_lines.append("\n".join(path_lines))

        return "\n\n".join(output_lines)
    except Exception as e:
        return f"위키 검색 중 오류 발생: {e}"


@server.tool()
def explore_wiki_graph(target: str, depth: int = 2) -> str:
    """
    Explore 1~2 hop neighbors, inbound backlinks, and cross-category bridges around a wiki note title, filepath, or query.
    """
    try:
        safe_depth = 1 if int(depth or 2) <= 1 else 2
        data = rag_engine.explore_wiki_graph(target, depth=safe_depth)
        if "error" in data:
            return data["error"]

        center = data["center"]
        lines = [
            f"### 🕸️ 위키 그래프 탐색: [[{center['title']}]]",
            f"- **카테고리**: `{center['category']}` | **총 연결 차수 (1-Hop)**: {data['degree']}개",
            f"- **경로**: `{center['path']}`",
        ]

        if data.get("cross_category_counts"):
            cross_str = ", ".join(f"{k}({v})" for k, v in data["cross_category_counts"].items())
            lines.append(f"- **교차 영역 연결**: {cross_str}")

        outbound = data.get("outbound", [])
        inbound = data.get("inbound", [])
        lines.append(f"\n#### 📤 정방향 연결 ({len(outbound)}건)")
        if outbound:
            lines.extend(f"- [[{n['title']}]] (`{n['category']}`)" for n in outbound[:15])
        else:
            lines.append("- (없음)")

        lines.append(f"\n#### 📥 역링크 Backlinks ({len(inbound)}건)")
        if inbound:
            lines.extend(f"- [[{n['title']}]] (`{n['category']}`)" for n in inbound[:15])
        else:
            lines.append("- (없음)")

        if safe_depth >= 2:
            hop2 = data.get("hop2", [])
            lines.append(f"\n#### 🔭 2-Hop 확장 이웃 (상위 {len(hop2)}건)")
            if hop2:
                lines.extend(
                    f"- [[{n['title']}]] (`{n['category']}`, 경유: [[{n['via']}]] · 공유 브릿지 {n['shared_bridges']}개)"
                    for n in hop2
                )
            else:
                lines.append("- (없음)")

        return "\n".join(lines)
    except Exception as e:
        return f"그래프 탐색 중 오류 발생: {e}"

@server.tool()
def read_wiki_note(filepath: str) -> str:
    """
    Read the full markdown content of a specific wiki note.
    Pass the absolute filepath returned by search_wiki.
    """
    try:
        if not os.path.exists(filepath):
            # Try resolving inside notes/wiki
            candidate = os.path.join(BASE_DIR, "notes", "wiki", filepath)
            if os.path.exists(candidate):
                filepath = candidate
            else:
                return f"파일을 찾을 수 없습니다: {filepath}"

        ext = os.path.splitext(filepath)[1].lower()
        if ext in (".pdf", ".hwpx", ".hwp"):
            extracted = rag_engine.extract_non_md_markdown(filepath)
            return extracted if extracted else f"텍스트 레이어가 없는 스캔 문서이거나 빈 파일입니다: {filepath}"

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return content
    except Exception as e:
        return f"노트 읽기 중 오류 발생: {e}"

@server.tool()
def upsert_wiki_note(title: str, content: str, summary: str = "", category: str = "", tags: list[str] = None, force_new: bool = False, overwrite: bool = None) -> str:
    """
    Compile, smart-merge, replace (overwrite), or create a new master wiki note in Obsidian (Karpathy LLM Wiki pattern).
    - Set overwrite=True when replacing an existing note with a newly revised full master document so old outdated sections are not appended together.
    - Set overwrite=False when appending a short incremental snippet/note to an existing master document.
    - Leave overwrite=None (default) to auto-detect (full structured documents with > [!ABSTRACT] or multiple ## sections replace the old body; short notes append).
    Categories:
    - 내신 / 학습 (시험지 분석, 개념 정리, 요약 노트)
    - 과제 / 보고서 (탐구 보고서, 발표 계획서, 소논문)
    - 활동 / 운영 (동아리, 회의록, 회칙, 예산, 일정)
    - 프로젝트 (AI, LLM, RAG, 아두이노, 게임 기획, 개발)
    - 인사이트 (언어학, 건축, 교양, 독서, 리포트, 아이디어)
    """
    try:
        tags = tags or []
        res = knowledge_upsert.upsert_knowledge(
            title=title,
            content=content,
            summary=summary,
            tags=tags,
            category=category if category else None,
            force_new=force_new,
            overwrite=overwrite
        )

        # ⚡ Auto-backup to Git in background if WIKI_ROOT is a git repo (Non-blocking)
        def _git_sync_wiki_bg(note_title):
            try:
                import subprocess
                wiki_dir = WIKI_ROOT
                if os.path.exists(os.path.join(wiki_dir, ".git")):
                    subprocess.run(["git", "add", "."], cwd=wiki_dir, capture_output=True, timeout=20)
                    st = subprocess.run(["git", "status", "--porcelain"], cwd=wiki_dir, capture_output=True, text=True, timeout=10)
                    if st.stdout.strip():
                        clean_t = (note_title or "지식 노트").replace('"', '').strip()
                        subprocess.run(["git", "commit", "-m", f"auto(wiki): {clean_t} 등록/수정"], cwd=wiki_dir, capture_output=True, timeout=20)
                        subprocess.run(["git", "push", "origin", "main"], cwd=wiki_dir, capture_output=True, timeout=40)
            except Exception:
                pass

        threading.Thread(target=_git_sync_wiki_bg, args=(title,), daemon=True).start()

        mode_map = {
            "replaced": "기존 문서 최신 개정판으로 전면 교체 (구버전 중복 제거)",
            "merged": "기존 문서에 스마트 병합",
            "created": "새 마스터 문서 생성"
        }
        mode_kr = mode_map.get(res.get("mode"), "위키 문서 저장")
        return (
            f"✅ **위키 저장 완료** ({mode_kr})\n"
            f"- **제목**: {res.get('title')}\n"
            f"- **카테고리**: {res.get('category')}\n"
            f"- **파일 경로**: `{res.get('path')}`\n"
            f"- **상태**: {res.get('status')}\n"
            f"- **Git 자동 백업**: 위키 폴더가 Git 저장소인 경우 자동 커밋/푸시 가동"
        )
    except Exception as e:
        return f"위키 저장 중 오류 발생: {e}"

@server.tool()
def sync_wiki_embeddings() -> str:
    """
    Scan all markdown notes in notes/wiki/ and incrementally update 
    modified or newly added note embeddings into the SQLite database.
    Skips unchanged files automatically.
    """
    try:
        res = rag_engine.sync_note_embeddings()
        if not res:
            return "✅ 위키 임베딩 동기화 완료."
        if res.get("status") == "up_to_date":
            return f"✅ **임베딩 색인 최신 상태**: 총 {res.get('total_files', 0)}개 문서가 이미 최신 상태입니다. (수정/신규 파일 없음)"
        
        chunks_msg = f"- **생성된 지식 청크**: {res.get('total_chunks', 0)}개 청크 (400자+100자 오버랩)\n" if 'total_chunks' in res else ""
        return (
            f"✅ **위키 임베딩 & 청킹 동기화 완료**\n"
            f"- **신규/수정 반영**: {res.get('synced_count', 0)}개 문서\n"
            f"{chunks_msg}"
            f"- **삭제 정리**: {res.get('deleted_count', 0)}개 문서\n"
            f"- **전체 색인 문서**: {res.get('total_files', 0)}개 문서"
        )
    except Exception as e:
        return f"임베딩 동기화 중 오류 발생: {e}"


# ---------------------------------------------------------------------------
# MCP App Helpers, Resource & Tools (Antigravity Side Pane / Global Sidebar)
# ---------------------------------------------------------------------------

def _is_safe_wiki_path(filepath: str) -> str | None:
    if not filepath:
        return None
    try:
        real_root = os.path.realpath(WIKI_ROOT)
        real_target = os.path.realpath(filepath)
        if os.path.commonpath([real_root, real_target]) != real_root:
            return None
        if not os.path.isfile(real_target):
            return None
        rel_parts = os.path.relpath(real_target, real_root).replace("\\", "/").split("/")
        ext = os.path.splitext(real_target)[1].lower()
        skip_dirs = WIKI_SKIP_DIRS - ({"attachments"} if ext in (".pdf", ".hwpx", ".hwp") else set())
        if any(p.startswith(".") or p in skip_dirs for p in rel_parts[:-1]):
            return None
        fn_lower = os.path.basename(real_target).lower()
        if any(k in fn_lower for k in SENSITIVE_NAME_KEYWORDS):
            return None
        return real_target
    except Exception:
        return None


def _infer_category(filepath: str) -> str:
    try:
        rel = os.path.relpath(os.path.realpath(filepath), os.path.realpath(WIKI_ROOT))
        first = rel.replace("\\", "/").split("/")[0]
        if first in KNOWN_CATEGORIES:
            return first
    except Exception:
        pass
    return "기타"


def _parse_note_meta_fast(filepath: str) -> dict:
    title = os.path.splitext(os.path.basename(filepath))[0]
    summary = ""
    tags: list[str] = []
    mtime = 0.0
    mtime_str = ""
    try:
        mtime = os.path.getmtime(filepath)
        mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(4096)

        yaml_match = re.match(r"^---\r?\n(.*?)\r?\n---", head, re.DOTALL)
        if yaml_match:
            ym = yaml_match.group(1)
            t_m = re.search(r'^title:\s*["\']?(.*?)["\']?\s*$', ym, re.MULTILINE)
            if t_m and t_m.group(1).strip():
                title = t_m.group(1).strip().strip('"\'')
            tag_m = re.search(r"^tags:\s*\[(.*?)\]", ym, re.MULTILINE)
            if tag_m:
                tags = [t.strip().strip('"\'') for t in tag_m.group(1).split(",") if t.strip()]

        abs_match = re.search(r">\s*\[!ABSTRACT\][^\n]*\n>\s*([^\n]+)", head)
        if abs_match:
            summary = abs_match.group(1).strip()
    except Exception:
        pass

    return {
        "title": title,
        "path": filepath,
        "category": _infer_category(filepath),
        "tags": tags[:10],
        "summary": summary[:220],
        "mtime": mtime,
        "mtime_str": mtime_str,
    }


def _scan_wiki_index(category: str = "", limit: int = 150) -> dict:
    root_dir = WIKI_ROOT
    all_notes: list[dict] = []
    category_counts: dict[str, int] = {cat: 0 for cat in KNOWN_CATEGORIES}

    if os.path.exists(root_dir):
        for cur_root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in WIKI_SKIP_DIRS]
            for fn in files:
                if not fn.endswith(".md") or fn.endswith("_ERROR_Fallback.md"):
                    continue
                fn_lower = fn.lower()
                if any(k in fn_lower for k in SENSITIVE_NAME_KEYWORDS):
                    continue
                fp = os.path.join(cur_root, fn)
                meta = _parse_note_meta_fast(fp)
                cat = meta["category"]
                category_counts[cat] = category_counts.get(cat, 0) + 1
                if not category or category == "전체" or cat == category:
                    all_notes.append(meta)

    all_notes.sort(key=lambda item: item.get("mtime", 0.0), reverse=True)
    safe_limit = max(1, min(int(limit or 150), 300))
    return {
        "mode": "browse",
        "active_category": category or "전체",
        "total_notes": sum(category_counts.values()),
        "category_counts": category_counts,
        "notes": all_notes[:safe_limit],
    }


def _read_note_payload(filepath: str) -> dict:
    safe_path = _is_safe_wiki_path(filepath)
    if not safe_path:
        return {"error": f"접근할 수 없거나 존재하지 않는 위키 노트입니다: {filepath}"}

    meta = _parse_note_meta_fast(safe_path)
    try:
        ext = os.path.splitext(safe_path)[1].lower()
        if ext in (".pdf", ".hwpx", ".hwp"):
            raw_content = rag_engine.extract_non_md_markdown(safe_path)[:250_000]
            if not raw_content:
                raw_content = f"텍스트 레이어가 없는 파일입니다: {safe_path}"
        else:
            with open(safe_path, "r", encoding="utf-8", errors="replace") as f:
                raw_content = f.read(250_000)
        wikilinks = list(dict.fromkeys(re.findall(r"\[\[((?:[^|\]]|\](?!\]))+)(?:\|(?:[^\]]|\](?!\]))+)?\]\]", raw_content)))
        backlinks = rag_engine.get_backlinks_for_note(safe_path, max_items=10)
        return {
            "title": meta["title"],
            "path": safe_path,
            "category": meta["category"],
            "tags": meta["tags"],
            "mtime_str": meta["mtime_str"],
            "content": raw_content,
            "wikilinks": wikilinks[:40],
            "backlinks": backlinks,
        }
    except Exception as e:
        return {"error": f"노트 읽기 오류: {e}"}


def _get_sync_stats(run_sync: bool = False) -> dict:
    sync_result = None
    if run_sync:
        sync_result = rag_engine.sync_note_embeddings()

    db_path = os.path.join(BASE_DIR, "queue.db")
    indexed_files = 0
    indexed_chunks = 0
    db_mtimes: dict[str, float] = {}

    if os.path.exists(db_path):
        try:
            with sqlite3.connect(db_path, timeout=5.0) as conn:
                cur = conn.cursor()
                cur.execute("SELECT filepath, mtime FROM note_embeddings")
                for fp, mt in cur.fetchall():
                    db_mtimes[fp] = mt
                indexed_files = len(db_mtimes)
                cur.execute("SELECT COUNT(*) FROM note_chunks")
                row = cur.fetchone()
                indexed_chunks = int(row[0]) if row else 0
        except Exception:
            pass

    total_markdown = 0
    unsynced_hint = 0
    if os.path.exists(WIKI_ROOT):
        for cur_root, dirs, files in os.walk(WIKI_ROOT):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in WIKI_SKIP_DIRS]
            for fn in files:
                if not fn.endswith(".md") or fn.endswith("_ERROR_Fallback.md") or fn.startswith("_"):
                    continue
                if any(k in fn.lower() for k in SENSITIVE_NAME_KEYWORDS):
                    continue
                fp = os.path.join(cur_root, fn)
                if rag_engine._is_index_hub(fp):
                    continue
                total_markdown += 1
                try:
                    if fp not in db_mtimes or db_mtimes[fp] != os.path.getmtime(fp):
                        unsynced_hint += 1
                except Exception:
                    pass

    last_maintenance = ""
    log_path = os.path.join(BASE_DIR, "weekly_maintenance.log")
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if lines:
                m = re.match(r"^\[([^\]]+)\]", lines[-1])
                last_maintenance = m.group(1) if m else lines[-1][:25]
        except Exception:
            pass

    payload = {
        "indexed_files": indexed_files,
        "indexed_chunks": indexed_chunks,
        "total_markdown": total_markdown,
        "unsynced_hint": unsynced_hint,
        "last_maintenance": last_maintenance,
    }
    if sync_result is not None:
        payload["sync_result"] = sync_result
    return payload


@server.resource(
    WIKI_APP_URI,
    name="Local Wiki Explorer",
    title="Local Wiki",
    description="Interactive Obsidian Local Wiki Explorer, Hybrid Search & Reader UI",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def wiki_app_html() -> str:
    """Serve the single-file Local Wiki MCP App UI."""
    if not os.path.exists(WIKI_APP_HTML_PATH):
        return (
            "<!DOCTYPE html><html><body style='font-family:sans-serif;padding:24px'>"
            "<h3>Local Wiki UI 번들이 아직 빌드되지 않았습니다.</h3>"
            f"<p>경로: <code>{WIKI_APP_HTML_PATH}</code></p></body></html>"
        )
    with open(WIKI_APP_HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


WIKI_PANE_META = {
    "ui": {"resourceUri": WIKI_APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Local Wiki"},
            {"type": "global", "title": "Local Wiki"},
        ]
    },
}

APP_ONLY_META = {"ui": {"visibility": ["app"]}}


@server.tool(
    name="open_wiki_explorer",
    title="Local Wiki",
    description=(
        "Open the interactive Local Wiki explorer in Antigravity's side pane or sidebar. "
        "Optionally pre-filter by category, run a hybrid search query, or open a specific note filepath."
    ),
    meta=WIKI_PANE_META,
)
def open_wiki_explorer(query: str = "", category: str = "", filepath: str = "") -> mcp_types.CallToolResult:
    """Open Local Wiki UI (works with empty {} args from sidebar / '+' menu)."""
    browse_data = _scan_wiki_index(category=category, limit=150)

    if query and query.strip():
        results = rag_engine.hybrid_search_notes(
            query.strip(),
            top_k=12,
            candidate_k=25,
            category=category if category and category != "전체" else "",
        )
        formatted = []
        for r in results:
            fp = r.get("path", "")
            formatted.append({
                "title": r.get("title", "제목 없음"),
                "path": fp,
                "category": _infer_category(fp),
                "tags": r.get("tags", []),
                "summary": (r.get("summary") or "")[:220],
                "mtime": os.path.getmtime(fp) if fp and os.path.exists(fp) else 0.0,
                "mtime_str": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%Y-%m-%d %H:%M") if fp and os.path.exists(fp) else "",
                "similarity": float(r.get("similarity", 0.0)),
                "rrf_score": float(r.get("rrf_score", 0.0)),
                "matched_section": r.get("matched_section", "개요"),
                "matched_chunk": (r.get("matched_chunk") or "")[:260],
            })
        payload = {
            "mode": "search",
            "query": query.strip(),
            "active_category": category or "전체",
            "total_notes": browse_data["total_notes"],
            "category_counts": browse_data["category_counts"],
            "notes": formatted,
        }
        summary_text = f"Local Wiki 탐색기를 열었습니다 (검색어: '{query.strip()}', {len(formatted)}건)."
    else:
        payload = browse_data
        summary_text = f"Local Wiki 탐색기를 열었습니다 (총 {browse_data['total_notes']}개 노트)."

    if filepath and filepath.strip():
        payload["selected_note"] = _read_note_payload(filepath.strip())

    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=summary_text)],
        structured_content=payload,
    )


@server.tool(
    name="app_wiki_browse",
    title="Browse Wiki Notes (App Only)",
    description="App-only backend tool to list and filter wiki notes.",
    meta=APP_ONLY_META,
)
def app_wiki_browse(category: str = "", limit: int = 150) -> mcp_types.CallToolResult:
    data = _scan_wiki_index(category=category, limit=limit)
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=f"Listed {len(data['notes'])} notes.")],
        structured_content=data,
    )


@server.tool(
    name="app_wiki_search",
    title="Search Wiki Notes (App Only)",
    description="App-only backend tool to run True RRF hybrid search on the wiki.",
    meta=APP_ONLY_META,
)
def app_wiki_search(query: str, top_k: int = 12) -> mcp_types.CallToolResult:
    q = (query or "").strip()
    if not q:
        return app_wiki_browse()
    browse_meta = _scan_wiki_index(limit=1)
    safe_k = max(1, min(int(top_k or 12), 25))
    results = rag_engine.hybrid_search_notes(q, top_k=safe_k, candidate_k=24)
    formatted = []
    for r in results:
        fp = r.get("path", "")
        formatted.append({
            "title": r.get("title", "제목 없음"),
            "path": fp,
            "category": _infer_category(fp),
            "tags": r.get("tags", []),
            "summary": (r.get("summary") or "")[:220],
            "mtime": os.path.getmtime(fp) if fp and os.path.exists(fp) else 0.0,
            "mtime_str": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%Y-%m-%d %H:%M") if fp and os.path.exists(fp) else "",
            "similarity": float(r.get("similarity", 0.0)),
            "rrf_score": float(r.get("rrf_score", 0.0)),
            "matched_section": r.get("matched_section", "개요"),
            "matched_chunk": (r.get("matched_chunk") or "")[:260],
        })
    payload = {
        "mode": "search",
        "query": q,
        "total_notes": browse_meta["total_notes"],
        "category_counts": browse_meta["category_counts"],
        "notes": formatted,
    }
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=f"Found {len(formatted)} notes for '{q}'.")],
        structured_content=payload,
    )


@server.tool(
    name="app_wiki_read_note",
    title="Read Wiki Note (App Only)",
    description="App-only backend tool to read full markdown note content inside WIKI_ROOT.",
    meta=APP_ONLY_META,
)
def app_wiki_read_note(filepath: str) -> mcp_types.CallToolResult:
    detail = _read_note_payload(filepath)
    if "error" in detail:
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=detail["error"])],
            structured_content=detail,
            is_error=True,
        )
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=f"Loaded {detail['title']}")],
        structured_content=detail,
    )


@server.tool(
    name="app_wiki_sync_status",
    title="Wiki Sync & Index Status (App Only)",
    description="App-only backend tool to inspect or run incremental wiki embedding sync.",
    meta=APP_ONLY_META,
)
def app_wiki_sync_status(run_sync: bool = False) -> mcp_types.CallToolResult:
    stats = _get_sync_stats(run_sync=run_sync)
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=f"Indexed {stats['indexed_files']}/{stats['total_markdown']} notes.")],
        structured_content=stats,
    )


if __name__ == "__main__":
    server.run(transport="stdio")
