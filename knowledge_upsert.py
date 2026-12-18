import os
import sys
import json
import sqlite3
import argparse
import re
import urllib.request
from html.parser import HTMLParser
import numpy as np
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import embedder
import rag_engine
import wiki_maintenance_tools


def _post_upsert_hooks(title: str, category: str, mode: str, raw_filename: str) -> None:
    """Keep MOCs, master dashboard, and _LOG.md synchronized after each upsert."""
    try:
        wiki_maintenance_tools.sync_wiki_indexes(WIKI_DIR)
        wiki_maintenance_tools.append_wiki_log(
            action="ingest",
            title=title,
            category=category,
            details=f"mode={mode}, raw={raw_filename}",
            wiki_dir=WIKI_DIR,
        )
    except Exception:
        pass

NOTES_DIR = os.environ.get("NOTES_DIR", r"C:\local wiki" if os.path.exists(r"C:\local wiki") else os.path.join(BASE_DIR, "notes"))
RAW_DIR = os.path.join(NOTES_DIR, ".raw")
WIKI_DIR = NOTES_DIR

CANONICAL_CATEGORIES = [
    "내신",
    "수행평가",
    "학생자치",
    "프로젝트",
    "인사이트"
]

CATEGORY_MAP = {
    "내신": ["내신", "지필평가", "중간고사", "기말고사", "시험", "기출", "족보", "한국사", "한국사2", "통합사회", "대입", "입시", "수능", "모의고사", "정기시험", "영어", "수학", "공통수학"],
    "수행평가": ["수행평가", "세특", "탐구보고서", "보고서", "발표", "계획서", "소논문", "탐구"],
    "학생자치": ["학생자치", "학생회", "서전고", "대의원회", "회의록", "회칙", "헌정", "공약", "예산", "학교회계", "학사일정", "교육과정", "동아리", "참여예산제", "조사"],
    "프로젝트": ["프로젝트", "틈", "teum", "dify", "rag", "llm", "ai", "인공지능", "개발", "코딩", "파이썬", "아키텍처", "아두이노", "게임", "기획서", "스마트팜", "양자", "클라우드", "서버", "하드웨어", "알고리즘"],
    "인사이트": ["인사이트", "언어학", "건축", "독서", "도마뱀", "에세이", "심리", "철학", "과학", "교양", "유튜브", "리포트", "자연", "환경"]
}

class HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.result = []
        self.title = ""
        self._in_title = False
        self._ignore = False

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'noscript', 'header', 'footer', 'nav', 'aside'):
            self._ignore = True
        elif tag == 'title':
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'noscript', 'header', 'footer', 'nav', 'aside'):
            self._ignore = False
        elif tag == 'title':
            self._in_title = False
        elif tag in ('p', 'br', 'h1', 'h2', 'h3', 'h4', 'div', 'li'):
            self.result.append('\n')

    def handle_data(self, data):
        if self._in_title:
            self.title += data.strip()
        elif not self._ignore:
            text = data.strip()
            if text:
                self.result.append(text + " ")

def fetch_url_content(url: str) -> tuple[str, str]:
    """
    Zero-dependency built-in web page parser.
    Extracts webpage title and clean readable text.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        charset = resp.headers.get_content_charset() or 'utf-8'
        html = resp.read().decode(charset, errors='ignore')
        
    parser = HTMLTextExtractor()
    parser.feed(html)
    clean_text = "".join(parser.result)
    clean_text = re.sub(r'\n\s*\n', '\n\n', clean_text).strip()
    
    clean_title = parser.title.strip() if parser.title else "웹_자료"
    # Clean title noise (e.g. " - 나무위키", " - 위키백과", " | 블로그")
    clean_title = re.sub(r'\s*[-|–—]\s*(나무위키|위키백과|Wikipedia|네이버.*|티스토리.*|velog.*|브런치.*)$', '', clean_title).strip()
    
    return clean_title, clean_text[:12000]

def normalize_category(cat: str = None, text: str = "", tags: list = None) -> str:
    tags = tags or []
    if cat:
        c_clean = cat.strip()
        if c_clean in CANONICAL_CATEGORIES:
            return c_clean
        c_lower = c_clean.lower()
        for canonical, kws in CATEGORY_MAP.items():
            if c_lower in canonical.lower() or any(kw in c_lower for kw in kws):
                return canonical
                
    combined = (text + " " + " ".join(tags)).lower()
    priority_categories = [
        "내신",
        "수행평가",
        "학생자치",
        "프로젝트",
        "인사이트"
    ]
    for canonical in priority_categories:
        keywords = CATEGORY_MAP.get(canonical, [])
        for kw in keywords:
            if kw in combined:
                return canonical
    return "인사이트"

def sanitize_filename(name: str) -> str:
    clean = re.sub(r'[\\/*?:"<>|]', "", name).strip()
    return clean.replace(" ", "_")[:60]

def strip_concept_suffix(title: str) -> str:
    """양자_컴퓨팅_기초_-_얽힘_현상 -> 양자_컴퓨팅_기초"""
    clean = re.sub(r'\s*[-_]\s*(얽힘|큐비트|연산|원리|개념|심화|추가|기초|정리|요약).*$', '', title).strip()
    return clean if clean else title

def call_llm_synthesis(title: str, new_content: str, existing_content: str = "", summary: str = "", tags: list = None) -> str:
    """
    Karpathy LLM Wiki Compiler:
    Synthesizes and refactors knowledge into a unified, Wikipedia-grade Obsidian markdown document with inline backlinks.
    """
    tags = tags or []
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    prompt = f"""[작업]: 지식 위키 문서 정제 및 정리 (Strict Faithfulness & Zero-Extrapolation)

주제(제목): {title}
태그: {', '.join(tags)}

---
[기존 위키 마스터 문서 내용]:
{existing_content if existing_content else "(기존 문서 없음 - 신규 생성)"}

---
[새로 추가/보강할 사용자 지식 원본]:
{new_content}

---
[엄격한 행동 지침 - 과대해석 및 살 붙이기 절대 금지]:
1. [원문 충실성 (Strict Grounding)]: 사용자가 제공한 원본에 없는 기술적 원리, 장단점, 역사, 배경지식을 절대로 상상하여 지어내지(Extrapolate) 마세요.
2. [사족 및 미사여구 박멸]: "본 기술은 미래의 혁신적인...", "향후 전망", 공허한 서론/결론, 뻔한 칭찬 등 AI 슬롭(AI Slop)을 일체 작성하지 마세요.
3. [분량 비례성]: 사용자의 메모가 짧다면 억지로 목차를 늘리지 마세요. 사용자가 직접 관찰하고 기록한 핵심 팩트만 단정하고 명료하게 정리하세요.
4. [문서 구조]:
   - 문서 상단에 `> [!ABSTRACT] 📌 핵심 요약` 옵시디언 Callout을 두고, 사용자 원문의 핵심만 1~2문장으로 담백하게 요약하세요.
   - 기존 문서가 있다면 중복을 정리하여 유기적으로 병합하되, 사용자의 고유한 의도와 기록을 100% 보존하세요.
5. [인라인 백링크]: 본문 속 핵심 개념이나 용어에 자연스럽게 `[[키워드]]` 형식의 위키링크를 2~5개 정도 포함하세요.
6. 오직 완성된 마크다운 본문만 출력하세요 (앞뒤 부연설명이나 코드블록 펜스 생략).
"""

    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "topP": 0.1
                }
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=40) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
                candidates = res_data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        text = parts[0].get("text", "").strip()
                        # Strip markdown fences if present
                        text = re.sub(r'^```(?:markdown)?\n', '', text)
                        text = re.sub(r'\n```$', '', text)
                        return text
        except Exception as e:
            print(f"[경고] Gemini 위키 합성 실패, 로컬 포맷터로 폴백: {e}", file=sys.stderr)

    # Fallback deterministic synthesis
    clean_sum = summary if summary else title
    fallback_body = f"""> [!ABSTRACT] 📌 개요 및 핵심 요약
> {clean_sum}

---

### 📖 상세 내용
{new_content}
"""
    if existing_content:
        fallback_body = f"""{existing_content}

---
> [!INFO] 🔄 추가 지식 보강
{new_content}
"""
    return fallback_body

def validate_merge_compatibility(new_title: str, new_content: str, target_note: dict, sim_score: float) -> tuple[bool, str]:
    target_title = target_note.get("title", "")
    target_path = target_note.get("path", "")
    target_base = os.path.splitext(os.path.basename(target_path))[0]
    
    # Exact title or base concept match
    if sanitize_filename(new_title).lower() == sanitize_filename(target_base).lower():
        return True, "exact_title_match"
        
    if strip_concept_suffix(new_title).lower() == sanitize_filename(target_base).lower():
        return True, "base_concept_match"
        
    type_keywords = {
        "report": ["보고서", "탐구", "소논문", "리포트", "report"],
        "exam": ["족보", "기출", "시험", "지필평가", "수행평가", "exam"],
        "timetable": ["시간표", "일정", "schedule", "timetable"],
        "secret": ["비밀번호", "인증", "백업 코드", "api key", "token", "2fa"],
        "plan": ["기획", "로드맵", "아이디어", "계획", "마스터플랜"]
    }
    
    def detect_type(text):
        t_lower = text.lower()
        for t_name, kws in type_keywords.items():
            if any(k in t_lower for k in kws):
                return t_name
        return "general"
        
    new_type = detect_type(new_title + " " + new_content[:200])
    target_type = detect_type(target_title + " " + target_note.get("summary", "") + " " + target_base)
    
    if new_type != "general" and target_type != "general" and new_type != target_type:
        return False, f"type_mismatch_{new_type}_vs_{target_type}"
        
    if len(new_content.strip()) < 20 and new_type == "general":
        return False, "short_note_isolation"
        
    version_patterns = [r'v\d+', r'\d+학기', r'\d+탄', r'\d+차', r'202[0-9]']
    for vp in version_patterns:
        m1 = re.search(vp, new_title, re.IGNORECASE)
        m2 = re.search(vp, target_base, re.IGNORECASE)
        if m1 and m2 and m1.group(0).lower() != m2.group(0).lower():
            return False, f"version_mismatch_{m1.group(0)}_vs_{m2.group(0)}"
            
    new_words = set(re.findall(r'[가-힣a-zA-Z0-9]{2,}', new_title.lower()))
    target_words = set(re.findall(r'[가-힣a-zA-Z0-9]{2,}', target_base.lower()))
    stopwords = {"기초", "개념", "정리", "원리", "노트", "문서", "추가", "내용", "관련", "학습"}
    meaningful_overlap = (new_words & target_words) - stopwords
    if not meaningful_overlap and sim_score < 0.80:
        return False, "no_core_entity_overlap"

    return True, "compatible"


def is_structured_markdown(text: str) -> bool:
    """
    본문이 이미 구조화된 마크다운 문서(헤더, 콜아웃, 목록, 코드, 표 등)인지 판별합니다.
    이미 완성된 문서는 30초 걸리는 외부 LLM 재합성을 완전히 생략합니다.
    """
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) < 50:
        return False
    has_headers = bool(re.search(r'(?m)^#{1,4}\s+', stripped))
    has_callouts = bool(re.search(r'>\s*\[!', stripped))
    has_bullets = bool(re.search(r'(?m)^[-*]\s+', stripped))
    has_code_or_table = "```" in stripped or "|---" in stripped or "| ---" in stripped
    return has_headers or (has_callouts and has_bullets) or (has_bullets and has_code_or_table)


def strip_nested_frontmatter_and_h1(text: str) -> str:
    """
    AI 에이전트가 content 내부에 YAML frontmatter나 최상단 # 제목, 하단 컴파일 푸터를
    중복 포함해 넘겼을 때 이를 깔끔하게 제거합니다.
    """
    cleaned = text.strip()
    cleaned = re.sub(r'^---\r?\n.*?\r?\n---\r?\n*', '', cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r'^#\s+[^\n]+\n*', '', cleaned).strip()
    cleaned = re.sub(r'\n*---\r?\n\*(?:최종 지식 컴파일|지식 등록):[^*]+by LLM Wiki Engine\*\s*$', '', cleaned).strip()
    return cleaned


def is_full_document_replacement(new_content: str, existing_content: str) -> bool:
    """
    새로 들어온 content가 단문 추가 메모가 아니라, 완성된 전체 마스터 문서(리비전/개정판)인지 판별합니다.
    - 완성된 마크다운 구조를 갖추고 있으면서:
      1) 이미 `> [!ABSTRACT]` 요약 콜아웃이나 자체 YAML frontmatter를 포함하고 있거나,
      2) H2(`## `) 대단원 헤더가 2개 이상이면서 기존 문서의 주요 H2 헤더와 겹치거나,
      3) 새 본문 길이가 충분히 길고(800자 이상) 구조화된 전체 문서 형태일 때 True 반환.
    """
    if not is_structured_markdown(new_content):
        return False
    stripped = new_content.strip()
    if re.match(r'^---\r?\n.*?\r?\n---\r?\n', stripped, flags=re.DOTALL):
        return True
    if "> [!ABSTRACT]" in stripped:
        return True
    new_h2s = set(re.findall(r'(?m)^##\s+([^\n]+)', stripped))
    old_h2s = set(re.findall(r'(?m)^##\s+([^\n]+)', existing_content))
    if len(new_h2s) >= 2 and (new_h2s & old_h2s or len(stripped) >= 800):
        return True
    return False


def upsert_knowledge(title: str, content: str, summary: str = "", tags: list = None, category: str = None, force_new: bool = False, overwrite: bool = None, source_url: str = "", smart_synthesis: bool = False):
    tags = tags or []
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    timestamp_prefix = now.strftime("%Y%m%d_%H%M%S")
    clean_title = sanitize_filename(title)
    
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(WIKI_DIR, exist_ok=True)
    
    # 1. Save immutable raw input to raw/ (이전 기록은 raw/에 100% 영구 보존됨)
    raw_filename = f"{timestamp_prefix}_{clean_title}.md"
    raw_path = os.path.join(RAW_DIR, raw_filename)
    url_meta = f"- **Source URL:** {source_url}\n" if source_url else ""
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(f"# RAW: {title}\n\n- **Date:** {date_str} {time_str}\n- **Tags:** {', '.join(tags)}\n{url_meta}\n{content}\n")
        
    # 2. Stage 1: Fast In-Memory Candidate Match (0.0001s)
    best_match = None
    highest_sim = 0.0
    base_concept_title = strip_concept_suffix(clean_title)

    if not force_new:
        # 인메모리 청크 메타데이터에서 고유 문서 목록 수집 (디스크 풀스캔 완전 제거)
        _, chunk_metas = rag_engine.get_cached_chunk_matrix()
        doc_dict = {}
        if chunk_metas:
            for c in chunk_metas:
                fpath = c["filepath"]
                if fpath not in doc_dict:
                    doc_dict[fpath] = {
                        "path": fpath,
                        "title": c.get("title", ""),
                        "summary": c.get("summary", ""),
                        "tags": c.get("tags", [])
                    }
        else:
            for n in rag_engine.scan_all_notes():
                doc_dict[n["path"]] = n

        clean_lower = clean_title.lower()
        base_lower = base_concept_title.lower()

        # 1차: 파일명 및 제목 완전 일치 우선 검사
        for fpath, n in doc_dict.items():
            n_base = os.path.splitext(os.path.basename(fpath))[0].lower()
            t_lower = n.get("title", "").lower()
            if clean_lower == n_base or base_lower == n_base or clean_lower == t_lower:
                best_match = n
                highest_sim = 0.99
                break

        # 2차: 제목이 정확히 일치하지 않을 때, 인메모리 벡터 검색으로 유사도 0.70+ 마스터 후보 발굴
        if not best_match:
            try:
                search_cands = rag_engine.retrieve_similar_notes(clean_title + " " + content[:200], top_k=3)
                for cand in search_cands:
                    sim = cand.get("similarity", 0.0)
                    cand_path = cand.get("filepath", "")
                    # _sub 하위 문서는 마스터 병합 대상에서 제외 (마스터 문서에만 병합)
                    if "_sub" in cand_path.replace("\\", "/").split("/"):
                        continue
                    if sim >= 0.70:
                        cand_meta = doc_dict.get(cand_path) or {
                            "path": cand_path,
                            "title": cand.get("title", ""),
                            "summary": cand.get("summary", ""),
                            "tags": cand.get("tags", [])
                        }
                        best_match = cand_meta
                        highest_sim = sim
                        break
            except Exception as e:
                pass

    # 3. Stage 2: Strict Rule & Semantic Compatibility Check
    can_merge = False
    reject_reason = "none"
    if best_match and highest_sim >= 0.70 and not force_new:
        can_merge, reject_reason = validate_merge_compatibility(title, content, best_match, highest_sim)

    # 4. 구조화된 마크다운 여부 판별 (30초 LLM 호출 생략 레버리지)
    is_structured = is_structured_markdown(content)

    # 5. Merge, Replace(Overwrite), or Create
    if can_merge:
        target_path = best_match["path"]
        existing_text = ""
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                existing_text = f.read()
        except Exception:
            pass
            
        # Strip old YAML frontmatter and old compile footer
        stripped_existing = strip_nested_frontmatter_and_h1(existing_text)
        
        # 기존 태그 보존 병합 (새 태그가 비어있거나 추가된 경우 기존 태그 유실 방지)
        existing_tags = best_match.get("tags", []) or []
        merged_tags = list(dict.fromkeys(tags + [t for t in existing_tags if t not in tags])) if tags else existing_tags

        # 덮어쓰기(교체) 여부 결정: 명시적 overwrite 지정 우선, 미지정(None) 시 완성본 문서 자동 감지
        should_overwrite = overwrite if overwrite is not None else is_full_document_replacement(content, stripped_existing)
        
        if should_overwrite:
            # 🔄 전체 마스터 문서 최신 리비전 교체 (구버전 중복 이어붙이기 원천 차단!)
            clean_body = strip_nested_frontmatter_and_h1(content)
            if summary and "> [!ABSTRACT]" not in clean_body:
                clean_body = f"> [!ABSTRACT] 📌 핵심 요약\n> {summary}\n\n---\n\n{clean_body}"
            
            # 기존 문서 하단에 있던 `## 📎 연계 하위 문서` 섹션이 새 본문에 누락되었다면 자동 보존
            sub_notes_match = re.search(r'(\n---\n+## 📎 연계 하위 문서.*$)', stripped_existing, flags=re.DOTALL)
            if sub_notes_match and "## 📎 연계 하위 문서" not in clean_body:
                clean_body = clean_body + "\n" + sub_notes_match.group(1).strip()
                
            synthesized_body = clean_body
            action_mode = "replaced"
        elif not is_structured and smart_synthesis:
            # 원시 텍스트이면서 명시적 LLM 합성 요청 시에만 실행
            synthesized_body = call_llm_synthesis(
                title=best_match["title"],
                new_content=content,
                existing_content=stripped_existing,
                summary=summary or best_match.get("summary", ""),
                tags=merged_tags
            )
            synthesized_body = strip_nested_frontmatter_and_h1(synthesized_body)
            action_mode = "merged"
        else:
            # ⚡ 단문/조각 메모 추가 시에만 하단 섹션으로 병합
            clean_content = strip_nested_frontmatter_and_h1(content)
            synthesized_body = f"{stripped_existing}\n\n---\n\n### 🔄 추가 지식 보강 ({date_str} {time_str})\n\n{clean_content}"
            action_mode = "merged"

        final_file_content = f"""---
title: "{best_match['title']}"
updated: {date_str} {time_str}
category: {os.path.basename(os.path.dirname(target_path))}
tags: [{', '.join([f'"{t}"' for t in merged_tags])}]
last_raw_source: "{raw_filename}"
---

# {best_match['title']}

{synthesized_body}

---
*최종 지식 컴파일: {date_str} {time_str} by LLM Wiki Engine*
"""
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(final_file_content)
            
        # ⚡ 0.3초 단일 파일 초고속 증분 색인
        rag_engine.sync_single_note(target_path)
        final_cat = os.path.basename(os.path.dirname(target_path))
        _post_upsert_hooks(best_match["title"], final_cat, action_mode, raw_filename)
        
        return {
            "status": "success",
            "mode": action_mode,
            "title": best_match["title"],
            "category": final_cat,
            "path": target_path,
            "similarity": round(highest_sim, 3),
            "raw_path": raw_path
        }
    else:
        final_category = normalize_category(category, title + " " + content, tags)
        target_dir = os.path.join(WIKI_DIR, final_category)
        os.makedirs(target_dir, exist_ok=True)
        
        wiki_filename = f"{clean_title}.md"
        target_path = os.path.join(target_dir, wiki_filename)
        
        if not is_structured and smart_synthesis:
            # 원시 텍스트이면서 명시적 LLM 합성 요청 시에만 실행
            synthesized_body = call_llm_synthesis(
                title=title,
                new_content=content,
                existing_content="",
                summary=summary,
                tags=tags
            )
            synthesized_body = strip_nested_frontmatter_and_h1(synthesized_body)
        else:
            # ⚡ 0.001초 직접 조립: 내부 중복 YAML frontmatter 및 최상단 # 제목 깔끔히 제거
            clean_body = strip_nested_frontmatter_and_h1(content)
            # 요약 콜아웃이 없고 요약문이 제공된 경우 자동 삽입
            if summary and "> [!ABSTRACT]" not in clean_body:
                clean_body = f"> [!ABSTRACT] 📌 핵심 요약\n> {summary}\n\n---\n\n{clean_body}"
            synthesized_body = clean_body

        final_file_content = f"""---
title: "{title}"
created: {date_str} {time_str}
category: {final_category}
tags: [{', '.join([f'"{t}"' for t in tags])}]
raw_source: "{raw_filename}"
---

# {title}

{synthesized_body}

---
*지식 등록: {date_str} {time_str} by LLM Wiki Engine*
"""
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(final_file_content)
            
        # ⚡ 0.3초 단일 파일 초고속 증분 색인
        rag_engine.sync_single_note(target_path)
        _post_upsert_hooks(title, final_category, "created", raw_filename)
        
        return {
            "status": "success",
            "mode": "created",
            "title": title,
            "category": final_category,
            "path": target_path,
            "raw_path": raw_path,
            "merge_rejected_reason": reject_reason if best_match else "no_match"
        }

def consolidate_wiki_fragments():
    print("[정리] 위키 파편화 문서 점검 및 마스터 통합 시작...")
    inbox_dir = os.path.join(WIKI_DIR, "00_Inbox")
    if not os.path.exists(inbox_dir):
        print("00_Inbox 디렉토리가 없습니다.")
        return
        
    for fname in os.listdir(inbox_dir):
        if not fname.endswith(".md"):
            continue
        if "2FA" in fname or "비밀번호" in fname:
            continue
            
        inbox_path = os.path.join(inbox_dir, fname)
        with open(inbox_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        title = fname[:-3]
        base_title = strip_concept_suffix(title)
        
        print(f"-> 파편 문서 발견: {fname} (목표 마스터: {base_title})")
        res = upsert_knowledge(
            title=base_title,
            content=content,
            summary=f"{base_title} 통합 정리",
            tags=["통합", "위키"],
            force_new=False
        )
        if res.get("mode") == "merged":
            os.remove(inbox_path)
            print(f"   [통합 완료 및 Inbox 파편 삭제]: {fname} ➔ {res['path']}")
            
    rag_engine.sync_note_embeddings()
    print("[완료] 위키 파편화 정리 및 색인 동기화 완료!")

def main():
    parser = argparse.ArgumentParser(description="LLM Wiki Smart Upsert & Compiler Engine")
    parser.add_argument("--title", "--name", dest="title", default=None, help="Knowledge concept title")
    parser.add_argument("--content", "--body", "--text", dest="content", default="", help="Detailed knowledge body")
    parser.add_argument("--url", "--link", dest="url", default=None, help="Web URL to fetch and auto-parse into wiki")
    parser.add_argument("--file", "-f", dest="file_path", default=None, help="Path to file to read content from")
    parser.add_argument("--summary", "--desc", dest="summary", default="", help="Short summary overview")
    parser.add_argument("--tags", "--tag", dest="tags", default="", help="Comma-separated tags")
    parser.add_argument("--category", "--cat", dest="category", default=None, help="Target category")
    parser.add_argument("--force_new", "--new", dest="force_new", action="store_true", help="Force create a new document without merging")
    parser.add_argument("--consolidate", "--cleanup", dest="cleanup", action="store_true", help="Consolidate 00_Inbox fragments")
    
    args, unknown = parser.parse_known_args()
    
    if args.cleanup:
        consolidate_wiki_fragments()
        return
        
    source_url = args.url or ""
    title = args.title
    content = args.content
    
    if args.url:
        try:
            print(f"[웹 파싱] URL 정보 수집 중: {args.url} ...")
            web_title, web_text = fetch_url_content(args.url)
            if not title:
                title = web_title
            content = f"출처 URL: {args.url}\n\n" + web_text if not content else content + "\n\n" + web_text
        except Exception as e:
            print(f"[경고] 웹 URL 파싱 실패: {e}", file=sys.stderr)
            if not content:
                content = f"URL 참조: {args.url} (수집 실패: {e})"
                
    if args.file_path and os.path.exists(args.file_path):
        try:
            with open(args.file_path, "r", encoding="utf-8", errors="ignore") as fp:
                file_text = fp.read().strip()
                if file_text:
                    content = file_text if not content else content + "\n\n" + file_text
        except Exception:
            if not content:
                content = f"파일 참조: {args.file_path}"
                
    if not title:
        parser.print_help()
        return

    if not content:
        content = f"지식 문서: {title}"

    tag_list = [t.strip() for t in args.tags.split(",") if t.strip()]
    
    res = upsert_knowledge(
        title=title,
        content=content,
        summary=args.summary,
        tags=tag_list,
        category=args.category,
        force_new=args.force_new,
        source_url=source_url
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
