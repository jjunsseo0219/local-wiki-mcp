# 📚 Local Wiki MCP (Obsidian Hybrid RAG + Interactive Explorer)

로컬 Obsidian 마크다운 볼트(`NOTES_DIR`)를 AI 에이전트(Antigravity, Claude Desktop, Cursor 등)에 연결해 주는 **MCP(Model Context Protocol) 서버 + 인터랙티브 웹뷰 UI**입니다.

- **100% 로컬 임베딩 & 하이브리드 검색**: `EmbeddingGemma 2`(`google/embeddinggemma-2`) + BM25 키워드 + **RRF(Reciprocal Rank Fusion)** 결합 검색 (API 비용 0원, 외부 데이터 유출 없음)
- **위키링크 그래프 탐색**: `[[위키링크]]` 및 1-hop 역링크 탐색(`explore_wiki_graph`)
- **스마트 노트 컴파일 & 병합**: `upsert_wiki_note`로 새 노트 생성 / 기존 문서 스마트 병합 / 전면 교체(구버전 정리) + Git 저장소 자동 커밋/푸시
- **인터랙티브 Local Wiki Explorer UI (`open_wiki_explorer`)**:
  - 슬림 상단 바 + 반응형 사이드 패널(읽기 모드 시 상단 자동 숨김)
  - **`Ctrl+F` 문서 내 실시간 키워드 검색 & 하이라이트 이동**
  - 클릭 가능한 `[[위키링크]]`·역링크·AI 컨텍스트 첨부

---

## 🚀 1분 설치 가이드 (Quick Start)

### 1. 저장소 클론 및 Python 가상환경 설치
```bash
git clone https://github.com/jjunsseo0219/local-wiki-mcp.git
cd local-wiki-mcp

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

> 💡 `wiki_app/dist/wiki_app.html`이 이미 빌드되어 포함되어 있으므로, UI 코드를 직접 수정하지 않는 이상 Node.js(`npm`)를 설치하지 않아도 바로 동작합니다.

---

### 2. AI 클라이언트 MCP 설정 (`mcp_config.json` / `claude_desktop_config.json`)

`mcp_config.example.json`을 참고해 사용 중인 AI 도구의 MCP 설정 파일에 아래 항목을 추가하세요.  
`NOTES_DIR`에는 본인의 **Obsidian 볼트 폴더 경로**를 넣으면 됩니다. (미설정 시 프로젝트 내 `./notes` 폴더를 사용합니다.)

#### Windows 예시
```json
{
  "mcpServers": {
    "local-wiki": {
      "command": "C:\\path\\to\\local-wiki-mcp\\.venv\\Scripts\\python.exe",
      "args": [
        "C:\\path\\to\\local-wiki-mcp\\mcp_server.py"
      ],
      "env": {
        "NOTES_DIR": "C:\\path\\to\\your\\obsidian-vault",
        "LOCAL_EMBEDDING_MODEL": "google/embeddinggemma-2",
        "EMBEDDING_DEVICE": "cpu"
      }
    }
  }
}
```

#### macOS / Linux 예시
```json
{
  "mcpServers": {
    "local-wiki": {
      "command": "/path/to/local-wiki-mcp/.venv/bin/python",
      "args": [
        "/path/to/local-wiki-mcp/mcp_server.py"
      ],
      "env": {
        "NOTES_DIR": "/path/to/your/obsidian-vault",
        "LOCAL_EMBEDDING_MODEL": "google/embeddinggemma-2",
        "EMBEDDING_DEVICE": "cpu"
      }
    }
  }
}
```

> 💡 **선택 옵션**: `google/embeddinggemma-2` 대신 Gemini API 임베딩을 쓰고 싶다면 환경 변수에 `"USE_GEMINI_EMBEDDING": "1"`과 `"GEMINI_API_KEY": "..."`를 추가하세요.

---

## 🛠️ 제공되는 MCP 도구 목록

| 도구 이름 | 역할 |
| :--- | :--- |
| **`search_wiki`** | 시맨틱 임베딩 + 키워드 + RRF 하이브리드 검색 |
| **`explore_wiki_graph`** | 특정 노트의 `[[위키링크]]` 및 1-hop 역링크 그래프 탐색 |
| **`read_wiki_note`** | 노트 전문 및 메타데이터 읽기 |
| **`upsert_wiki_note`** | 위키 노트 생성 / 스마트 병합 / 전면 교체 + Git 자동 백업 |
| **`sync_wiki_embeddings`** | 수정/추가된 노트만 증분 임베딩 색인 (`mtime` 기반 캐시) |
| **`open_wiki_explorer`** | 사이드 패널용 인터랙티브 Local Wiki Explorer UI 열기 (`Ctrl+F` 본문 검색 지원) |

---

## 🧩 UI 커스터마이징 (선택)

`wiki_app/`의 UI(`src/template.html`, `src/app.ts`)를 수정해 다시 빌드하려면:
```bash
cd wiki_app
npm install
npm run build
```

---

## 📂 주요 파일 구성
- `mcp_server.py`: MCP 서버 엔트리포인트 및 도구/UI 리소스 정의
- `rag_engine.py`: 마크다운/PDF 청킹, BM25+벡터 RRF 하이브리드 검색, SQLite/NumPy 캐시
- `embedder.py`: 로컬 임베딩 모델 로더 (`EmbeddingGemma 2` 기본, Gemini Fallback)
- `knowledge_upsert.py`: 노트 생성·스마트 병합·프론트매터 정규화 엔진
- `wiki_maintenance_tools.py`: `_INDEX.md` / `_LOG.md` 갱신 및 고아 노트·링크 린트
- `wiki_app/`: MCP App 단일 번들 웹뷰 UI (`dist/wiki_app.html` 포함)
