import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from '@modelcontextprotocol/ext-apps';

interface NoteSummary {
  title: string;
  path: string;
  category: string;
  tags: string[];
  summary: string;
  mtime: number;
  mtime_str?: string;
  similarity?: number;
  rrf_score?: number;
  matched_section?: string;
  matched_chunk?: string;
}

interface BacklinkItem {
  title: string;
  path: string;
}

interface NoteDetail {
  title: string;
  path: string;
  category: string;
  tags: string[];
  mtime_str?: string;
  content: string;
  wikilinks?: string[];
  backlinks?: BacklinkItem[];
  error?: string;
}

interface SyncStatus {
  indexed_files?: number;
  indexed_chunks?: number;
  total_markdown?: number;
  unsynced_hint?: number;
  last_maintenance?: string;
  sync_result?: {
    status?: string;
    synced_count?: number;
    deleted_count?: number;
    total_files?: number;
  };
}

interface BrowsePayload {
  mode?: 'browse' | 'search';
  query?: string;
  active_category?: string;
  total_notes?: number;
  category_counts?: Record<string, number>;
  notes?: NoteSummary[];
  selected_note?: NoteDetail | null;
}

const ORDERED_CATEGORIES = ['전체', '내신', '수행평가', '학생자치', '프로젝트', '인사이트', '기타'];

const state = {
  mode: 'browse' as 'browse' | 'search',
  query: '',
  filterText: '',
  activeCategory: '전체',
  totalNotes: 0,
  categoryCounts: {} as Record<string, number>,
  notes: [] as NoteSummary[],
  searchResults: [] as NoteSummary[],
  selectedNote: null as NoteDetail | null,
  attachedPath: null as string | null,
  canMessage: false,
  canUpdateContext: false,
  receivedInitialToolResult: false,
  isSearching: false,
  isSyncing: false,
  topbarCollapsed: false,
  findOpen: false,
  findHits: [] as HTMLElement[],
  findIndex: -1,
};

const el = {
  appShell: document.getElementById('app-shell') as HTMLDivElement,
  totalBadge: document.getElementById('total-badge') as HTMLSpanElement,
  modeBadge: document.getElementById('mode-badge') as HTMLSpanElement,
  refreshBtn: document.getElementById('refresh-btn') as HTMLButtonElement,
  syncBtn: document.getElementById('sync-btn') as HTMLButtonElement,
  searchInput: document.getElementById('search-input') as HTMLInputElement,
  searchClear: document.getElementById('search-clear') as HTMLButtonElement,
  aiSearchBtn: document.getElementById('ai-search-btn') as HTMLButtonElement,
  categories: document.getElementById('categories') as HTMLDivElement,
  mainGrid: document.getElementById('main-grid') as HTMLElement,
  listSummary: document.getElementById('list-summary') as HTMLSpanElement,
  viewSurfaceLabel: document.getElementById('view-surface-label') as HTMLSpanElement,
  noteList: document.getElementById('note-list') as HTMLDivElement,
  readerEmpty: document.getElementById('reader-empty') as HTMLDivElement,
  readerActive: document.getElementById('reader-active') as HTMLDivElement,
  backBtn: document.getElementById('back-btn') as HTMLButtonElement,
  readerTitle: document.getElementById('reader-title') as HTMLDivElement,
  readerMeta: document.getElementById('reader-meta') as HTMLDivElement,
  readerBody: document.getElementById('reader-body') as HTMLDivElement,
  findToggleBtn: document.getElementById('find-toggle-btn') as HTMLButtonElement,
  toggleTopbarBtn: document.getElementById('toggle-topbar-btn') as HTMLButtonElement,
  findBar: document.getElementById('find-bar') as HTMLDivElement,
  findInput: document.getElementById('find-input') as HTMLInputElement,
  findCount: document.getElementById('find-count') as HTMLSpanElement,
  findPrevBtn: document.getElementById('find-prev-btn') as HTMLButtonElement,
  findNextBtn: document.getElementById('find-next-btn') as HTMLButtonElement,
  findCloseBtn: document.getElementById('find-close-btn') as HTMLButtonElement,
  ctxBtn: document.getElementById('ctx-btn') as HTMLButtonElement,
  sparBtn: document.getElementById('spar-btn') as HTMLButtonElement,
  askBtn: document.getElementById('ask-btn') as HTMLButtonElement,
  copyLinkBtn: document.getElementById('copy-link-btn') as HTMLButtonElement,
  syncStatusText: document.getElementById('sync-status-text') as HTMLSpanElement,
  lastBackupText: document.getElementById('last-backup-text') as HTMLSpanElement,
  toast: document.getElementById('toast') as HTMLDivElement,
};

let toastTimer: number | undefined;
function showToast(message: string) {
  el.toast.textContent = message;
  el.toast.classList.add('show');
  if (toastTimer) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el.toast.classList.remove('show'), 2600);
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function stripFrontmatter(md: string): string {
  return md.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '');
}

function formatInline(escapedText: string): string {
  const inlineCodes: string[] = [];
  let text = escapedText.replace(/`([^`\n]+)`/g, (_m, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `\u0000IC${idx}\u0000`;
  });

  // Obsidian Wikilinks: [[target|alias]] or [[target]] (supports [tag] brackets inside note titles)
  text = text.replace(/\[\[((?:[^|\]]|\](?!\]))+)(?:\|((?:[^\]]|\](?!\]))+))?\]\]/g, (_m, target, alias) => {
    const cleanTarget = target.trim();
    const label = (alias || cleanTarget).trim();
    return `<button class="wikilink-btn" type="button" data-wikilink="${cleanTarget}">${label}</button>`;
  });

  // Safe HTTP(S) Markdown links
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" data-external-url="$2">$1</a>');

  // Bold & Italic
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/__([^_]+)__/g, '<strong>$1</strong>');
  text = text.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');

  return text.replace(/\u0000IC(\d+)\u0000/g, (_m, i) => inlineCodes[Number(i)] ?? '');
}

function renderMarkdown(rawMd: string): string {
  const cleanMd = stripFrontmatter(rawMd || '');
  const codeBlocks: string[] = [];

  const withPlaceholders = cleanMd.replace(/```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g, (_m, lang, code) => {
    const idx = codeBlocks.length;
    const safeLang = lang ? ` class="lang-${escapeHtml(lang)}"` : '';
    codeBlocks.push(`<pre><code${safeLang}>${escapeHtml(code.replace(/\n$/, ''))}</code></pre>`);
    return `\n\u0000CB${idx}\u0000\n`;
  });

  const lines = withPlaceholders.split(/\r?\n/);
  const out: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    const cbMatch = trimmed.match(/^\u0000CB(\d+)\u0000$/);
    if (cbMatch) {
      out.push(codeBlocks[Number(cbMatch[1])] || '');
      i++;
      continue;
    }

    if (/^([-*_]){3,}$/.test(trimmed)) {
      out.push('<hr />');
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${formatInline(escapeHtml(headingMatch[2]))}</h${level}>`);
      i++;
      continue;
    }

    // Callout or Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      const first = quoteLines[0] || '';
      const calloutMatch = first.match(/^\[!([A-Za-z]+)\]\s*(.*)$/);
      if (calloutMatch) {
        const kind = calloutMatch[1].toUpperCase();
        const title = calloutMatch[2] || kind;
        let cls = 'callout';
        if (['WARNING', 'CAUTION'].includes(kind)) cls += ' callout-warn';
        else if (['DANGER', 'ERROR', 'BUG'].includes(kind)) cls += ' callout-danger';
        else if (['TIP', 'SUCCESS', 'DONE'].includes(kind)) cls += ' callout-success';
        const bodyHtml = quoteLines
          .slice(1)
          .map((ql) => (ql.trim() ? `<p>${formatInline(escapeHtml(ql))}</p>` : ''))
          .join('');
        out.push(`<div class="${cls}"><div class="callout-title">${escapeHtml(kind)}: ${formatInline(escapeHtml(title))}</div>${bodyHtml}</div>`);
      } else {
        const inner = quoteLines.map((ql) => formatInline(escapeHtml(ql))).join('<br />');
        out.push(`<blockquote>${inner}</blockquote>`);
      }
      continue;
    }

    // Markdown table
    if (trimmed.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => formatInline(escapeHtml(c.trim())));
      const headers = parseRow(lines[i]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        rows.push(parseRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`;
      const tbody = `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
      out.push(`<table>${thead}${tbody}</table>`);
      continue;
    }

    // Lists
    if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
      const isOrdered = /^\s*\d+\.\s+/.test(line);
      const tag = isOrdered ? 'ol' : 'ul';
      const items: string[] = [];
      while (i < lines.length && (/^\s*[-*+]\s+/.test(lines[i]) || /^\s*\d+\.\s+/.test(lines[i]))) {
        let itemText = lines[i].replace(/^\s*(?:[-*+]|\d+\.)\s+/, '');
        itemText = itemText.replace(/^\[([ xX])\]\s+/, (_m, chk) => (chk.trim() ? '☑ ' : '☐ '));
        items.push(`<li>${formatInline(escapeHtml(itemText))}</li>`);
        i++;
      }
      out.push(`<${tag}>${items.join('')}</${tag}>`);
      continue;
    }

    // Paragraph
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^#{1,6}\s+/.test(lines[i]) &&
      !lines[i].trim().startsWith('>') &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^\u0000CB\d+\u0000$/.test(lines[i].trim())
    ) {
      paraLines.push(formatInline(escapeHtml(lines[i])));
      i++;
    }
    out.push(`<p>${paraLines.join('<br />')}</p>`);
  }

  return out.join('\n');
}

function getVisibleNotes(): NoteSummary[] {
  if (state.mode === 'search') {
    return state.searchResults;
  }
  const q = state.filterText.trim().toLowerCase();
  return state.notes.filter((n) => {
    if (state.activeCategory !== '전체' && n.category !== state.activeCategory) return false;
    if (!q) return true;
    const hay = `${n.title} ${n.category} ${(n.tags || []).join(' ')} ${n.summary || ''}`.toLowerCase();
    return hay.includes(q);
  });
}

function renderCategories() {
  const counts = state.categoryCounts || {};
  const available = ORDERED_CATEGORIES.filter((cat) => cat === '전체' || (counts[cat] ?? 0) > 0);
  for (const key of Object.keys(counts)) {
    if (!available.includes(key) && counts[key] > 0) available.push(key);
  }

  el.categories.innerHTML = '';
  for (const cat of available) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `cat-pill ${state.activeCategory === cat && state.mode === 'browse' ? 'active' : ''}`;
    const cnt = cat === '전체' ? state.totalNotes : counts[cat] || 0;
    btn.innerHTML = `<span>${escapeHtml(cat)}</span><span class="cat-count">${cnt}</span>`;
    btn.addEventListener('click', () => {
      state.mode = 'browse';
      state.activeCategory = cat;
      el.modeBadge.classList.add('hidden');
      renderCategories();
      renderNoteList();
    });
    el.categories.appendChild(btn);
  }
}

function renderNoteList() {
  const items = getVisibleNotes();
  el.totalBadge.textContent = `${state.totalNotes}개`;
  el.modeBadge.classList.toggle('hidden', state.mode !== 'search');

  if (state.isSearching) {
    el.listSummary.textContent = 'EmbeddingGemma 2 + RRF 검색 중...';
  } else if (state.mode === 'search') {
    el.listSummary.textContent = `'${state.query}' 검색 결과 ${items.length}건`;
  } else if (state.filterText.trim()) {
    el.listSummary.textContent = `필터 결과 ${items.length}건`;
  } else {
    el.listSummary.textContent = `${state.activeCategory} · ${items.length}개 표시`;
  }

  el.noteList.innerHTML = '';
  if (items.length === 0) {
    el.noteList.innerHTML = `<div class="empty-state" style="padding: 28px 12px;">
      <div style="font-weight: 600;">표시할 노트가 없습니다</div>
      <div style="font-size: 12px;">검색어나 카테고리를 바꿔보세요.</div>
    </div>`;
    return;
  }

  for (const note of items) {
    const card = document.createElement('button');
    card.type = 'button';
    const isSel = state.selectedNote?.path === note.path;
    card.className = `note-card ${isSel ? 'selected' : ''}`;

    const scoreBadge =
      typeof note.similarity === 'number'
        ? `<span class="badge accent">유사도 ${note.similarity.toFixed(2)}</span>`
        : '';
    const sectionText = note.matched_section ? ` · [${escapeHtml(note.matched_section)}]` : '';
    const snippet = note.matched_chunk || note.summary || '';
    const tagsHtml = (note.tags || [])
      .slice(0, 3)
      .map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`)
      .join('');

    card.innerHTML = `
      <div class="note-card-top">
        <span class="note-title">${escapeHtml(note.title)}</span>
        <span class="badge">${escapeHtml(note.category || '기타')}</span>
      </div>
      <div class="note-meta">
        ${scoreBadge}
        <span>${escapeHtml(note.mtime_str || '')}${sectionText}</span>
        ${tagsHtml}
      </div>
      ${snippet ? `<div class="note-snippet">${escapeHtml(snippet)}</div>` : ''}
    `;

    card.addEventListener('click', () => {
      void openNote(note.path);
    });
    el.noteList.appendChild(card);
  }
}

function updateActionCapabilitiesUI() {
  el.ctxBtn.classList.toggle('hidden', !state.canUpdateContext);
  el.sparBtn.classList.toggle('hidden', !state.canMessage);
  el.askBtn.classList.toggle('hidden', !state.canMessage);

  const isAttached = Boolean(state.selectedNote && state.attachedPath === state.selectedNote.path);
  el.ctxBtn.classList.toggle('active', isAttached);
  el.ctxBtn.textContent = isAttached ? '✅ 컨텍스트 첨부됨 (해제)' : '📎 컨텍스트 첨부';

  el.viewSurfaceLabel.textContent = state.canMessage ? '대화 연동 활성' : '전체 뷰 모드';
}

function clearFindHighlights() {
  const marks = el.readerBody.querySelectorAll('mark.find-hit');
  marks.forEach((mark) => {
    const parent = mark.parentNode;
    if (parent) {
      parent.replaceChild(document.createTextNode(mark.textContent || ''), mark);
    }
  });
  el.readerBody.normalize();
  state.findHits = [];
  state.findIndex = -1;
}

function jumpToFindHit(index: number) {
  const total = state.findHits.length;
  if (total === 0) {
    el.findCount.textContent = '0 / 0';
    return;
  }
  if (state.findIndex >= 0 && state.findHits[state.findIndex]) {
    state.findHits[state.findIndex].classList.remove('current');
  }
  const nextIdx = ((index % total) + total) % total;
  state.findIndex = nextIdx;
  const hit = state.findHits[nextIdx];
  hit.classList.add('current');
  el.findCount.textContent = `${nextIdx + 1} / ${total}`;
  hit.scrollIntoView({ block: 'center', behavior: 'smooth' });
}

function applyFindHighlights(query: string) {
  clearFindHighlights();
  const term = query;
  if (!term) {
    el.findCount.textContent = '0 / 0';
    return;
  }

  const lowerTerm = term.toLowerCase();
  const termLen = term.length;
  const walker = document.createTreeWalker(el.readerBody, NodeFilter.SHOW_TEXT);
  const textNodes: Text[] = [];
  let node: Node | null;
  while ((node = walker.nextNode())) {
    if (node.nodeValue && node.nodeValue.toLowerCase().includes(lowerTerm)) {
      textNodes.push(node as Text);
    }
  }

  const hits: HTMLElement[] = [];
  for (const textNode of textNodes) {
    const text = textNode.nodeValue || '';
    const lowerText = text.toLowerCase();
    const frag = document.createDocumentFragment();
    let lastIdx = 0;
    let matchIdx = lowerText.indexOf(lowerTerm, lastIdx);

    while (matchIdx !== -1) {
      if (matchIdx > lastIdx) {
        frag.appendChild(document.createTextNode(text.slice(lastIdx, matchIdx)));
      }
      const mark = document.createElement('mark');
      mark.className = 'find-hit';
      mark.textContent = text.slice(matchIdx, matchIdx + termLen);
      frag.appendChild(mark);
      hits.push(mark);
      lastIdx = matchIdx + termLen;
      matchIdx = lowerText.indexOf(lowerTerm, lastIdx);
    }

    if (lastIdx < text.length) {
      frag.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
    textNode.parentNode?.replaceChild(frag, textNode);
  }

  state.findHits = hits;
  if (hits.length > 0) {
    jumpToFindHit(0);
  } else {
    el.findCount.textContent = '0 / 0';
  }
}

function openFindBar() {
  if (!state.selectedNote) return;
  state.findOpen = true;
  el.findBar.classList.remove('hidden');
  el.findToggleBtn.classList.add('active');
  el.findInput.focus();
  el.findInput.select();
  if (el.findInput.value) {
    applyFindHighlights(el.findInput.value);
  }
}

function closeFindBar() {
  state.findOpen = false;
  el.findBar.classList.add('hidden');
  el.findToggleBtn.classList.remove('active');
  clearFindHighlights();
  el.findCount.textContent = '0 / 0';
}

function renderReader() {
  const note = state.selectedNote;
  if (!note) {
    el.readerEmpty.classList.remove('hidden');
    el.readerActive.classList.add('hidden');
    el.mainGrid.classList.remove('mobile-reader');
    el.appShell.classList.remove('reading-mode');
    closeFindBar();
    return;
  }

  el.readerEmpty.classList.add('hidden');
  el.readerActive.classList.remove('hidden');
  el.mainGrid.classList.add('mobile-reader');
  el.appShell.classList.add('reading-mode');

  el.readerTitle.textContent = note.title;
  const tagsHtml = (note.tags || []).map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join('');
  el.readerMeta.innerHTML = `
    <span class="badge accent">${escapeHtml(note.category || '기타')}</span>
    <span>${escapeHtml(note.mtime_str || '')}</span>
    ${tagsHtml}
  `;

  const backlinks = note.backlinks || [];
  const backlinksHtml =
    backlinks.length > 0
      ? `<hr /><h3>🔗 이 노트를 참조하는 문서 (역링크 ${backlinks.length})</h3><ul>${backlinks
          .map(
            (b) =>
              `<li><button class="wikilink-btn" type="button" data-backlink-path="${escapeHtml(b.path)}">${escapeHtml(b.title)}</button></li>`,
          )
          .join('')}</ul>`
      : '';

  el.readerBody.innerHTML = renderMarkdown(note.content || '') + backlinksHtml;
  el.readerBody.scrollTop = 0;

  // Bind wikilink clicks, backlinks & external links
  el.readerBody.querySelectorAll<HTMLButtonElement>('[data-backlink-path]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const fp = btn.getAttribute('data-backlink-path') || '';
      if (fp) void openNote(fp);
    });
  });

  el.readerBody.querySelectorAll<HTMLButtonElement>('[data-wikilink]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.getAttribute('data-wikilink') || '';
      void openByTitleOrSearch(target);
    });
  });

  el.readerBody.querySelectorAll<HTMLAnchorElement>('[data-external-url]').forEach((a) => {
    a.addEventListener('click', (ev) => {
      ev.preventDefault();
      const url = a.getAttribute('data-external-url');
      if (url) void app.openLink({ url });
    });
  });

  updateActionCapabilitiesUI();
  renderNoteList();
  if (state.findOpen && el.findInput.value) {
    applyFindHighlights(el.findInput.value);
  } else {
    clearFindHighlights();
    el.findCount.textContent = '0 / 0';
  }
}

function applySyncStatus(status: SyncStatus | undefined) {
  if (!status) return;
  const indexed = status.indexed_files ?? 0;
  const chunks = status.indexed_chunks ?? 0;
  const total = status.total_markdown ?? indexed;
  const unsynced = status.unsynced_hint ?? 0;

  let txt = `색인 ${indexed}/${total}개 (${chunks} 청크)`;
  if (unsynced > 0) {
    txt += ` · 미색인 ${unsynced}개 감지`;
  } else {
    txt += ' · 최신 상태';
  }
  el.syncStatusText.textContent = txt;
  el.lastBackupText.textContent = status.last_maintenance ? `최근 점검: ${status.last_maintenance}` : '';
}

function applyBrowsePayload(payload: BrowsePayload) {
  if (typeof payload.total_notes === 'number') state.totalNotes = payload.total_notes;
  if (payload.category_counts) state.categoryCounts = payload.category_counts;

  if (payload.mode === 'search') {
    state.mode = 'search';
    state.query = payload.query || '';
    state.searchResults = payload.notes || [];
    el.searchInput.value = state.query;
    el.searchClear.classList.toggle('visible', Boolean(state.query));
  } else {
    state.mode = 'browse';
    if (payload.active_category) state.activeCategory = payload.active_category;
    if (Array.isArray(payload.notes)) state.notes = payload.notes;
  }

  renderCategories();
  renderNoteList();

  if (payload.selected_note) {
    state.selectedNote = payload.selected_note;
    renderReader();
  }
}

const app = new App({ name: 'Local Wiki', version: '1.0.0' }, {});

async function openNote(filepath: string) {
  try {
    const result = await app.callServerTool({
      name: 'app_wiki_read_note',
      arguments: { filepath },
    });
    const detail = (result.structuredContent || {}) as unknown as NoteDetail;
    if (detail.error) {
      showToast(`열기 실패: ${detail.error}`);
      return;
    }
    state.selectedNote = detail;
    renderReader();
  } catch (err) {
    showToast(`노트 로드 오류: ${String(err)}`);
  }
}

async function openByTitleOrSearch(titleQuery: string) {
  const normalized = titleQuery.replace(/\.md$/i, '').trim().toLowerCase();
  const hit = state.notes.find((n) => n.title.toLowerCase() === normalized || n.path.toLowerCase().includes(normalized));
  if (hit) {
    await openNote(hit.path);
    return;
  }
  el.searchInput.value = titleQuery;
  el.searchClear.classList.add('visible');
  await runHybridSearch(titleQuery);
}

async function loadBrowse(category = '') {
  try {
    const result = await app.callServerTool({
      name: 'app_wiki_browse',
      arguments: category ? { category } : {},
    });
    if (result.structuredContent) {
      applyBrowsePayload(result.structuredContent as unknown as BrowsePayload);
    }
  } catch (err) {
    el.listSummary.textContent = `목록 로드 실패: ${String(err)}`;
  }
}

async function runHybridSearch(query: string) {
  const q = query.trim();
  if (!q) {
    state.mode = 'browse';
    state.filterText = '';
    el.modeBadge.classList.add('hidden');
    renderCategories();
    renderNoteList();
    return;
  }
  state.isSearching = true;
  state.mode = 'search';
  state.query = q;
  renderNoteList();
  try {
    const result = await app.callServerTool({
      name: 'app_wiki_search',
      arguments: { query: q, top_k: 15 },
    });
    if (result.structuredContent) {
      applyBrowsePayload(result.structuredContent as unknown as BrowsePayload);
    }
  } catch (err) {
    showToast(`검색 실패: ${String(err)}`);
  } finally {
    state.isSearching = false;
    renderNoteList();
  }
}

async function refreshSyncStatus(runSync: boolean) {
  if (state.isSyncing) return;
  if (runSync) {
    state.isSyncing = true;
    el.syncBtn.disabled = true;
    el.syncBtn.textContent = '⏳ 동기화 중...';
  }
  try {
    const result = await app.callServerTool({
      name: 'app_wiki_sync_status',
      arguments: { run_sync: runSync },
    });
    const status = (result.structuredContent || {}) as unknown as SyncStatus;
    applySyncStatus(status);
    if (runSync && status.sync_result) {
      const sr = status.sync_result;
      if (sr.status === 'up_to_date') {
        showToast('모든 위키 노트가 이미 최신 색인 상태입니다.');
      } else {
        showToast(`임베딩 동기화 완료 (반영 ${sr.synced_count ?? 0}건)`);
      }
      await loadBrowse();
    }
  } catch (err) {
    if (runSync) showToast(`동기화 오류: ${String(err)}`);
  } finally {
    if (runSync) {
      state.isSyncing = false;
      el.syncBtn.disabled = false;
      el.syncBtn.textContent = '🔄 동기화';
    }
  }
}

function applyThemeContext(ctx?: McpUiHostContext) {
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

// Register handlers BEFORE connect() so initial notifications are never missed
app.ontoolinput = (params) => {
  const args = params.arguments as Record<string, unknown> | undefined;
  if (args && typeof args.query === 'string' && args.query.trim()) {
    el.searchInput.value = args.query;
    el.searchClear.classList.add('visible');
  }
};

app.ontoolresult = (result) => {
  state.receivedInitialToolResult = true;
  if (result.structuredContent) {
    applyBrowsePayload(result.structuredContent as unknown as BrowsePayload);
  }
};

app.onhostcontextchanged = (ctx) => {
  applyThemeContext(ctx);
};

// UI Event Listeners
el.refreshBtn.addEventListener('click', () => {
  void loadBrowse();
  void refreshSyncStatus(false);
  showToast('위키 목록을 새로고침했습니다.');
});

el.syncBtn.addEventListener('click', () => {
  void refreshSyncStatus(true);
});

el.searchInput.addEventListener('input', () => {
  const val = el.searchInput.value;
  el.searchClear.classList.toggle('visible', Boolean(val));
  if (state.mode === 'search' && !val.trim()) {
    state.mode = 'browse';
    state.filterText = '';
    el.modeBadge.classList.add('hidden');
    renderCategories();
    renderNoteList();
    return;
  }
  if (state.mode === 'browse') {
    state.filterText = val;
    renderNoteList();
  }
});

el.searchInput.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    void runHybridSearch(el.searchInput.value);
  }
});

el.aiSearchBtn.addEventListener('click', () => {
  void runHybridSearch(el.searchInput.value);
});

el.searchClear.addEventListener('click', () => {
  el.searchInput.value = '';
  el.searchClear.classList.remove('visible');
  state.mode = 'browse';
  state.filterText = '';
  state.query = '';
  el.modeBadge.classList.add('hidden');
  renderCategories();
  renderNoteList();
});

el.backBtn.addEventListener('click', () => {
  el.mainGrid.classList.remove('mobile-reader');
  el.appShell.classList.remove('reading-mode');
});

el.toggleTopbarBtn.addEventListener('click', () => {
  state.topbarCollapsed = !state.topbarCollapsed;
  el.appShell.classList.toggle('topbar-collapsed', state.topbarCollapsed);
  el.toggleTopbarBtn.textContent = state.topbarCollapsed ? '▼ 상단 펼치기' : '▲ 상단 숨기기';
});

el.findToggleBtn.addEventListener('click', () => {
  if (state.findOpen) {
    closeFindBar();
  } else {
    openFindBar();
  }
});

el.findInput.addEventListener('input', () => {
  applyFindHighlights(el.findInput.value);
});

el.findInput.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    if (ev.shiftKey) {
      jumpToFindHit(state.findIndex - 1);
    } else {
      jumpToFindHit(state.findIndex + 1);
    }
  } else if (ev.key === 'Escape') {
    ev.preventDefault();
    closeFindBar();
  }
});

el.findPrevBtn.addEventListener('click', () => {
  jumpToFindHit(state.findIndex - 1);
});

el.findNextBtn.addEventListener('click', () => {
  jumpToFindHit(state.findIndex + 1);
});

el.findCloseBtn.addEventListener('click', () => {
  closeFindBar();
});

document.addEventListener('keydown', (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'f') {
    ev.preventDefault();
    if (state.selectedNote && !el.readerActive.classList.contains('hidden')) {
      openFindBar();
    } else {
      el.searchInput.focus();
      el.searchInput.select();
    }
  } else if (ev.key === 'Escape' && state.findOpen) {
    ev.preventDefault();
    closeFindBar();
  }
});

el.copyLinkBtn.addEventListener('click', async () => {
  if (!state.selectedNote) return;
  const link = `[[${state.selectedNote.title}]]`;
  try {
    await navigator.clipboard.writeText(link);
    showToast(`복사 완료: ${link}`);
  } catch {
    showToast(`위키링크: ${link}`);
  }
});

el.ctxBtn.addEventListener('click', async () => {
  if (!state.selectedNote || !state.canUpdateContext) return;
  if (state.attachedPath === state.selectedNote.path) {
    await app.updateModelContext({ content: [] });
    state.attachedPath = null;
    updateActionCapabilitiesUI();
    showToast('첨부된 컨텍스트를 해제했습니다.');
    return;
  }
  const snippet = (state.selectedNote.content || '').slice(0, 12000);
  const ctxText = `[참고 중인 위키 노트: [[${state.selectedNote.title}]] (${state.selectedNote.category})]\n경로: ${state.selectedNote.path}\n\n${snippet}`;
  await app.updateModelContext({ content: [{ type: 'text', text: ctxText }] });
  state.attachedPath = state.selectedNote.path;
  updateActionCapabilitiesUI();
  showToast(`'${state.selectedNote.title}' 노트를 다음 질문 컨텍스트로 첨부했습니다.`);
});

el.sparBtn.addEventListener('click', async () => {
  if (!state.selectedNote || !state.canMessage) return;
  const note = state.selectedNote;
  if (state.canUpdateContext) {
    await app.updateModelContext({
      content: [{ type: 'text', text: `[스파링 대상 위키 노트: [[${note.title}]]]\n\n${(note.content || '').slice(0, 12000)}` }],
    });
  }
  await app.sendMessage({
    role: 'user',
    content: [{ type: 'text', text: `위키 노트 [[${note.title}]] 내용을 바탕으로 전 범위 골고루 스파링 1번 문제부터 내줘!` }],
  });
  showToast('채팅창에 스파링 시작 메시지를 보냈습니다.');
});

el.askBtn.addEventListener('click', async () => {
  if (!state.selectedNote || !state.canMessage) return;
  const note = state.selectedNote;
  if (state.canUpdateContext) {
    await app.updateModelContext({
      content: [{ type: 'text', text: `[질문 대상 위키 노트: [[${note.title}]]]\n\n${(note.content || '').slice(0, 12000)}` }],
    });
  }
  await app.sendMessage({
    role: 'user',
    content: [{ type: 'text', text: `위키 노트 [[${note.title}]]의 핵심 요점을 짚어주고, 내 위키의 다른 노트들과 연결할 만한 포인트가 있는지 알려줘.` }],
  });
  showToast('채팅창에 요약/연결 질문을 보냈습니다.');
});

// Connect & Bootstrap
async function init() {
  try {
    await app.connect();
    applyThemeContext(app.getHostContext());

    const caps = app.getHostCapabilities();
    state.canMessage = Boolean(caps?.message);
    state.canUpdateContext = Boolean(caps?.updateModelContext);
    updateActionCapabilitiesUI();

    await refreshSyncStatus(false);

    // If launched fresh from sidebar / "+" menu without preloaded notes, browse immediately
    window.setTimeout(() => {
      if (!state.receivedInitialToolResult || state.notes.length === 0) {
        void loadBrowse();
      }
    }, 60);
  } catch (err) {
    el.listSummary.textContent = `연결 실패: ${String(err)}`;
  }
}

void init();
