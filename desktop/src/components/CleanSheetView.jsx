import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlignLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  Edit3,
  FileSpreadsheet,
  FileText,
  LayoutTemplate,
  List,
  Save,
  Search,
  X,
} from 'lucide-react';
import { api } from '../api';

const PAGE_WINDOW = 25;

function normWord(s) {
  return String(s || '')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
}

function resolveWordBbox(ln, tokenText, tokIdx, totalToks, charStart, totalChars) {
  const words = ln.words || [];
  const lineBox = ln.bbox || { x: 0.05, y: 0.05, w: 0.9, h: 0.03 };
  if (words.length > 0) {
    if (words.length === totalToks && words[tokIdx]?.bbox?.w > 0) {
      return words[tokIdx].bbox;
    }
    const rawTarget = String(tokenText || '').trim().toLowerCase();
    const target = normWord(tokenText);
    if (rawTarget || target) {
      let best = null;
      let bestDist = Infinity;
      const expectedIdx = totalToks > 1 ? (tokIdx / (totalToks - 1)) * (words.length - 1) : 0;
      words.forEach((wb, wi) => {
        const wRaw = String(wb.text || '').trim().toLowerCase();
        const wn = normWord(wb.text);
        const exactRaw = rawTarget && wRaw === rawTarget;
        const matchNorm =
          target &&
          wn &&
          (wn === target || (target.length >= 2 && (wn.includes(target) || target.includes(wn))));
        if (exactRaw || matchNorm) {
          const dist = Math.abs(wi - expectedIdx) - (exactRaw ? 0.5 : 0);
          if (dist < bestDist) {
            bestDist = dist;
            best = wb.bbox;
          }
        }
      });
      if (best && best.w > 0) return best;
    }
    const fallbackIdx = Math.min(
      words.length - 1,
      Math.round((tokIdx / Math.max(1, totalToks - 1)) * (words.length - 1))
    );
    if (words[fallbackIdx]?.bbox?.w > 0) return words[fallbackIdx].bbox;
  }

  const len = Math.max(1, totalChars);
  const wx = lineBox.x + (charStart / len) * lineBox.w;
  const ww = Math.max(0.01, (tokenText.length / len) * lineBox.w);
  return {
    x: Math.max(0, Math.min(0.99, wx)),
    y: lineBox.y,
    w: Math.min(1 - wx, ww),
    h: lineBox.h,
  };
}

export default function CleanSheetView({
  documents,
  activeDocId,
  onSelectDocId,
  selection,
  refreshTick,
  onHighlightWord,
}) {
  const readyDocs = useMemo(
    () => documents.filter((d) => d.status === 'ready' || (d.processed_pages || 0) > 0),
    [documents]
  );

  const selectedDoc = useMemo(() => {
    if (activeDocId) {
      const match = readyDocs.find((d) => d.id === activeDocId);
      if (match) return match;
    }
    return readyDocs[0] || null;
  }, [readyDocs, activeDocId]);

  const [sheetData, setSheetData] = useState(null);
  const [pageStart, setPageStart] = useState(1);
  const [searchText, setSearchText] = useState('');
  const [viewMode, setViewMode] = useState('white_flow'); // 'white_flow' | 'white_layout' | 'lines'
  const [copied, setCopied] = useState(false);
  const [editingPage, setEditingPage] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);
  // Reverse-nav: { page, lineIdx } resolved from a source-click bbox
  const [reverseActive, setReverseActive] = useState(null);
  // Refs keyed by "pageNum-lineIdx" for scroll-into-view
  const lineRefs = useRef({});

  useEffect(() => {
    setPageStart(1);
    setEditingPage(null);
  }, [selectedDoc?.id]);

  const loadSheet = useCallback(async () => {
    if (!selectedDoc) {
      setSheetData(null);
      return;
    }
    const pageTo = pageStart + PAGE_WINDOW - 1;
    try {
      const res = await api.getCleanSheet(selectedDoc.id, pageStart, pageTo, searchText.trim());
      setSheetData(res);
    } catch (e) {
      console.error(e);
    }
  }, [selectedDoc?.id, selectedDoc?.processed_pages, pageStart, searchText, refreshTick]);

  useEffect(() => {
    loadSheet();
  }, [loadSheet]);

  // Reverse navigation: source-panel click → find matching line by bbox Y-center proximity
  useEffect(() => {
    const sel = selection;
    if (
      !sel?.customBbox ||
      !selectedDoc ||
      sel.customDocId !== selectedDoc.id ||
      sel.customLineIdx != null  // forward nav — already has a line index
    ) {
      setReverseActive(null);
      return;
    }

    const targetPage = sel.customPage;
    const targetBbox = sel.customBbox;
    const targetCy = targetBbox.y + targetBbox.h * 0.5;

    const pg = (sheetData?.pages || []).find((p) => p.page_number === targetPage);
    if (!pg) {
      // Page not yet in this window — scroll to it by updating pageStart
      setPageStart(Math.max(1, targetPage - 1));
      setReverseActive(null);
      return;
    }

    const lines =
      pg.lines && pg.lines.length > 0
        ? pg.lines
        : (pg.raw_text || '')
            .split('\n')
            .filter((t) => t.trim())
            .map((text, idx) => ({
              text,
              bbox: { x: 0.06, y: 0.06 + idx * 0.045, w: 0.88, h: 0.032 },
            }));

    let bestIdx = 0;
    let bestDist = Infinity;
    lines.forEach((ln, idx) => {
      const lnCy = (ln.bbox?.y ?? 0) + (ln.bbox?.h ?? 0.03) * 0.5;
      const dist = Math.abs(lnCy - targetCy);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
    });

    const lineIdx = bestIdx + 1; // 1-indexed, matches lineNum in render

    // Find matching word index within the line
    let wordIdx = null;
    const targetWordText = (sel.customWordText || '').trim().toLowerCase();
    if (targetWordText && lines[bestIdx]) {
      const tokens = (lines[bestIdx].text || '')
        .split(/(\s+)/)
        .filter((s) => s && !/^\s+$/.test(s));
      const wi = tokens.findIndex(
        (t) => t.trim().toLowerCase() === targetWordText ||
               normWord(t) === normWord(targetWordText)
      );
      if (wi >= 0) wordIdx = wi;
    }

    setReverseActive({ page: targetPage, lineIdx, wordIdx });

    // Scroll to that line after React paints
    setTimeout(() => {
      const key = `${targetPage}-${lineIdx}`;
      const el = lineRefs.current[key];
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 60);
  }, [
    selection?.customBbox,
    selection?.customDocId,
    selection?.customPage,
    selection?.customLineIdx,
    selection?.customWordText,
    selectedDoc?.id,
    sheetData,
  ]);

  const pages = sheetData?.pages || [];
  const totalPages = selectedDoc?.total_pages || 1;

  const handleCopyAll = async () => {
    const text = pages
      .map((pg) => (pg.raw_text || '').trim())
      .filter(Boolean)
      .join('\n\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch (_) {}
  };

  const handleDownload = async (fmt) => {
    if (!selectedDoc) return;
    const url = await api.exportSheetUrl(selectedDoc.id, fmt);
    const res = await fetch(url);
    const blob = await res.blob();
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = dlUrl;
    const base = selectedDoc.filename.replace(/\.[^/.]+$/, '');
    const extMap = { pdf: 'pdf', txt: 'txt', json: 'json' };
    a.download = fmt === 'json' ? `${base}_extracted.json` : `${base}_clear_white.${extMap[fmt] || fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(dlUrl);
  };

  const handleSaveEdit = async (pageNum) => {
    if (!selectedDoc) return;
    setSavingEdit(true);
    try {
      await api.savePageText(selectedDoc.id, pageNum, editDraft);
      setEditingPage(null);
      await loadSheet();
    } finally {
      setSavingEdit(false);
    }
  };

  const renderWordTokens = (pg, ln, lineNum, whiteMode) => {
    const raw = ln.text || '';
    const segments = raw.split(/(\s+)/);
    const nonWsTokens = segments.filter((s) => s && !/^\s+$/.test(s));
    const totalToks = nonWsTokens.length;
    let tokCursor = 0;
    let charCursor = 0;

    return segments.map((seg, si) => {
      const startChar = charCursor;
      charCursor += seg.length;
      if (!seg) return null;
      if (/^\s+$/.test(seg)) {
        return <React.Fragment key={si}>{seg}</React.Fragment>;
      }
      const currentTokIdx = tokCursor++;
      const wordBbox = resolveWordBbox(
        ln,
        seg,
        currentTokIdx,
        totalToks,
        startChar,
        raw.length
      );
      const isWordActive =
        (selection?.customDocId === selectedDoc.id &&
          selection?.customPage === pg.page_number &&
          selection?.customLineIdx === lineNum &&
          selection?.customWordIdx === currentTokIdx) ||
        (reverseActive?.page === pg.page_number &&
          reverseActive?.lineIdx === lineNum &&
          reverseActive?.wordIdx === currentTokIdx);

      return (
        <span
          key={si}
          className={`tappable-word ${whiteMode ? 'white' : 'dark'} ${
            isWordActive ? 'active-word' : ''
          }`}
          title="Tap word to highlight in uploaded document"
          onClick={(ev) => {
            ev.stopPropagation();
            onHighlightWord(
              selectedDoc.id,
              pg.page_number,
              wordBbox,
              ln.bbox,
              seg,
              lineNum,
              currentTokIdx,
              ln.text
            );
          }}
        >
          {seg}
        </span>
      );
    });
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
      <div className="pane-header">
        <div className="pane-title">
          <FileSpreadsheet size={14} /> Clear White Document
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <button onClick={handleCopyAll} disabled={pages.length === 0}>
            {copied ? <Check size={12} color="#10b981" /> : <Copy size={12} />}
            {copied ? 'Copied!' : 'Copy Text'}
          </button>
          <button className="primary" onClick={() => handleDownload('pdf')} disabled={!selectedDoc}>
            <FileText size={12} /> Save White PDF
          </button>
          <button onClick={() => handleDownload('txt')} disabled={!selectedDoc}>
            <Download size={12} /> .TXT
          </button>
          <button onClick={() => handleDownload('json')} disabled={!selectedDoc}>
            <Download size={12} /> .JSON
          </button>
        </div>
      </div>

      {/* Controls Bar */}
      <div
        style={{
          padding: '8px 12px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--surface)',
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          flexWrap: 'wrap',
        }}
      >
        <select
          value={selectedDoc?.id || ''}
          onChange={(e) => onSelectDocId(e.target.value)}
          style={{ maxWidth: 195 }}
        >
          {readyDocs.length === 0 && <option value="">No scanned docs yet</option>}
          {readyDocs.map((d) => (
            <option key={d.id} value={d.id}>
              {d.filename} ({d.total_pages} pg)
            </option>
          ))}
        </select>

        <div style={{ position: 'relative', flex: 1, minWidth: 130 }}>
          <Search
            size={13}
            style={{
              position: 'absolute',
              left: 9,
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--text-dim)',
            }}
          />
          <input
            style={{ width: '100%', paddingLeft: 28 }}
            placeholder="Filter text..."
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
          />
        </div>

        <div className="nav-tabs" style={{ padding: 2 }}>
          <button
            className={`nav-tab ${viewMode === 'white_flow' ? 'active' : ''}`}
            style={{ padding: '4px 8px', fontSize: 11 }}
            onClick={() => setViewMode('white_flow')}
            title="Clean blank white page — tap any word to highlight in source"
          >
            <AlignLeft size={12} /> White Page
          </button>
          <button
            className={`nav-tab ${viewMode === 'white_layout' ? 'active' : ''}`}
            style={{ padding: '4px 8px', fontSize: 11 }}
            onClick={() => setViewMode('white_layout')}
            title="Blank white page matching original document positions"
          >
            <LayoutTemplate size={12} /> White Layout
          </button>
          <button
            className={`nav-tab ${viewMode === 'lines' ? 'active' : ''}`}
            style={{ padding: '4px 8px', fontSize: 11 }}
            onClick={() => setViewMode('lines')}
            title="Numbered audit lines"
          >
            <List size={12} /> Lines
          </button>
        </div>
      </div>

      {totalPages > PAGE_WINDOW && (
        <div
          style={{
            padding: '6px 12px',
            borderBottom: '1px solid var(--border)',
            background: '#0f1520',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            fontSize: 11.5,
          }}
        >
          <span className="mono" style={{ color: 'var(--text-muted)' }}>
            Pages {pageStart}–{Math.min(totalPages, pageStart + PAGE_WINDOW - 1)} of {totalPages}
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              disabled={pageStart <= 1}
              onClick={() => setPageStart((p) => Math.max(1, p - PAGE_WINDOW))}
              style={{ padding: '3px 8px', fontSize: 11 }}
            >
              <ChevronLeft size={12} /> Prev {PAGE_WINDOW}
            </button>
            <button
              disabled={pageStart + PAGE_WINDOW > totalPages}
              onClick={() => setPageStart((p) => p + PAGE_WINDOW)}
              style={{ padding: '3px 8px', fontSize: 11 }}
            >
              Next {PAGE_WINDOW} <ChevronRight size={12} />
            </button>
          </div>
        </div>
      )}

      {!selectedDoc ? (
        <div className="empty-state">
          <FileSpreadsheet size={34} style={{ opacity: 0.45, marginBottom: 10 }} />
          <div style={{ fontWeight: 600, color: 'var(--text)', marginBottom: 6 }}>
            No clear white document yet
          </div>
          <div>
            Upload or scan any blurry bill, handwritten page, or PDF to view its crisp white text
            version here. Tap any word to highlight it on the original scan.
          </div>
        </div>
      ) : (
        <div className="table-scroll white-desk-bg">
          {pages.length === 0 ? (
            <div className="empty-state">No matching pages found in this range.</div>
          ) : (
            pages.map((pg) => {
              const isEditing = editingPage === pg.page_number;
              const lines =
                pg.lines && pg.lines.length > 0
                  ? pg.lines
                  : (pg.raw_text || '')
                      .split('\n')
                      .filter((t) => t.trim())
                      .map((text, idx) => ({
                        text,
                        confidence: pg.mean_confidence || 1,
                        bbox: { x: 0.06, y: Math.min(0.9, 0.06 + idx * 0.045), w: 0.88, h: 0.032 },
                        words: [],
                      }));

              return (
                <div key={pg.page_number} className="white-page-wrapper">
                  <div className="white-page-meta">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                      <span className="badge blue mono">Page {pg.page_number}</span>
                      <span className="badge">{pg.mode.replace(/_/g, ' ')}</span>
                      <span className="badge mono">
                        {Math.round((pg.mean_confidence || 0) * 100)}% conf
                      </span>
                    </div>
                    <div style={{ display: 'flex', gap: 6 }}>
                      {!isEditing ? (
                        <button
                          onClick={() => {
                            setEditingPage(pg.page_number);
                            setEditDraft(pg.raw_text || lines.map((l) => l.text).join('\n'));
                          }}
                          style={{ padding: '3px 8px', fontSize: 11 }}
                        >
                          <Edit3 size={11} /> Edit Text
                        </button>
                      ) : (
                        <>
                          <button
                            onClick={() => setEditingPage(null)}
                            style={{ padding: '3px 8px', fontSize: 11 }}
                          >
                            <X size={11} /> Cancel
                          </button>
                          <button
                            className="primary"
                            disabled={savingEdit}
                            onClick={() => handleSaveEdit(pg.page_number)}
                            style={{ padding: '3px 8px', fontSize: 11 }}
                          >
                            <Save size={11} /> {savingEdit ? 'Saving...' : 'Save'}
                          </button>
                        </>
                      )}
                    </div>
                  </div>

                  {isEditing ? (
                    <div className="white-paper-sheet" style={{ padding: 20 }}>
                      <textarea
                        className="white-paper-editor"
                        rows={Math.max(12, Math.min(26, lines.length + 3))}
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                      />
                    </div>
                  ) : viewMode === 'white_flow' ? (
                    <div className="white-paper-sheet">
                      {lines.length === 0 ? (
                        <div style={{ color: '#64748b' }}>(No readable text detected on this page)</div>
                      ) : (
                        lines.map((ln, idx) => {
                          const lineNum = idx + 1;
                          const isLineActive =
                            (selection?.customDocId === selectedDoc.id &&
                              selection?.customPage === pg.page_number &&
                              selection?.customLineIdx === lineNum) ||
                            (reverseActive?.page === pg.page_number &&
                              reverseActive?.lineIdx === lineNum);
                          const refKey = `${pg.page_number}-${lineNum}`;
                          return (
                            <div
                              key={idx}
                              ref={(el) => { lineRefs.current[refKey] = el; }}
                              className={`white-paper-line ${isLineActive ? 'active' : ''}`}
                              onClick={() =>
                                onHighlightWord(
                                  selectedDoc.id,
                                  pg.page_number,
                                  ln.bbox,
                                  ln.bbox,
                                  `Line ${lineNum}`,
                                  lineNum,
                                  null,
                                  ln.text
                                )
                              }
                            >
                              {renderWordTokens(pg, ln, lineNum, true)}
                            </div>
                          );
                        })
                      )}
                    </div>
                  ) : viewMode === 'white_layout' ? (
                    <div className="white-paper-layout-canvas">
                      {lines.map((ln, idx) => {
                        const lineNum = idx + 1;
                        const b = ln.bbox || { x: 0.06, y: 0.06 + idx * 0.04, w: 0.85, h: 0.03 };
                        const isLineActive =
                          (selection?.customDocId === selectedDoc.id &&
                            selection?.customPage === pg.page_number &&
                            selection?.customLineIdx === lineNum) ||
                          (reverseActive?.page === pg.page_number &&
                            reverseActive?.lineIdx === lineNum);
                        const fontPx = Math.max(9.5, Math.min(15, (b.h || 0.025) * 560));
                        const refKey = `${pg.page_number}-${lineNum}`;
                        return (
                          <div
                            key={idx}
                            ref={(el) => { lineRefs.current[refKey] = el; }}
                            className={`white-layout-token ${isLineActive ? 'active' : ''}`}
                            style={{
                              left: `${Math.max(2, Math.min(92, b.x * 100))}%`,
                              top: `${Math.max(2, Math.min(95, b.y * 100))}%`,
                              maxWidth: `${Math.max(12, 98 - b.x * 100)}%`,
                              fontSize: `${fontPx}px`,
                            }}
                            onClick={() =>
                              onHighlightWord(
                                selectedDoc.id,
                                pg.page_number,
                                b,
                                b,
                                `Line ${lineNum}`,
                                lineNum,
                                null,
                                ln.text
                              )
                            }
                          >
                            {renderWordTokens(pg, ln, lineNum, true)}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="sheet-card">
                      <div className="sheet-lines">
                        {lines.map((ln, idx) => {
                          const lineNum = idx + 1;
                          const isLineActive =
                            (selection?.customDocId === selectedDoc.id &&
                              selection?.customPage === pg.page_number &&
                              selection?.customLineIdx === lineNum) ||
                            (reverseActive?.page === pg.page_number &&
                              reverseActive?.lineIdx === lineNum);
                          const refKey = `${pg.page_number}-${lineNum}`;
                          return (
                            <div
                              key={idx}
                              ref={(el) => { lineRefs.current[refKey] = el; }}
                              className={`sheet-line ${isLineActive ? 'active' : ''}`}
                              onClick={() =>
                                onHighlightWord(
                                  selectedDoc.id,
                                  pg.page_number,
                                  ln.bbox,
                                  ln.bbox,
                                  `Line ${lineNum}`,
                                  lineNum,
                                  null,
                                  ln.text
                                )
                              }
                            >
                              <span className="sheet-line-no mono">
                                {String(lineNum).padStart(2, '0')}
                              </span>
                              <span className="sheet-line-text">
                                {renderWordTokens(pg, ln, lineNum, false)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
