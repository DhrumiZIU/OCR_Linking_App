import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  FileSpreadsheet,
  FileText,
  FolderOpen,
  GitCompare,
  ScanLine,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from './api';
import CleanSheetView from './components/CleanSheetView';
import EntityTable from './components/EntityTable';
import ReconcileView from './components/ReconcileView';
import SearchView from './components/SearchView';
import SettingsModal from './components/SettingsModal';
import SourceViewer from './components/SourceViewer';

const DOC_TYPE_OPTIONS = [
  ['auto', 'Auto Detect Type'],
  ['form_26as', 'Form 26AS'],
  ['ais', 'AIS Statement'],
  ['gstr_2b', 'GSTR-2B'],
  ['itr', 'ITR / Tax Return'],
  ['ledger', 'Tally / Accounting Ledger'],
  ['invoice', 'Bill / Handwritten Invoice'],
  ['bank_statement', 'Bank Statement'],
];

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [entities, setEntities] = useState([]);
  const [activeDocId, setActiveDocId] = useState('');
  const [viewerDocId, setViewerDocId] = useState('');
  const [viewerPage, setViewerPage] = useState(1);
  const [selection, setSelection] = useState(null); // { entity, focusField, highlightQuery }
  const [tab, setTab] = useState('entities'); // 'entities' | 'reconcile' | 'search'
  const [activeRecon, setActiveRecon] = useState(null);
  const [uploadDocType, setUploadDocType] = useState('auto');
  const [dragging, setDragging] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settings, setSettings] = useState({
    local_vlm_enabled: true,
    hybrid_ai_enabled: false,
    ai_api_key_set: false,
  });
  const [seeding, setSeeding] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);

  const fileInputRef = useRef(null);

  const refreshDocuments = useCallback(async () => {
    try {
      const res = await api.listDocuments();
      const docs = res.documents || [];
      setDocuments(docs);
      return docs;
    } catch (e) {
      console.error(e);
      return [];
    }
  }, []);

  const refreshEntities = useCallback(async (docId) => {
    try {
      const res = await api.listEntities({ docId: docId || undefined, limit: 2500 });
      setEntities(res.entities || []);
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    refreshDocuments().then((docs) => {
      if (docs.length > 0) {
        setActiveDocId(docs[0].id);
        setViewerDocId(docs[0].id);
        setViewerPage(1);
      }
    });
    api.getSettings().then(setSettings).catch(() => {});

    // Prevent Electron from navigating to file:// if a PDF is dropped outside the dropzone
    const preventNav = (ev) => ev.preventDefault();
    window.addEventListener('dragover', preventNav);
    window.addEventListener('drop', preventNav);
    return () => {
      window.removeEventListener('dragover', preventNav);
      window.removeEventListener('drop', preventNav);
    };
  }, [refreshDocuments]);

  // Poll while any document is queued/processing (e.g. 1,000-page PDF streaming)
  useEffect(() => {
    const hasActiveJob = documents.some((d) => d.status === 'queued' || d.status === 'processing');
    if (!hasActiveJob) return undefined;
    const timer = setInterval(async () => {
      const docs = await refreshDocuments();
      if (activeDocId) await refreshEntities(activeDocId);
      if (!docs.some((d) => d.status === 'queued' || d.status === 'processing')) {
        clearInterval(timer);
      }
    }, 650);
    return () => clearInterval(timer);
  }, [documents, activeDocId, refreshDocuments, refreshEntities]);

  useEffect(() => {
    refreshEntities(activeDocId);
  }, [activeDocId, refreshEntities]);

  const handleOpenPicker = async () => {
    setUploadError('');
    try {
      if (window.taxlensDesktop && typeof window.taxlensDesktop.pickFiles === 'function') {
        const paths = await window.taxlensDesktop.pickFiles();
        if (paths && paths.length > 0) {
          const res = await api.ingestPaths(paths, uploadDocType);
          await refreshDocuments();
          if (res.documents?.[0]) {
            setActiveDocId(res.documents[0].id);
            setViewerDocId(res.documents[0].id);
            setViewerPage(1);
          }
        }
      } else if (fileInputRef.current) {
        fileInputRef.current.click();
      }
    } catch (err) {
      setUploadError(err.message || 'Failed to add file(s)');
    }
  };

  const handleFilesSelected = async (fileList) => {
    if (!fileList || fileList.length === 0) return;
    setUploadError('');
    try {
      const res = await api.uploadFiles(fileList, uploadDocType);
      await refreshDocuments();
      if (res.documents?.[0]) {
        setActiveDocId(res.documents[0].id);
        setViewerDocId(res.documents[0].id);
        setViewerPage(1);
      }
    } catch (err) {
      setUploadError(err.message || 'Failed to upload file(s)');
    }
  };

  const handleSeedDemo = async () => {
    setSeeding(true);
    try {
      const res = await api.seedDemo();
      const docs = await refreshDocuments();
      const target = res.documents?.[2] || docs[0];
      if (target) {
        setActiveDocId(target.id);
        setViewerDocId(target.id);
        setViewerPage(1);
      }
    } finally {
      setSeeding(false);
    }
  };

  const handleDeleteDoc = async (docId, ev) => {
    ev.stopPropagation();
    await api.deleteDocument(docId);
    const docs = await refreshDocuments();
    if (activeDocId === docId) setActiveDocId(docs[0]?.id || '');
    if (viewerDocId === docId) setViewerDocId(docs[0]?.id || '');
  };

  // Click-to-Source provenance handler
  const handleSelectEntity = (entity, focusField = 'total_amount') => {
    setViewerDocId(entity.doc_id);
    setViewerPage(entity.page_number || 1);
    setSelection({ entity, focusField, highlightQuery: '' });
  };

  const handleJumpToPage = (docId, pageNum, highlightQuery = '') => {
    setViewerDocId(docId);
    setViewerPage(pageNum || 1);
    setSelection({ entity: null, focusField: null, highlightQuery });
  };

  // Reverse navigation: click source word/line → highlight matching entity row OR sheet line
  const handleClickSourceLine = useCallback(
    (docId, pageNum, lineBbox, lineText, wordBbox = null, wordText = '') => {
      const overlap = (a, b) => {
        if (!a || !b) return 0;
        const x1 = Math.max(a.x, b.x);
        const y1 = Math.max(a.y, b.y);
        const x2 = Math.min(a.x + a.w, b.x + b.w);
        const y2 = Math.min(a.y + a.h, b.y + b.h);
        if (x2 <= x1 || y2 <= y1) return 0;
        return (x2 - x1) * (y2 - y1);
      };

      const candidates = entities.filter(
        (e) => e.doc_id === docId && e.page_number === pageNum
      );

      let best = null;
      let bestScore = 0;
      let bestField = null;
      for (const ent of candidates) {
        const fieldEntries = Object.entries(ent.field_bboxes || {}).filter(([, b]) => b);
        const allBboxes = [
          ...fieldEntries,
          ...(ent.bbox ? [['_entity', ent.bbox]] : []),
        ];
        for (const [field, b] of allBboxes) {
          const score = overlap(b, lineBbox);
          if (score > bestScore) {
            bestScore = score;
            best = ent;
            bestField = field === '_entity' ? null : field;
          }
        }
      }

      const resolvedField = best
        ? (bestField ||
            (best.field_bboxes && Object.keys(best.field_bboxes).length > 0
              ? Object.keys(best.field_bboxes)[0]
              : 'total_amount'))
        : null;

      setSelection({
        entity: best || null,
        focusField: resolvedField,
        highlightQuery: best ? '' : (lineText || '').trim(),
        customBbox: wordBbox || lineBbox,
        customContextBbox: lineBbox,
        customDocId: docId,
        customPage: pageNum,
        customLineIdx: null,
        customLineText: lineText || '',
        customLabel: wordText || lineText || 'Source line',
        customWordText: wordText || '',
      });

      setActiveDocId(docId);

      // Tab-switching logic (bidirectional):
      // • On 'entities' tab + found a matching entity  → stay on entities (row highlights)
      // • On 'entities' tab + no entity matched        → switch to sheet (show raw text)
      // • On 'sheet' tab (any)                        → stay on sheet
      // • On any other tab                            → stay where we are
      setTab((currentTab) => {
        if (currentTab === 'entities') return best ? 'entities' : 'sheet';
        return currentTab;
      });
    },
    [entities]
  );

  const handleHighlightWord = (
    docId,
    pageNum,
    wordBbox,
    lineBbox,
    label,
    lineIdx,
    wordIdx = null,
    lineText = ''
  ) => {
    setViewerDocId(docId);
    setViewerPage(pageNum || 1);
    setSelection({
      entity: null,
      focusField: null,
      highlightQuery: '',
      customBbox: wordBbox,
      customContextBbox: lineBbox,
      customLabel: label,
      customDocId: docId,
      customPage: pageNum,
      customLineIdx: lineIdx,
      customWordIdx: wordIdx,
      customLineText: lineText,
    });
  };

  const activeDoc = useMemo(
    () => documents.find((d) => d.id === activeDocId) || null,
    [documents, activeDocId]
  );

  const viewerDoc = useMemo(
    () => documents.find((d) => d.id === viewerDocId) || activeDoc || null,
    [documents, viewerDocId, activeDoc]
  );

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <ScanLine size={17} />
          </div>
          <div>
            <div className="brand-title">TaxLens OCR</div>
            <div className="brand-sub">
              Hybrid Blur/Handwriting OCR &amp; Click-to-Source Tax Reconciliation
            </div>
          </div>
        </div>

        <nav className="nav-tabs">
          <button
            className={`nav-tab ${tab === 'entities' ? 'active' : ''}`}
            onClick={() => setTab('entities')}
          >
            <FileText size={13} /> Extracted Data
          </button>
          <button
            className={`nav-tab ${tab === 'sheet' ? 'active' : ''}`}
            onClick={() => setTab('sheet')}
          >
            <FileSpreadsheet size={13} /> Clear White Doc
          </button>
          <button
            className={`nav-tab ${tab === 'reconcile' ? 'active' : ''}`}
            onClick={() => setTab('reconcile')}
          >
            <GitCompare size={13} /> Match &amp; Reconcile
          </button>
          <button
            className={`nav-tab ${tab === 'search' ? 'active' : ''}`}
            onClick={() => setTab('search')}
          >
            <Search size={13} /> 1000-Page Search
          </button>
        </nav>

        <div className="topbar-right">
          <span className={`status-pill ${settings.hybrid_ai_enabled ? 'hybrid' : ''}`}>
            {settings.hybrid_ai_enabled && settings.ai_api_key_set ? (
              <>
                <Sparkles size={12} /> Hybrid Cloud + Local AI
              </>
            ) : settings.local_vlm_enabled ? (
              <>
                <ShieldCheck size={12} /> Local AI Active • No API Key
              </>
            ) : (
              <>
                <ShieldCheck size={12} /> Fast Local Vision • No API Key
              </>
            )}
          </span>
          <button onClick={() => setSettingsOpen(true)}>
            <Settings size={13} /> Engine Settings
          </button>
        </div>
      </header>

      {/* Main 3-Pane Workspace */}
      <div className="workspace">
        {/* Left Sidebar: Document Vault */}
        <aside className="sidebar">
          <div className="pane-header">
            <div className="pane-title">Documents ({documents.length})</div>
            <button
              onClick={handleSeedDemo}
              disabled={seeding}
              style={{ padding: '4px 8px', fontSize: 11 }}
              title="Generate and process sample Form 26AS, Tally Ledger, and blurry skewed bill"
            >
              <Sparkles size={11} color="#f59e0b" />
              {seeding ? 'Loading...' : 'Sample Pack'}
            </button>
          </div>

          <div className="upload-box">
            <select
              value={uploadDocType}
              onChange={(e) => setUploadDocType(e.target.value)}
              style={{ width: '100%' }}
            >
              {DOC_TYPE_OPTIONS.map(([val, lbl]) => (
                <option key={val} value={val}>
                  {lbl}
                </option>
              ))}
            </select>

            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onClick={handleOpenPicker}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                if (e.dataTransfer.files?.length) {
                  handleFilesSelected(e.dataTransfer.files);
                }
              }}
            >
              <Upload size={18} color="#38bdf8" style={{ marginBottom: 4 }} />
              <div style={{ fontWeight: 600, fontSize: 12 }}>
                Drop PDFs / Blurry Photos
              </div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                Up to 1,000+ pages • Handwriting supported
              </div>
            </div>

            <button className="primary" style={{ justifyContent: 'center' }} onClick={handleOpenPicker}>
              <FolderOpen size={13} /> Browse Local Files
            </button>

            {uploadError && (
              <div
                style={{
                  fontSize: 11,
                  color: '#fecdd3',
                  background: 'var(--rose-bg)',
                  border: '1px solid rgba(244, 63, 94, 0.35)',
                  borderRadius: 6,
                  padding: '6px 8px',
                }}
              >
                {uploadError}
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.heic,.webp,.bmp,.zip"
              style={{ display: 'none' }}
              onChange={(e) => {
                if (e.target.files?.length) handleFilesSelected(e.target.files);
                e.target.value = '';
              }}
            />
          </div>

          <div className="doc-list">
            <div
              className={`doc-card ${activeDocId === '' ? 'active' : ''}`}
              onClick={() => setActiveDocId('')}
              style={{ padding: '8px 10px' }}
            >
              <div className="doc-name">All Documents ({documents.length})</div>
            </div>

            {documents.map((doc) => {
              const isSelected = activeDocId === doc.id;
              const pct =
                doc.total_pages > 0
                  ? Math.round((doc.processed_pages / doc.total_pages) * 100)
                  : 0;
              const sum = doc.summary || {};

              return (
                <div
                  key={doc.id}
                  className={`doc-card ${isSelected ? 'active' : ''}`}
                  onClick={() => {
                    setActiveDocId(doc.id);
                    setViewerDocId(doc.id);
                    setViewerPage(1);
                    setSelection(null);
                  }}
                >
                  <div className="doc-card-top">
                    <div className="doc-name">{doc.filename}</div>
                    <button
                      className="ghost"
                      style={{ padding: 3 }}
                      title="Delete document"
                      onClick={(ev) => handleDeleteDoc(doc.id, ev)}
                    >
                      <Trash2 size={12} color="var(--text-dim)" />
                    </button>
                  </div>

                  <div className="doc-meta">
                    <span className="badge blue">{doc.doc_type.replace('_', ' ')}</span>
                    <span className="badge mono">
                      {doc.total_pages || '?'} pg
                    </span>
                    {doc.status === 'ready' && (
                      <span className="badge green">{doc.entity_count || 0} entries</span>
                    )}
                    {sum.enhanced_pages > 0 && (
                      <span className="badge amber">Deblurred</span>
                    )}
                    {doc.status === 'failed' && <span className="badge rose">Failed</span>}
                  </div>

                  {(doc.status === 'processing' || doc.status === 'queued') && (
                    <div style={{ marginTop: 6 }}>
                      <div
                        className="mono"
                        style={{ fontSize: 10.5, color: 'var(--text-muted)' }}
                      >
                        Processing {doc.processed_pages} / {doc.total_pages || '...'} pages ({pct}%)
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  )}

                  {doc.status === 'failed' && doc.error_message && (
                    <div
                      style={{
                        marginTop: 6,
                        fontSize: 11,
                        color: '#fda4af',
                        lineHeight: 1.35,
                        wordBreak: 'break-word',
                      }}
                    >
                      {doc.error_message}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </aside>

        {/* Center Pane: Entities / Clear Sheet / Reconciliation / 1000-Page Search */}
        <main className="center-pane">
          {tab === 'entities' && (
            <EntityTable
              entities={entities}
              activeDoc={activeDoc}
              selection={selection}
              onSelectEntity={handleSelectEntity}
            />
          )}
          {tab === 'sheet' && (
            <CleanSheetView
              documents={documents}
              activeDocId={activeDocId}
              onSelectDocId={(id) => {
                setActiveDocId(id);
                setViewerDocId(id);
                setViewerPage(1);
                setSelection(null);
              }}
              selection={selection}
              refreshTick={refreshTick}
              onHighlightWord={handleHighlightWord}
            />
          )}
          {tab === 'reconcile' && (
            <ReconcileView
              documents={documents}
              activeRecon={activeRecon}
              onReconCreated={setActiveRecon}
              selection={selection}
              onSelectEntity={handleSelectEntity}
            />
          )}
          {tab === 'search' && (
            <SearchView documents={documents} onJumpToPage={handleJumpToPage} />
          )}
        </main>

        {/* Right Pane: Interactive Source Provenance Viewer */}
        <SourceViewer
          doc={viewerDoc}
          pageNumber={viewerPage}
          onPageChange={setViewerPage}
          selection={selection}
          settings={settings}
          onClickOcrLine={handleClickSourceLine}
          onReocrDone={async (docId) => {
            await refreshDocuments();
            await refreshEntities(activeDocId || docId);
            setRefreshTick((t) => t + 1);
          }}
          onOpenSettings={() => setSettingsOpen(true)}
          onOpenWhiteDoc={() => {
            if (viewerDoc) setActiveDocId(viewerDoc.id);
            setTab('sheet');
          }}
        />
      </div>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSaved={setSettings}
      />
    </div>
  );
}
