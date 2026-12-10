import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Eye,
  FileSearch,
  Layers,
  Sparkles,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api, formatINR } from '../api';

const MODE_LABELS = {
  digital_pdf: { label: 'Digital PDF', cls: 'green' },
  vision_ocr: { label: 'Local Vision OCR', cls: 'blue' },
  vision_ocr_enhanced: { label: 'Enhanced Deblur OCR', cls: 'amber' },
  local_vlm: { label: 'Local AI (No Key)', cls: 'purple' },
  hybrid_ai: { label: 'Hybrid Cloud AI', cls: 'purple' },
};

// Single page renderer — loads its own image + OCR data lazily
function PageLayer({
  doc,
  pageNum,
  zoomPct,
  variant,
  showAllBoxes,
  selection,
  onClickOcrLine,
  pageRef,
  isActive,
}) {
  const [pageData, setPageData] = useState(null);
  const [imgUrl, setImgUrl] = useState('');
  const [imgLoaded, setImgLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    if (!doc || !pageNum) return;
    const pageReady = doc.status === 'ready' || (doc.processed_pages || 0) >= pageNum;
    if (!pageReady) return;
    (async () => {
      try {
        const [detail, url] = await Promise.all([
          api.getPageDetail(doc.id, pageNum),
          api.pageImageUrl(doc.id, pageNum, variant),
        ]);
        if (!cancelled) {
          setPageData(detail.page);
          setImgUrl(url);
        }
      } catch (e) {
        if (!cancelled) console.error(e);
      }
    })();
    return () => { cancelled = true; };
  }, [doc?.id, doc?.status, doc?.processed_pages, pageNum, variant]);

  const activeBoxes = useMemo(() => {
    if (
      selection?.customBbox &&
      selection.customDocId === doc?.id &&
      selection.customPage === pageNum
    ) {
      const ctx = selection.customContextBbox;
      const secondaries =
        ctx && ctx.w > 0 && ctx !== selection.customBbox
          ? [{ field: 'line_context', bbox: ctx }]
          : [];
      return {
        primary: selection.customBbox,
        secondaries,
        tagText: selection.customLabel || 'Selected Word',
      };
    }
    const ent = selection?.entity;
    if (!ent || ent.doc_id !== doc?.id || ent.page_number !== pageNum) {
      return { primary: null, secondaries: [], tagText: '' };
    }
    const fieldBoxes = ent.field_bboxes || {};
    const focusField = selection?.focusField;
    const primary =
      (focusField && fieldBoxes[focusField]) ||
      ent.bbox ||
      Object.values(fieldBoxes)[0] ||
      null;
    const secondaries = Object.entries(fieldBoxes)
      .filter(([k, b]) => b && b.w > 0 && k !== focusField)
      .map(([k, b]) => ({ field: k, bbox: b }));
    let tagText = 'Source Match';
    if (focusField === 'total_amount') tagText = `Total: ${formatINR(ent.total_amount)}`;
    else if (focusField === 'tax_amount') tagText = `Tax/TDS: ${formatINR(ent.tax_amount)}`;
    else if (focusField === 'taxable_amount') tagText = `Taxable: ${formatINR(ent.taxable_amount)}`;
    else if (focusField === 'gstin') tagText = `GSTIN: ${ent.gstin}`;
    else if (focusField === 'pan') tagText = `PAN: ${ent.pan}`;
    else if (focusField === 'tan') tagText = `TAN: ${ent.tan}`;
    else if (focusField === 'ref_number') tagText = `Ref: ${ent.ref_number}`;
    else if (focusField === 'doc_date') tagText = `Date: ${ent.doc_date}`;
    else if (focusField === 'party_name') tagText = `${ent.party_name}`;
    else if (ent.total_amount != null) tagText = `${ent.ref_number || ent.party_name || 'Entry'} • ${formatINR(ent.total_amount)}`;
    return { primary, secondaries, tagText };
  }, [selection, doc?.id, pageNum]);

  const searchHighlightBoxes = useMemo(() => {
    const q = (selection?.highlightQuery || '').trim().toLowerCase();
    if (!q || !pageData?.lines) return [];
    const wordBoxes = [];
    for (const ln of pageData.lines) {
      if (!(ln.text || '').toLowerCase().includes(q)) continue;
      const matchingWords = (ln.words || []).filter((wb) =>
        String(wb.text || '').toLowerCase().includes(q)
      );
      if (matchingWords.length > 0) matchingWords.forEach((wb) => wordBoxes.push(wb.bbox));
      else wordBoxes.push(ln.bbox);
    }
    return wordBoxes;
  }, [selection?.highlightQuery, pageData?.lines]);

  return (
    <div
      ref={pageRef}
      data-page={pageNum}
      style={{
        width: `${zoomPct}%`,
        maxWidth: zoomPct === 100 ? '96%' : 'none',
        marginBottom: 24,
        flexShrink: 0,
        position: 'relative',
      }}
    >
      {/* Page number label */}
      <div style={{
        position: 'absolute',
        top: -20,
        left: 0,
        fontSize: 10,
        color: 'var(--text-muted)',
        userSelect: 'none',
      }}>
        Page {pageNum}
      </div>

      {imgUrl ? (
        <div className="page-stage" style={{ position: 'relative', display: 'block', overflow: 'visible' }}>
          <img
            src={imgUrl}
            alt={`${doc.filename} page ${pageNum}`}
            onLoad={() => setImgLoaded(true)}
            style={{ display: 'block', width: '100%' }}
          />

          {(pageData?.lines || []).map((ln, idx) => (
            <React.Fragment key={idx}>
              <div
                className={`bbox-overlay${showAllBoxes ? ' bbox-ocr-line' : ''}`}
                title={ln.text}
                style={{
                  left: `${ln.bbox.x * 100}%`,
                  top: `${ln.bbox.y * 100}%`,
                  width: `${ln.bbox.w * 100}%`,
                  height: `${ln.bbox.h * 100}%`,
                  pointerEvents: (ln.words && ln.words.length > 0) ? 'none' : 'auto',
                  cursor: 'pointer',
                  background: showAllBoxes ? undefined : 'transparent',
                  border: showAllBoxes ? undefined : 'none',
                  zIndex: 1,
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  onClickOcrLine && onClickOcrLine(doc.id, pageNum, ln.bbox, ln.text, null, '');
                }}
              />
              {(ln.words || []).map((wb, wi) => {
                if (!wb?.bbox?.w) return null;
                return (
                  <div
                    key={`w-${wi}`}
                    className={`bbox-overlay${showAllBoxes ? ' bbox-ocr-word' : ''}`}
                    title={wb.text}
                    style={{
                      left: `${wb.bbox.x * 100}%`,
                      top: `${wb.bbox.y * 100}%`,
                      width: `${wb.bbox.w * 100}%`,
                      height: `${wb.bbox.h * 100}%`,
                      pointerEvents: 'auto',
                      cursor: 'pointer',
                      background: showAllBoxes ? 'rgba(99,179,237,0.08)' : 'transparent',
                      border: showAllBoxes ? '1px solid rgba(99,179,237,0.35)' : 'none',
                      zIndex: 2,
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onClickOcrLine && onClickOcrLine(doc.id, pageNum, ln.bbox, ln.text, wb.bbox, wb.text);
                    }}
                  />
                );
              })}
            </React.Fragment>
          ))}

          {searchHighlightBoxes.map((b, idx) => (
            <div
              key={`srch-${idx}`}
              className="bbox-overlay bbox-primary"
              style={{
                left: `${b.x * 100}%`,
                top: `${b.y * 100}%`,
                width: `${b.w * 100}%`,
                height: `${b.h * 100}%`,
              }}
            />
          ))}

          {activeBoxes.secondaries.map(({ field, bbox }) => (
            <div
              key={field}
              className="bbox-overlay bbox-secondary"
              style={{
                left: `${bbox.x * 100}%`,
                top: `${bbox.y * 100}%`,
                width: `${bbox.w * 100}%`,
                height: `${bbox.h * 100}%`,
              }}
            />
          ))}

          {activeBoxes.primary && activeBoxes.primary.w > 0 && (
            <div
              className="bbox-overlay bbox-primary"
              style={{
                left: `${activeBoxes.primary.x * 100}%`,
                top: `${activeBoxes.primary.y * 100}%`,
                width: `${activeBoxes.primary.w * 100}%`,
                height: `${activeBoxes.primary.h * 100}%`,
              }}
            >
              <div className="bbox-tag">{activeBoxes.tagText}</div>
            </div>
          )}
        </div>
      ) : (
        <div className="empty-state" style={{ minHeight: 200 }}>Loading page {pageNum}…</div>
      )}
    </div>
  );
}

export default function SourceViewer({
  doc,
  pageNumber,
  onPageChange,
  selection,
  onOpenWhiteDoc,
  onClickOcrLine,
}) {
  const [variant, setVariant] = useState('auto');
  const [zoomPct, setZoomPct] = useState(100);
  const [showAllBoxes, setShowAllBoxes] = useState(false);
  const [showRawText, setShowRawText] = useState(false);
  const [activeModeInfo, setActiveModeInfo] = useState({ label: 'Ready', cls: 'blue' });
  const [activePageData, setActivePageData] = useState(null);

  const scrollWrapRef = useRef(null);
  const pageRefs = useRef({});
  const observerRef = useRef(null);
  // prevent scroll-to feedback loop
  const scrollingProgrammatically = useRef(false);

  // drag-to-pan state
  const dragState = useRef(null);

  const handleMouseDown = useCallback((e) => {
    if (e.button !== 0) return;
    // Only activate pan when zoomed in enough that scrolling is possible
    const wrap = scrollWrapRef.current;
    if (!wrap) return;
    if (zoomPct <= 100 && wrap.scrollWidth <= wrap.clientWidth && wrap.scrollHeight <= wrap.clientHeight) return;
    dragState.current = {
      startX: e.clientX,
      startY: e.clientY,
      scrollLeft: wrap.scrollLeft,
      scrollTop: wrap.scrollTop,
      moved: false,
    };
    wrap.style.cursor = 'grabbing';
    e.preventDefault();
  }, []);

  const handleMouseMove = useCallback((e) => {
    if (!dragState.current) return;
    const wrap = scrollWrapRef.current;
    if (!wrap) return;
    const dx = e.clientX - dragState.current.startX;
    const dy = e.clientY - dragState.current.startY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragState.current.moved = true;
    wrap.scrollLeft = dragState.current.scrollLeft - dx;
    wrap.scrollTop = dragState.current.scrollTop - dy;
  }, []);

  const handleMouseUp = useCallback((e) => {
    if (!dragState.current) return;
    const wrap = scrollWrapRef.current;
    if (wrap) wrap.style.cursor = '';
    // Suppress the click event that follows if the user actually dragged
    if (dragState.current.moved) {
      const suppress = (ev) => { ev.stopPropagation(); ev.preventDefault(); };
      window.addEventListener('click', suppress, { capture: true, once: true });
    }
    dragState.current = null;
  }, []);

  const handleMouseLeave = useCallback(() => {
    if (!dragState.current) return;
    const wrap = scrollWrapRef.current;
    if (wrap) wrap.style.cursor = '';
    dragState.current = null;
  }, []);

  const totalPages = doc?.total_pages || 1;

  // Load active page metadata for toolbar display
  useEffect(() => {
    let cancelled = false;
    if (!doc || !pageNumber) return;
    const pageReady = doc.status === 'ready' || (doc.processed_pages || 0) >= pageNumber;
    if (!pageReady) return;
    (async () => {
      try {
        const detail = await api.getPageDetail(doc.id, pageNumber);
        if (!cancelled) {
          setActivePageData(detail.page);
          setActiveModeInfo(MODE_LABELS[detail.page?.mode] || { label: detail.page?.mode || 'Ready', cls: 'blue' });
        }
      } catch (e) {}
    })();
    return () => { cancelled = true; };
  }, [doc?.id, pageNumber, doc?.status, doc?.processed_pages]);

  // Set up IntersectionObserver to update pageNumber when user scrolls
  useEffect(() => {
    if (observerRef.current) observerRef.current.disconnect();
    const wrap = scrollWrapRef.current;
    if (!wrap) return;

    observerRef.current = new IntersectionObserver(
      (entries) => {
        if (scrollingProgrammatically.current) return;
        let best = null;
        let bestRatio = 0;
        for (const entry of entries) {
          if (entry.intersectionRatio > bestRatio) {
            bestRatio = entry.intersectionRatio;
            best = entry.target;
          }
        }
        if (best) {
          const pg = parseInt(best.dataset.page, 10);
          if (!isNaN(pg)) onPageChange(pg);
        }
      },
      { root: wrap, threshold: [0.1, 0.5, 0.9] }
    );

    // Observe all current page elements
    Object.values(pageRefs.current).forEach((el) => {
      if (el) observerRef.current.observe(el);
    });

    return () => observerRef.current?.disconnect();
  }, [doc?.id, totalPages, onPageChange]);

  // Register a page ref and observe it
  const setPageRef = useCallback((pageNum, el) => {
    pageRefs.current[pageNum] = el;
    if (el && observerRef.current) observerRef.current.observe(el);
  }, []);

  // Scroll to page when pageNumber changes externally (e.g. from clicking an entity)
  useEffect(() => {
    const el = pageRefs.current[pageNumber];
    if (!el || !scrollWrapRef.current) return;
    scrollingProgrammatically.current = true;
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    setTimeout(() => { scrollingProgrammatically.current = false; }, 800);
  }, [pageNumber, doc?.id]);

  // Auto-scroll to highlighted bbox within the active page
  useEffect(() => {
    const selPage = selection?.entity?.page_number || selection?.customPage;
    if (!selPage || selPage !== pageNumber) return;
    const targetBox = selection?.entity?.bbox || selection?.customBbox;
    if (!targetBox) return;
    const stageEl = pageRefs.current[pageNumber]?.querySelector('.page-stage');
    if (!stageEl || !scrollWrapRef.current) return;
    const wrap = scrollWrapRef.current;
    const sw = stageEl.clientWidth;
    const sh = stageEl.clientHeight;
    if (!sw || !sh) return;
    const cx = (targetBox.x + targetBox.w * 0.5) * sw;
    const cy = (targetBox.y + targetBox.h * 0.5) * sh;
    const stageTop = stageEl.getBoundingClientRect().top - wrap.getBoundingClientRect().top + wrap.scrollTop;
    wrap.scrollTo({
      left: Math.max(0, cx - wrap.clientWidth * 0.5),
      top: Math.max(0, stageTop + cy - wrap.clientHeight * 0.45),
      behavior: 'smooth',
    });
  }, [selection?.entity?.id, selection?.customBbox, pageNumber]);

  if (!doc) {
    return (
      <div className="viewer-pane">
        <div className="pane-header">
          <div className="pane-title">
            <FileSearch size={14} /> Source Provenance Viewer
          </div>
        </div>
        <div className="empty-state">
          <FileSearch size={34} style={{ opacity: 0.45, marginBottom: 10 }} />
          <div style={{ fontWeight: 600, color: 'var(--text)', marginBottom: 6 }}>
            Tap any entry to inspect its source
          </div>
          <div>
            Upload tax PDFs, ledgers, or blurry handwritten bills — or click{' '}
            <strong>Load Sample Tax Pack</strong> on the left to test live OCR &amp; matching.
          </div>
        </div>
      </div>
    );
  }

  const activeEnt =
    selection?.entity && selection.entity.doc_id === doc.id
      ? selection.entity
      : null;

  const cropSelection =
    activeEnt || (selection?.customBbox && selection.customDocId === doc.id && selection.customPage != null);

  return (
    <div className="viewer-pane">
      <div className="pane-header">
        <div className="pane-title" style={{ minWidth: 0 }}>
          <FileSearch size={14} />
          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {doc.filename}
          </span>
        </div>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
          Page {pageNumber} / {totalPages}
        </span>
      </div>

      <div className="viewer-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className={`badge ${activeModeInfo.cls}`}>{activeModeInfo.label}</span>
          {activePageData && (
            <span className="badge mono">
              Conf {Math.round((activePageData.mean_confidence || 0) * 100)}%
            </span>
          )}
          {activePageData && activePageData.mode !== 'digital_pdf' && (
            <span className="badge mono" title="Laplacian sharpness score">
              Blur {Math.round(activePageData.blur_score)}
            </span>
          )}
          {activePageData?.enhanced_used && (
            <button
              onClick={() => setVariant((v) => (v === 'original' ? 'auto' : 'original'))}
              style={{ padding: '4px 8px', fontSize: 11 }}
              title="Toggle between original blurry scan and deblurred enhanced view"
            >
              <Sparkles size={12} color="#f59e0b" />
              {variant === 'original' ? 'Viewing Original' : 'Viewing Enhanced'}
            </button>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <button
            onClick={() => setShowAllBoxes((s) => !s)}
            style={{
              padding: '4px 8px',
              fontSize: 11,
              borderColor: showAllBoxes ? 'var(--accent)' : undefined,
              color: showAllBoxes ? '#7dd3fc' : undefined,
            }}
          >
            <Layers size={12} /> OCR Boxes
          </button>
          <button
            onClick={() => setShowRawText((s) => !s)}
            style={{
              padding: '4px 8px',
              fontSize: 11,
              borderColor: showRawText ? 'var(--accent)' : undefined,
            }}
          >
            <Eye size={12} /> Text
          </button>
          <button onClick={() => setZoomPct((z) => Math.max(60, z - 20))} title="Zoom out">
            <ZoomOut size={12} />
          </button>
          <span className="mono" style={{ fontSize: 11, width: 38, textAlign: 'center' }}>
            {zoomPct}%
          </span>
          <button onClick={() => setZoomPct((z) => Math.min(220, z + 20))} title="Zoom in">
            <ZoomIn size={12} />
          </button>
        </div>
      </div>

      {showRawText && activePageData && (
        <div
          className="mono"
          style={{
            maxHeight: 170,
            overflow: 'auto',
            padding: '10px 14px',
            background: '#0d131f',
            borderBottom: '1px solid var(--border)',
            fontSize: 11.5,
            lineHeight: 1.5,
            whiteSpace: 'pre-wrap',
            color: '#cbd5e1',
          }}
        >
          {activePageData.raw_text || '(No text extracted on this page)'}
        </div>
      )}

      <div
        className="viewer-canvas-wrap"
        ref={scrollWrapRef}
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: zoomPct > 100 ? 'flex-start' : 'center',
          cursor: zoomPct > 100 ? 'grab' : 'default',
        }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseLeave}
      >
        {Array.from({ length: totalPages }, (_, i) => i + 1).map((pg) => (
          <PageLayer
            key={`${doc.id}-p${pg}`}
            doc={doc}
            pageNum={pg}
            zoomPct={zoomPct}
            variant={variant}
            showAllBoxes={showAllBoxes}
            selection={selection}
            onClickOcrLine={onClickOcrLine}
            pageRef={(el) => setPageRef(pg, el)}
            isActive={pg === pageNumber}
          />
        ))}
      </div>

      {cropSelection && (
        <CropStrip
          doc={doc}
          pageNumber={pageNumber}
          activeEnt={activeEnt}
          selection={selection}
          activePageData={activePageData}
        />
      )}
    </div>
  );
}

function CropStrip({ doc, pageNumber, activeEnt, selection, activePageData }) {
  const [cropUrl, setCropUrl] = useState('');

  useEffect(() => {
    let cancelled = false;
    // Always prefer the precise clicked bbox (word or line) for the crop image.
    // Use selection.customPage directly — not pageNumber — so multi-page docs work correctly.
    const hasCustomBbox =
      selection?.customBbox &&
      selection.customBbox.w > 0 &&
      selection.customDocId === doc?.id &&
      selection.customPage != null;

    if (hasCustomBbox) {
      (async () => {
        const url = await api.pageCropUrl(doc.id, selection.customPage, selection.customBbox);
        if (!cancelled) setCropUrl(url);
      })();
    } else if (activeEnt && activeEnt.doc_id === doc?.id) {
      (async () => {
        const url = await api.entityCropUrl(activeEnt.id, selection?.focusField || '');
        if (!cancelled) setCropUrl(url);
      })();
    } else {
      setCropUrl('');
    }
    return () => { cancelled = true; };
  }, [activeEnt?.id, selection?.focusField, selection?.customBbox, selection?.customDocId, selection?.customPage, doc?.id, pageNumber]);

  const tagText = activeEnt
    ? (activeEnt.ref_number || activeEnt.party_name || 'Entry')
    : (selection?.customLabel || 'Selected Word');

  return (
    <div className="proof-strip">
      {cropUrl && <img className="proof-crop" src={cropUrl} alt="Source crop" />}
      <div style={{ minWidth: 0, flex: 1 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className="badge amber">
            Source Proof • Page {activeEnt ? activeEnt.page_number : pageNumber}
          </span>
          <span className="badge blue">{tagText}</span>
          <span className="badge mono">
            Conf {Math.round(((activeEnt ? activeEnt.confidence : activePageData?.mean_confidence) || 0) * 100)}%
          </span>
        </div>
        <div
          className="mono"
          style={{
            marginTop: 5,
            fontSize: 11,
            color: 'var(--text-muted)',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
          title={activeEnt ? activeEnt.raw_snippet : selection?.customLineText}
        >
          {activeEnt ? activeEnt.raw_snippet : selection?.customLineText || tagText}
        </div>
      </div>
    </div>
  );
}
