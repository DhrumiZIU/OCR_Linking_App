import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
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

export default function SourceViewer({
  doc,
  pageNumber,
  onPageChange,
  selection, // { entity, focusField, highlightQuery }
  onOpenWhiteDoc,
  onClickOcrLine, // (docId, pageNum, lineBbox, lineText) => void  — reverse navigation
}) {
  const [pageData, setPageData] = useState(null);
  const [imgUrl, setImgUrl] = useState('');
  const [cropUrl, setCropUrl] = useState('');
  const [variant, setVariant] = useState('auto');
  const [zoomPct, setZoomPct] = useState(100);
  const [showAllBoxes, setShowAllBoxes] = useState(false);
  const [showRawText, setShowRawText] = useState(false);
  const [jumpInput, setJumpInput] = useState(String(pageNumber || 1));
  const [imgLoadedSeq, setImgLoadedSeq] = useState(0);

  const scrollWrapRef = useRef(null);
  const stageRef = useRef(null);

  useEffect(() => {
    setJumpInput(String(pageNumber || 1));
  }, [pageNumber]);

  useEffect(() => {
    let cancelled = false;
    if (!doc || !pageNumber) {
      setPageData(null);
      setImgUrl('');
      return;
    }
    const pageReady =
      doc.status === 'ready' || (doc.processed_pages || 0) >= pageNumber;
    if (!pageReady) {
      setPageData(null);
      setImgUrl('');
      return;
    }
    (async () => {
      try {
        const [detail, url] = await Promise.all([
          api.getPageDetail(doc.id, pageNumber),
          api.pageImageUrl(doc.id, pageNumber, variant),
        ]);
        if (!cancelled) {
          setPageData(detail.page);
          setImgUrl(url);
        }
      } catch (e) {
        if (!cancelled) console.error(e);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [doc?.id, doc?.status, doc?.processed_pages, pageNumber, variant]);

  useEffect(() => {
    let cancelled = false;
    const ent = selection?.entity;
    if (ent && ent.doc_id === doc?.id && ent.page_number === pageNumber) {
      (async () => {
        const url = await api.entityCropUrl(ent.id, selection?.focusField || '');
        if (!cancelled) setCropUrl(url);
      })();
    } else if (
      selection?.customBbox &&
      selection.customBbox.w > 0 &&
      selection.customDocId === doc?.id &&
      selection.customPage === pageNumber
    ) {
      (async () => {
        const url = await api.pageCropUrl(doc.id, pageNumber, selection.customBbox);
        if (!cancelled) setCropUrl(url);
      })();
    } else {
      setCropUrl('');
    }
    return () => {
      cancelled = true;
    };
  }, [
    selection?.entity?.id,
    selection?.focusField,
    selection?.customBbox,
    selection?.customDocId,
    selection?.customPage,
    doc?.id,
    pageNumber,
  ]);

  const activeBoxes = useMemo(() => {
    if (
      selection?.customBbox &&
      selection.customDocId === doc?.id &&
      selection.customPage === pageNumber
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
    if (!ent || ent.doc_id !== doc?.id || ent.page_number !== pageNumber) {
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
  }, [selection, doc?.id, pageNumber]);

  const searchHighlightBoxes = useMemo(() => {
    const q = (selection?.highlightQuery || '').trim().toLowerCase();
    if (!q || !pageData?.lines) return [];
    const wordBoxes = [];
    for (const ln of pageData.lines) {
      if (!(ln.text || '').toLowerCase().includes(q)) continue;
      const matchingWords = (ln.words || []).filter((wb) =>
        String(wb.text || '').toLowerCase().includes(q)
      );
      if (matchingWords.length > 0) {
        matchingWords.forEach((wb) => wordBoxes.push(wb.bbox));
      } else {
        wordBoxes.push(ln.bbox);
      }
    }
    return wordBoxes;
  }, [selection?.highlightQuery, pageData?.lines]);

  // Smoothly auto-scroll container to center on the primary highlighted bounding box
  useEffect(() => {
    const targetBox = activeBoxes.primary || searchHighlightBoxes[0];
    if (!targetBox || !scrollWrapRef.current || !stageRef.current) return;
    const wrap = scrollWrapRef.current;
    const stage = stageRef.current;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    if (!sw || !sh) return;

    const cx = (targetBox.x + targetBox.w * 0.5) * sw;
    const cy = (targetBox.y + targetBox.h * 0.5) * sh;
    wrap.scrollTo({
      left: Math.max(0, cx - wrap.clientWidth * 0.5),
      top: Math.max(0, cy - wrap.clientHeight * 0.45),
      behavior: 'smooth',
    });
  }, [activeBoxes.primary, searchHighlightBoxes, imgLoadedSeq, zoomPct]);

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

  const totalPages = doc.total_pages || 1;
  const modeInfo = MODE_LABELS[pageData?.mode] || { label: pageData?.mode || 'Ready', cls: 'blue' };
  const activeEnt =
    selection?.entity && selection.entity.doc_id === doc.id && selection.entity.page_number === pageNumber
      ? selection.entity
      : null;

  return (
    <div className="viewer-pane">
      <div className="pane-header">
        <div className="pane-title" style={{ minWidth: 0 }}>
          <FileSearch size={14} />
          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {doc.filename}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            disabled={pageNumber <= 1}
            onClick={() => onPageChange(Math.max(1, pageNumber - 1))}
            title="Previous page"
          >
            <ChevronLeft size={13} />
          </button>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const n = parseInt(jumpInput, 10);
              if (!Number.isNaN(n)) {
                onPageChange(Math.max(1, Math.min(totalPages, n)));
              }
            }}
            style={{ display: 'flex', alignItems: 'center', gap: 4 }}
          >
            <input
              className="mono"
              style={{ width: 52, textAlign: 'center', padding: '4px 6px' }}
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
            />
            <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              / {totalPages}
            </span>
          </form>
          <button
            disabled={pageNumber >= totalPages}
            onClick={() => onPageChange(Math.min(totalPages, pageNumber + 1))}
            title="Next page"
          >
            <ChevronRight size={13} />
          </button>
        </div>
      </div>

      <div className="viewer-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className={`badge ${modeInfo.cls}`}>{modeInfo.label}</span>
          {pageData && (
            <span className="badge mono">
              Conf {Math.round((pageData.mean_confidence || 0) * 100)}%
            </span>
          )}
          {pageData && pageData.mode !== 'digital_pdf' && (
            <span className="badge mono" title="Laplacian sharpness score">
              Blur {Math.round(pageData.blur_score)}
            </span>
          )}
          {pageData?.enhanced_used && (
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
          {onOpenWhiteDoc && (
            <button
              onClick={onOpenWhiteDoc}
              style={{ padding: '4px 8px', fontSize: 11 }}
              title="Open all extracted text on a clean blank white page"
            >
              White Doc
            </button>
          )}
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

      {showRawText && pageData && (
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
          {pageData.raw_text || '(No text extracted on this page)'}
        </div>
      )}

      <div className="viewer-canvas-wrap" ref={scrollWrapRef}>
        {imgUrl ? (
          <div
            className="page-stage"
            ref={stageRef}
            style={{ width: `${zoomPct}%`, maxWidth: zoomPct === 100 ? '96%' : 'none' }}
          >
            <img
              src={imgUrl}
              alt={`${doc.filename} page ${pageNumber}`}
              onLoad={() => setImgLoadedSeq((n) => n + 1)}
            />

            {(pageData?.lines || []).map((ln, idx) => (
                <React.Fragment key={idx}>
                  {/* Line-level overlay — only active when no word data available */}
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
                      onClickOcrLine && onClickOcrLine(doc.id, pageNumber, ln.bbox, ln.text, null, '');
                    }}
                  />
                  {/* Word-level overlays for precise click-to-word navigation */}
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
                          onClickOcrLine && onClickOcrLine(doc.id, pageNumber, ln.bbox, ln.text, wb.bbox, wb.text);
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
          <div className="empty-state">Loading page {pageNumber}...</div>
        )}
      </div>

      {(activeEnt || (selection?.customBbox && selection.customDocId === doc.id && selection.customPage === pageNumber)) && (
        <div className="proof-strip">
          {cropUrl && <img className="proof-crop" src={cropUrl} alt="Source crop" />}
          <div style={{ minWidth: 0, flex: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span className="badge amber">
                Source Proof • Page {activeEnt ? activeEnt.page_number : pageNumber}
              </span>
              <span className="badge blue">
                {activeBoxes.tagText}
              </span>
              <span className="badge mono">
                Conf {Math.round(((activeEnt ? activeEnt.confidence : pageData?.mean_confidence) || 0) * 100)}%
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
              {activeEnt ? activeEnt.raw_snippet : selection?.customLineText || activeBoxes.tagText}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
