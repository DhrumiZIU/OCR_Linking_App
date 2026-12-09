import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Download,
  GitCompare,
  XCircle,
} from 'lucide-react';
import { api, formatINR } from '../api';

const STATUS_BADGE = {
  exact_match: { label: 'Exact Match', cls: 'green' },
  fuzzy_match: { label: 'OCR Fuzzy Match', cls: 'blue' },
  amount_mismatch: { label: 'Amount Mismatch', cls: 'rose' },
  missing_in_target: { label: 'Missing in Target', cls: 'amber' },
  missing_in_source: { label: 'Missing in Source', cls: 'amber' },
};

export default function ReconcileView({
  documents,
  activeRecon,
  onReconCreated,
  selection,
  onSelectEntity,
}) {
  const readyDocs = useMemo(
    () => documents.filter((d) => d.status === 'ready'),
    [documents]
  );

  const [sourceId, setSourceId] = useState('');
  const [targetId, setTargetId] = useState('');
  const [running, setRunning] = useState(false);
  const [statusFilter, setStatusFilter] = useState('all');
  const [recons, setRecons] = useState([]);

  useEffect(() => {
    api.listReconciliations().then((r) => setRecons(r.reconciliations || [])).catch(() => {});
  }, [activeRecon?.id]);

  useEffect(() => {
    if (readyDocs.length >= 2) {
      const resolvedSource =
        sourceId ||
        (
          readyDocs.find((d) => ['form_26as', 'ais', 'gstr_2b', 'itr'].includes(d.doc_type)) ||
          readyDocs[0]
        ).id;
      if (!sourceId) setSourceId(resolvedSource);

      if (!targetId || targetId === resolvedSource) {
        const ledgerDoc =
          readyDocs.find((d) => d.doc_type === 'ledger' && d.id !== resolvedSource) ||
          readyDocs.find(
            (d) =>
              ['bank_statement', 'invoice'].includes(d.doc_type) && d.id !== resolvedSource
          ) ||
          readyDocs.find((d) => d.id !== resolvedSource);
        if (ledgerDoc) setTargetId(ledgerDoc.id);
      }
    } else if (readyDocs.length === 1 && !sourceId) {
      setSourceId(readyDocs[0].id);
    }
  }, [readyDocs, sourceId, targetId]);

  const handleRun = async () => {
    if (!sourceId || !targetId) return;
    setRunning(true);
    try {
      const res = await api.reconcile(sourceId, targetId);
      onReconCreated(res.reconciliation);
    } catch (e) {
      alert(`Reconciliation failed: ${e.message}`);
    } finally {
      setRunning(false);
    }
  };

  const handleLoadRecon = async (id) => {
    if (!id) return;
    const res = await api.getReconciliation(id);
    onReconCreated(res.reconciliation);
  };

  const handleExport = async () => {
    if (!activeRecon) return;
    const url = await api.exportCsvUrl(activeRecon.id);
    const res = await fetch(url);
    const blob = await res.blob();
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = dlUrl;
    a.download = `reconciliation_${activeRecon.id.slice(0, 8)}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(dlUrl);
  };

  const filteredItems = useMemo(() => {
    if (!activeRecon?.items) return [];
    if (statusFilter === 'all') return activeRecon.items;
    if (statusFilter === 'mismatch') {
      return activeRecon.items.filter((it) => it.match_status === 'amount_mismatch');
    }
    if (statusFilter === 'missing') {
      return activeRecon.items.filter(
        (it) =>
          it.match_status === 'missing_in_target' || it.match_status === 'missing_in_source'
      );
    }
    return activeRecon.items.filter(
      (it) => it.match_status === 'exact_match' || it.match_status === 'fuzzy_match'
    );
  }, [activeRecon, statusFilter]);

  const stats = activeRecon?.stats || {};

  const renderEntityCard = (ent, sideLabel) => {
    if (!ent) {
      return (
        <div
          style={{
            padding: '8px 10px',
            borderRadius: 7,
            border: '1px dashed rgba(244, 63, 94, 0.35)',
            color: '#fda4af',
            fontSize: 11.5,
          }}
        >
          Not found in {sideLabel}
        </div>
      );
    }
    const isActive = selection?.entity?.id === ent.id;
    const taxId = ent.gstin || ent.pan || ent.tan || '';
    const taxField = ent.gstin ? 'gstin' : ent.pan ? 'pan' : 'tan';

    return (
      <div
        role="button"
        tabIndex={0}
        className={`recon-side-btn ${isActive ? 'active' : ''}`}
        onClick={() => onSelectEntity(ent, 'total_amount')}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%', gap: 6 }}>
          <span
            className="field-chip"
            style={{ fontWeight: 600, padding: '1px 4px', marginLeft: -4 }}
            onClick={(ev) => {
              ev.stopPropagation();
              onSelectEntity(ent, 'party_name');
            }}
          >
            {ent.party_name || ent.ref_number || 'Unnamed Entry'}
          </span>
          <span
            className="field-chip mono"
            style={{ fontWeight: 700, color: '#fde68a', padding: '1px 4px' }}
            onClick={(ev) => {
              ev.stopPropagation();
              onSelectEntity(ent, 'total_amount');
            }}
          >
            {formatINR(ent.total_amount)}
          </span>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 6,
            marginTop: 3,
            fontSize: 11,
            color: 'var(--text-muted)',
          }}
        >
          <span className="badge">p.{ent.page_number}</span>
          {ent.ref_number && (
            <span
              className="field-chip mono"
              style={{ padding: '1px 4px' }}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectEntity(ent, 'ref_number');
              }}
            >
              {ent.ref_number}
            </span>
          )}
          {taxId && (
            <span
              className="field-chip mono"
              style={{ padding: '1px 4px' }}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectEntity(ent, taxField);
              }}
            >
              {taxId}
            </span>
          )}
          {ent.doc_date && (
            <span
              className="field-chip mono"
              style={{ padding: '1px 4px' }}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectEntity(ent, 'doc_date');
              }}
            >
              {ent.doc_date}
            </span>
          )}
          {ent.tax_amount != null && (
            <span
              className="field-chip mono"
              style={{ padding: '1px 4px', color: '#7dd3fc' }}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectEntity(ent, 'tax_amount');
              }}
            >
              Tax: {formatINR(ent.tax_amount)}
            </span>
          )}
        </div>
      </div>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
      <div className="pane-header">
        <div className="pane-title">
          <GitCompare size={14} /> Cross-Document Tax &amp; Ledger Reconciliation
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {recons.length > 0 && (
            <select
              value={activeRecon?.id || ''}
              onChange={(e) => handleLoadRecon(e.target.value)}
              style={{ maxWidth: 220 }}
            >
              <option value="">Previous Runs...</option>
              {recons.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>
          )}
          {activeRecon && (
            <button onClick={handleExport}>
              <Download size={12} /> Export CSV
            </button>
          )}
        </div>
      </div>

      {/* Match Selector Bar */}
      <div
        style={{
          padding: '10px 14px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--surface)',
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ flex: 1, minWidth: 170 }}>
          <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>
            SOURCE (Tax Return / 26AS / GSTR-2B)
          </div>
          <select
            style={{ width: '100%' }}
            value={sourceId}
            onChange={(e) => setSourceId(e.target.value)}
          >
            <option value="">Select source doc...</option>
            {readyDocs.map((d) => (
              <option key={d.id} value={d.id}>
                {d.filename} ({d.entity_count} entries)
              </option>
            ))}
          </select>
        </div>

        <ArrowLeftRight size={15} color="var(--text-dim)" style={{ marginTop: 14 }} />

        <div style={{ flex: 1, minWidth: 170 }}>
          <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>
            TARGET (Tally Ledger / Bills / Bank)
          </div>
          <select
            style={{ width: '100%' }}
            value={targetId}
            onChange={(e) => setTargetId(e.target.value)}
          >
            <option value="">Select target doc...</option>
            {readyDocs.map((d) => (
              <option key={d.id} value={d.id}>
                {d.filename} ({d.entity_count} entries)
              </option>
            ))}
          </select>
        </div>

        <button
          className="primary"
          style={{ marginTop: 14 }}
          disabled={!sourceId || !targetId || sourceId === targetId || running}
          onClick={handleRun}
        >
          <GitCompare size={13} /> {running ? 'Matching...' : 'Run Match'}
        </button>
      </div>

      {!activeRecon ? (
        <div className="empty-state">
          <GitCompare size={34} style={{ opacity: 0.45, marginBottom: 10 }} />
          <div style={{ fontWeight: 600, color: 'var(--text)', marginBottom: 6 }}>
            Compare any two tax or ledger documents
          </div>
          <div>
            Select a Source and Target document above and click <strong>Run Match</strong>. Tapping
            any matched or mismatched value jumps right to its exact highlighted box on the page.
          </div>
        </div>
      ) : (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Exact Match</div>
              <div className="kpi-value num" style={{ color: '#34d399' }}>
                {stats.exact_match || 0}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">OCR Fuzzy</div>
              <div className="kpi-value num" style={{ color: '#7dd3fc' }}>
                {stats.fuzzy_match || 0}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Amt Mismatch</div>
              <div className="kpi-value num" style={{ color: '#fb7185' }}>
                {stats.amount_mismatch || 0}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Missing</div>
              <div className="kpi-value num" style={{ color: '#fbbf24' }}>
                {(stats.missing_in_target || 0) + (stats.missing_in_source || 0)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Net Variance</div>
              <div
                className="kpi-value mono"
                style={{
                  fontSize: 13.5,
                  marginTop: 5,
                  color: Math.abs(stats.net_variance || 0) > 1 ? '#fb7185' : '#34d399',
                }}
              >
                {formatINR(stats.net_variance || 0)}
              </div>
            </div>
          </div>

          <div
            style={{
              padding: '7px 14px',
              borderBottom: '1px solid var(--border)',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              background: 'var(--surface)',
            }}
          >
            {[
              ['all', `All (${activeRecon.items.length})`],
              ['mismatch', `Amount Mismatch (${stats.amount_mismatch || 0})`],
              [
                'missing',
                `Missing (${(stats.missing_in_target || 0) + (stats.missing_in_source || 0)})`,
              ],
              ['matched', `Matched (${(stats.exact_match || 0) + (stats.fuzzy_match || 0)})`],
            ].map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setStatusFilter(k)}
                style={{
                  padding: '4px 9px',
                  fontSize: 11.5,
                  background: statusFilter === k ? 'var(--surface-3)' : 'transparent',
                  borderColor: statusFilter === k ? 'var(--accent)' : 'var(--border)',
                }}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: '38%' }}>Source ({activeRecon.source_filename})</th>
                  <th style={{ width: '24%' }}>Status &amp; Audit Signal</th>
                  <th style={{ width: '38%' }}>Target ({activeRecon.target_filename})</th>
                </tr>
              </thead>
              <tbody>
                {filteredItems.map((it) => {
                  const badge = STATUS_BADGE[it.match_status] || {
                    label: it.match_status,
                    cls: 'blue',
                  };
                  return (
                    <tr key={it.id} style={{ cursor: 'default' }}>
                      <td>{renderEntityCard(it.source_entity, 'Source Doc')}</td>
                      <td>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                          <span className={`badge ${badge.cls}`} style={{ alignSelf: 'flex-start' }}>
                            {it.match_status === 'exact_match' && <CheckCircle2 size={10} />}
                            {it.match_status === 'amount_mismatch' && <AlertTriangle size={10} />}
                            {it.match_status.startsWith('missing') && <XCircle size={10} />}
                            {badge.label}
                          </span>
                          {it.match_status === 'amount_mismatch' && (
                            <span className="mono" style={{ fontSize: 11.5, color: '#fda4af', fontWeight: 700 }}>
                              Diff: {it.amount_diff > 0 ? '+' : ''}
                              {formatINR(it.amount_diff)}
                            </span>
                          )}
                          <div style={{ fontSize: 10.5, color: 'var(--text-muted)', lineHeight: 1.35 }}>
                            {(it.match_reasons || []).slice(0, 2).join(' • ')}
                          </div>
                        </div>
                      </td>
                      <td>{renderEntityCard(it.target_entity, 'Target Doc')}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
