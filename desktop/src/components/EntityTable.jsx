import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Filter, Search, Table } from 'lucide-react';
import { formatINR } from '../api';

export default function EntityTable({
  entities,
  activeDoc,
  selection,
  onSelectEntity,
}) {
  const [filterText, setFilterText] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('all');
  const selectedRowRef = useRef(null);

  // Scroll the selected row into view whenever the selection changes (reverse navigation)
  useEffect(() => {
    if (selectedRowRef.current) {
      selectedRowRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [selection?.entity?.id]);

  const filtered = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    return entities.filter((e) => {
      if (categoryFilter !== 'all' && e.category !== categoryFilter) return false;
      if (!q) return true;
      return (
        (e.party_name || '').toLowerCase().includes(q) ||
        (e.ref_number || '').toLowerCase().includes(q) ||
        (e.gstin || '').toLowerCase().includes(q) ||
        (e.pan || '').toLowerCase().includes(q) ||
        (e.tan || '').toLowerCase().includes(q) ||
        (e.raw_snippet || '').toLowerCase().includes(q) ||
        String(e.page_number) === q
      );
    });
  }, [entities, filterText, categoryFilter]);

  const totalSum = useMemo(
    () => filtered.reduce((acc, e) => acc + (Number(e.total_amount) || 0), 0),
    [filtered]
  );

  const taxSum = useMemo(
    () => filtered.reduce((acc, e) => acc + (Number(e.tax_amount) || 0), 0),
    [filtered]
  );

  const isFieldActive = (entId, field) =>
    selection?.entity?.id === entId && selection?.focusField === field;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
      <div className="pane-header">
        <div className="pane-title">
          <Table size={14} />
          Extracted Entries ({filtered.length})
          {activeDoc ? ` • ${activeDoc.filename}` : ' • All Docs'}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Total: <strong style={{ color: '#e8eef7' }}>{formatINR(totalSum)}</strong>
          </span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Tax/TDS: <strong style={{ color: '#7dd3fc' }}>{formatINR(taxSum)}</strong>
          </span>
        </div>
      </div>

      <div
        style={{
          padding: '8px 12px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          background: 'var(--surface)',
        }}
      >
        <div style={{ position: 'relative', flex: 1 }}>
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
            placeholder="Filter by party, GSTIN, PAN, TAN, invoice no, or page..."
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
          />
        </div>
        <Filter size={13} color="var(--text-dim)" />
        <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)}>
          <option value="all">All Categories</option>
          <option value="tds_deduction">TDS Deduction</option>
          <option value="gst_invoice">GST Invoice / Bill</option>
          <option value="ledger_entry">Ledger Entry</option>
          <option value="tax_challan">Tax Challan</option>
          <option value="income_summary">ITR / Summary</option>
          <option value="bank_txn">Bank Txn</option>
          <option value="general_field">Notes / General Line</option>
        </select>
      </div>

      {filtered.length === 0 ? (
        <div className="empty-state">
          <div style={{ fontWeight: 600, color: 'var(--text)', marginBottom: 6 }}>
            No extracted entries yet
          </div>
          <div>
            Upload a document or select a processed document on the left. Tap any extracted value
            to highlight its exact location on the page.
          </div>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Pg</th>
                <th>Party / Deductor</th>
                <th>Ref &amp; Date</th>
                <th>Tax ID</th>
                <th style={{ textAlign: 'right' }}>Taxable</th>
                <th style={{ textAlign: 'right' }}>Tax / TDS</th>
                <th style={{ textAlign: 'right' }}>Total</th>
                <th>OCR</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((ent) => {
                const isSelected = selection?.entity?.id === ent.id;
                const taxId = ent.gstin || ent.pan || ent.tan || '';
                const taxField = ent.gstin ? 'gstin' : ent.pan ? 'pan' : 'tan';

                return (
                  <tr
                    key={ent.id}
                    ref={isSelected ? selectedRowRef : null}
                    className={isSelected ? 'selected-row' : ''}
                    onClick={() => onSelectEntity(ent, 'total_amount')}
                  >
                    <td className="mono" style={{ color: 'var(--text-muted)', fontSize: 11 }}>
                      p.{ent.page_number}
                    </td>
                    <td style={{ maxWidth: 165 }}>
                      <span
                        className={`field-chip ${isFieldActive(ent.id, 'party_name') ? 'active-field' : ''}`}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          onSelectEntity(ent, 'party_name');
                        }}
                      >
                        {ent.party_name || <span style={{ color: 'var(--text-dim)' }}>—</span>}
                      </span>
                      {ent.tds_section && (
                        <span className="badge blue" style={{ marginLeft: 4 }}>
                          {ent.tds_section}
                        </span>
                      )}
                    </td>
                    <td>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 2, alignItems: 'flex-start' }}>
                        {ent.ref_number ? (
                          <span
                            className={`field-chip mono ${
                              isFieldActive(ent.id, 'ref_number') ? 'active-field' : ''
                            }`}
                            style={{ fontSize: 11, whiteSpace: 'nowrap' }}
                            onClick={(ev) => {
                              ev.stopPropagation();
                              onSelectEntity(ent, 'ref_number');
                            }}
                          >
                            {ent.ref_number}
                          </span>
                        ) : (
                          <span style={{ color: 'var(--text-dim)', fontSize: 11 }}>—</span>
                        )}
                        {ent.doc_date && (
                          <span
                            className={`field-chip mono ${
                              isFieldActive(ent.id, 'doc_date') ? 'active-field' : ''
                            }`}
                            style={{ fontSize: 10.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}
                            onClick={(ev) => {
                              ev.stopPropagation();
                              onSelectEntity(ent, 'doc_date');
                            }}
                          >
                            {ent.doc_date}
                          </span>
                        )}
                      </div>
                    </td>
                    <td>
                      {taxId ? (
                        <span
                          className={`field-chip mono ${
                            isFieldActive(ent.id, taxField) ? 'active-field' : ''
                          }`}
                          style={{ fontSize: 10.5, whiteSpace: 'nowrap' }}
                          onClick={(ev) => {
                            ev.stopPropagation();
                            onSelectEntity(ent, taxField);
                          }}
                        >
                          {taxId}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-dim)' }}>—</span>
                      )}
                    </td>
                    <td className="num" style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      {ent.taxable_amount != null ? (
                        <span
                          className={`field-chip mono ${
                            isFieldActive(ent.id, 'taxable_amount') ? 'active-field' : ''
                          }`}
                          style={{ fontSize: 11 }}
                          onClick={(ev) => {
                            ev.stopPropagation();
                            onSelectEntity(ent, 'taxable_amount');
                          }}
                        >
                          {formatINR(ent.taxable_amount)}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-dim)' }}>—</span>
                      )}
                    </td>
                    <td className="num" style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      {ent.tax_amount != null ? (
                        <span
                          className={`field-chip mono ${
                            isFieldActive(ent.id, 'tax_amount') ? 'active-field' : ''
                          }`}
                          style={{ color: '#7dd3fc', fontSize: 11 }}
                          onClick={(ev) => {
                            ev.stopPropagation();
                            onSelectEntity(ent, 'tax_amount');
                          }}
                        >
                          {formatINR(ent.tax_amount)}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-dim)' }}>—</span>
                      )}
                    </td>
                    <td className="num" style={{ textAlign: 'right', fontWeight: 700, whiteSpace: 'nowrap' }}>
                      {ent.total_amount != null ? (
                        <span
                          className={`field-chip mono ${
                            isFieldActive(ent.id, 'total_amount') ? 'active-field' : ''
                          }`}
                          style={{ fontSize: 11.5 }}
                          onClick={(ev) => {
                            ev.stopPropagation();
                            onSelectEntity(ent, 'total_amount');
                          }}
                        >
                          {formatINR(ent.total_amount)}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-dim)' }}>—</span>
                      )}
                    </td>
                    <td>
                      <span
                        className={`badge mono ${
                          ent.engine_used === 'vision_ocr_enhanced'
                            ? 'amber'
                            : ent.engine_used === 'hybrid_ai'
                            ? 'purple'
                            : ent.engine_used === 'digital_pdf'
                            ? 'green'
                            : 'blue'
                        }`}
                      >
                        {Math.round((ent.confidence || 0) * 100)}%
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
