import React, { useState } from 'react';
import { Search } from 'lucide-react';
import { api } from '../api';

export default function SearchView({ documents, onJumpToPage }) {
  const [query, setQuery] = useState('');
  const [docId, setDocId] = useState('');
  const [results, setResults] = useState([]);
  const [searching, setSearching] = useState(false);

  const runSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      const res = await api.searchText(query.trim(), docId);
      setResults(res.results || []);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
      <div className="pane-header">
        <div className="pane-title">
          <Search size={14} /> Full-Text Search (Up to 1,000+ Pages)
        </div>
      </div>

      <form
        onSubmit={runSearch}
        style={{
          padding: '10px 14px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          gap: 8,
          background: 'var(--surface)',
        }}
      >
        <input
          style={{ flex: 1 }}
          placeholder="Search GSTIN, PAN, Invoice No, Party name, Section 194J..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select value={docId} onChange={(e) => setDocId(e.target.value)}>
          <option value="">All Documents</option>
          {documents.map((d) => (
            <option key={d.id} value={d.id}>
              {d.filename}
            </option>
          ))}
        </select>
        <button className="primary" type="submit" disabled={searching}>
          <Search size={13} /> {searching ? 'Searching...' : 'Search'}
        </button>
      </form>

      <div className="table-scroll" style={{ padding: 12 }}>
        {results.length === 0 ? (
          <div className="empty-state">
            Search across every page of every PDF and scanned image using the SQLite FTS5 index.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {results.map((hit, idx) => (
              <div
                key={`${hit.doc_id}-${hit.page_number}-${idx}`}
                className="doc-card"
                onClick={() => onJumpToPage(hit.doc_id, hit.page_number, query)}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <strong style={{ fontSize: 12.5 }}>{hit.filename}</strong>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <span className="badge blue mono">Page {hit.page_number}</span>
                    <span className="badge mono">
                      Conf {Math.round((hit.mean_confidence || 0) * 100)}%
                    </span>
                  </div>
                </div>
                <div
                  className="mono"
                  style={{ marginTop: 6, fontSize: 11.5, color: 'var(--text-muted)', lineHeight: 1.45 }}
                >
                  {hit.snippet}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
