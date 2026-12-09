let cachedApiBase = null;

export async function getApiBase() {
  if (cachedApiBase) return cachedApiBase;
  if (window.taxlensDesktop && typeof window.taxlensDesktop.getApiBase === 'function') {
    cachedApiBase = await window.taxlensDesktop.getApiBase();
    return cachedApiBase;
  }
  cachedApiBase = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:18765';
  return cachedApiBase;
}

async function apiFetch(path, options = {}) {
  const base = await getApiBase();
  const res = await fetch(`${base}${path}`, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => apiFetch('/api/health'),
  getSettings: () => apiFetch('/api/settings'),
  updateSettings: (body) =>
    apiFetch('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  listDocuments: () => apiFetch('/api/documents'),
  getDocument: (docId) => apiFetch(`/api/documents/${docId}`),
  deleteDocument: (docId) => apiFetch(`/api/documents/${docId}`, { method: 'DELETE' }),
  ingestPaths: (paths, docType) =>
    apiFetch('/api/documents/ingest-paths', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths, doc_type: docType }),
    }),
  uploadFiles: async (fileList, docType) => {
    const base = await getApiBase();
    const form = new FormData();
    form.append('doc_type', docType || 'auto');
    for (const file of fileList) {
      form.append('files', file);
    }
    const res = await fetch(`${base}/api/documents/upload`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },
  getPageDetail: (docId, pageNum) => apiFetch(`/api/documents/${docId}/pages/${pageNum}`),
  reocrPage: (docId, pageNum, engine = 'auto') =>
    apiFetch(`/api/documents/${docId}/pages/${pageNum}/reocr`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ engine }),
    }),
  rotatePage: (docId, pageNum, angle = 90) =>
    apiFetch(`/api/documents/${docId}/pages/${pageNum}/rotate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ angle }),
    }),
  listEntities: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.docId) qs.set('doc_id', params.docId);
    if (params.pageNumber) qs.set('page_number', String(params.pageNumber));
    if (params.search) qs.set('search', params.search);
    if (params.limit) qs.set('limit', String(params.limit));
    return apiFetch(`/api/entities?${qs.toString()}`);
  },
  searchText: (q, docId = '') => {
    const qs = new URLSearchParams({ q });
    if (docId) qs.set('doc_id', docId);
    return apiFetch(`/api/search?${qs.toString()}`);
  },
  reconcile: (sourceDocId, targetDocId, name = null) =>
    apiFetch('/api/reconcile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_doc_id: sourceDocId,
        target_doc_id: targetDocId,
        name,
      }),
    }),
  listReconciliations: () => apiFetch('/api/reconciliations'),
  getReconciliation: (reconId) => apiFetch(`/api/reconciliations/${reconId}`),
  seedDemo: () => apiFetch('/api/demo/seed', { method: 'POST' }),
  pageImageUrl: async (docId, pageNum, variant = 'auto') => {
    const base = await getApiBase();
    return `${base}/api/documents/${docId}/pages/${pageNum}/image?variant=${variant}&dpi=175`;
  },
  entityCropUrl: async (entityId, field = '') => {
    const base = await getApiBase();
    const q = field ? `?field=${encodeURIComponent(field)}` : '';
    return `${base}/api/entities/${entityId}/crop${q}`;
  },
  pageCropUrl: async (docId, pageNum, bbox) => {
    const base = await getApiBase();
    const qs = new URLSearchParams({
      x: String(bbox.x),
      y: String(bbox.y),
      w: String(bbox.w),
      h: String(bbox.h),
    });
    return `${base}/api/documents/${docId}/pages/${pageNum}/crop?${qs.toString()}`;
  },
  exportCsvUrl: async (reconId) => {
    const base = await getApiBase();
    return `${base}/api/reconciliations/${reconId}/export`;
  },
  getCleanSheet: (docId, pageFrom = 1, pageTo = 25, q = '') => {
    const qs = new URLSearchParams({
      page_from: String(pageFrom),
      page_to: String(pageTo),
    });
    if (q) qs.set('q', q);
    return apiFetch(`/api/documents/${docId}/sheet?${qs.toString()}`);
  },
  savePageText: (docId, pageNum, rawText) =>
    apiFetch(`/api/documents/${docId}/pages/${pageNum}/text`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ raw_text: rawText }),
    }),
  exportSheetUrl: async (docId, fmt = 'txt') => {
    const base = await getApiBase();
    return `${base}/api/documents/${docId}/sheet/export?fmt=${encodeURIComponent(fmt)}`;
  },
};

export function formatINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return '₹' + Number(val).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
