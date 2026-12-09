import React, { useEffect, useState } from 'react';
import { Settings, ShieldCheck, Sparkles, X } from 'lucide-react';
import { api } from '../api';

export default function SettingsModal({ open, onClose, onSaved }) {
  const [form, setForm] = useState({
    local_vlm_enabled: true,
    local_vlm_model: 'mlx-community/Qwen3-VL-2B-Instruct-4bit',
    hybrid_ai_enabled: false,
    ai_provider: 'gemini',
    ai_api_key: '',
    ai_model: 'gemini-2.5-flash',
    ai_base_url: '',
    blur_threshold: 110,
    confidence_threshold: 0.75,
    ai_api_key_set: false,
    ai_api_key_masked: '',
  });
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    api.getSettings().then((s) => setForm((prev) => ({ ...prev, ...s }))).catch(() => {});
  }, [open]);

  if (!open) return null;

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    try {
      const saved = await api.updateSettings({
        local_vlm_enabled: form.local_vlm_enabled,
        local_vlm_model: form.local_vlm_model,
        hybrid_ai_enabled: form.hybrid_ai_enabled,
        ai_provider: form.ai_provider,
        ai_api_key: form.ai_api_key,
        ai_model: form.ai_model,
        ai_base_url: form.ai_base_url,
        blur_threshold: Number(form.blur_threshold),
        confidence_threshold: Number(form.confidence_threshold),
      });
      onSaved(saved);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="pane-header">
          <div className="pane-title">
            <Settings size={14} /> Hybrid OCR &amp; Privacy Settings
          </div>
          <button className="ghost" onClick={onClose}>
            <X size={14} />
          </button>
        </div>

        <form className="modal-body" onSubmit={handleSave}>
          <div
            style={{
              padding: 10,
              borderRadius: 8,
              border: '1px solid rgba(16, 185, 129, 0.35)',
              background: 'var(--surface-2)',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 10,
              }}
            >
              <div>
                <div style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                  <ShieldCheck size={14} color="#10b981" />
                  Built-In Local AI (Works 100% Free Without API Key)
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 3 }}>
                  Runs Vision-Language AI directly on your Mac GPU whenever handwriting or blur
                  needs deep reading. Zero API key or internet required.
                </div>
              </div>
              <input
                type="checkbox"
                checked={form.local_vlm_enabled}
                onChange={(e) => setForm({ ...form, local_vlm_enabled: e.target.checked })}
                style={{ width: 18, height: 18, cursor: 'pointer' }}
              />
            </div>

            {form.local_vlm_enabled && (
              <div className="form-row">
                <label>On-Device AI Model</label>
                <select
                  value={form.local_vlm_model}
                  onChange={(e) => setForm({ ...form, local_vlm_model: e.target.value })}
                >
                  <option value="mlx-community/Qwen3-VL-2B-Instruct-4bit">
                    Qwen3-VL-2B-4bit (Cached • Fast on 8GB Mac)
                  </option>
                  <option value="mlx-community/Qwen2.5-VL-3B-Instruct-4bit">
                    Qwen2.5-VL-3B-4bit (Downloads ~3.1 GB • Heavy RAM)
                  </option>
                </select>
              </div>
            )}
          </div>

          <div
            style={{
              padding: 10,
              borderRadius: 8,
              border: '1px solid var(--border)',
              background: 'var(--surface-2)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
            }}
          >
            <div>
              <div style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                <Sparkles size={14} color="#a78bfa" />
                Optional External Cloud API (Only if you supply a key)
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 3 }}>
                Leave OFF to keep everything 100% free and on-device without any API key.
              </div>
            </div>
            <input
              type="checkbox"
              checked={form.hybrid_ai_enabled}
              onChange={(e) => setForm({ ...form, hybrid_ai_enabled: e.target.checked })}
              style={{ width: 18, height: 18, cursor: 'pointer' }}
            />
          </div>

          {form.hybrid_ai_enabled && (
            <>
              <div className="form-row">
                <label>Vision AI Provider</label>
                <select
                  value={form.ai_provider}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      ai_provider: e.target.value,
                      ai_model:
                        e.target.value === 'gemini' ? 'gemini-2.5-flash' : 'gpt-4o-mini',
                    })
                  }
                >
                  <option value="gemini">Google Gemini Vision API</option>
                  <option value="openai_compatible">OpenAI-Compatible Vision API</option>
                </select>
              </div>

              <div className="form-row">
                <label>
                  API Key {form.ai_api_key_set ? `(saved: ${form.ai_api_key_masked})` : ''}
                </label>
                <input
                  type="password"
                  placeholder={
                    form.ai_api_key_set ? 'Leave blank to keep existing key' : 'Enter API key...'
                  }
                  value={form.ai_api_key}
                  onChange={(e) => setForm({ ...form, ai_api_key: e.target.value })}
                />
              </div>

              <div className="form-row">
                <label>Model Name</label>
                <input
                  value={form.ai_model}
                  onChange={(e) => setForm({ ...form, ai_model: e.target.value })}
                />
              </div>

              {form.ai_provider === 'openai_compatible' && (
                <div className="form-row">
                  <label>Base URL (optional, e.g. local Ollama / OpenRouter)</label>
                  <input
                    placeholder="https://api.openai.com/v1"
                    value={form.ai_base_url}
                    onChange={(e) => setForm({ ...form, ai_base_url: e.target.value })}
                  />
                </div>
              )}
            </>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <div className="form-row">
              <label>Auto-Enhance Blur Threshold ({form.blur_threshold})</label>
              <input
                type="number"
                step="5"
                value={form.blur_threshold}
                onChange={(e) => setForm({ ...form, blur_threshold: e.target.value })}
              />
            </div>
            <div className="form-row">
              <label>Low-Confidence Threshold ({form.confidence_threshold})</label>
              <input
                type="number"
                step="0.05"
                min="0.2"
                max="0.98"
                value={form.confidence_threshold}
                onChange={(e) => setForm({ ...form, confidence_threshold: e.target.value })}
              />
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 4 }}>
            <button type="button" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="primary" disabled={saving}>
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
