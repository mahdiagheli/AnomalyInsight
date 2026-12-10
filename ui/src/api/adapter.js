import { USE_MOCK, API_BASE } from './config';
import { MOCK_PROFILE, MOCK_PREPARED, MOCK_ALGORITHMS, buildMockDetectionResult } from './mockData';

const delay = (ms = 500) => new Promise((r) => setTimeout(r, ms));

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`API ${path} ${res.status}: ${text}`);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Public API used by UI. All Backend calls funnel through here.
// If USE_MOCK=true, no HTTP happens.
// ---------------------------------------------------------------------------

export async function uploadDataset(file) {
  if (USE_MOCK) { await delay(); return MOCK_PROFILE; }
  // Real: multipart upload -> returns profile
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch(`${API_BASE}/api/dataset/upload`, { method: 'POST', body: fd });
  if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
  return res.json();
}

export async function runPreparation(profile, roles, config) {
  if (USE_MOCK) { await delay(); return MOCK_PREPARED; }
  return request('/api/preparation/run', {
    method: 'POST',
    body: JSON.stringify({ dataset_id: profile.dataset_id, roles, config }),
  });
}

export async function listAlgorithms(kind) {
  if (USE_MOCK) { await delay(200); return MOCK_ALGORITHMS.filter((a) => a.supported_kinds.includes(kind)); }
  return request(`/api/detection/algorithms?kind=${encodeURIComponent(kind)}`);
}

export async function runDetection(prepared, algorithmId, params) {
  if (USE_MOCK) { await delay(800); return buildMockDetectionResult(algorithmId, params); }
  return request('/api/detection/run', {
    method: 'POST',
    body: JSON.stringify({ prepared_id: prepared.prepared_id, algorithm: algorithmId, params }),
  });
}