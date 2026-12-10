import { useState } from 'react';
import { uploadDataset } from '../api/adapter';

export default function UploadStep({ onDone }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [file, setFile] = useState(null);

  async function handleUpload() {
    if (!file) return;
    setBusy(true); setError(null);
    try { onDone(await uploadDataset(file)); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  return (
    <section className="card">
      <h2>Upload Dataset</h2>
      <p className="muted">CSV or Excel. In MOCK mode any file works.</p>

      <input type="file" accept=".csv,.xlsx,.xls"
        onChange={(e) => setFile(e.target.files?.[0] || null)} />

      {file && (
        <div className="file-info">
          <strong>{file.name}</strong> — {(file.size / 1024).toFixed(1)} KB
        </div>
      )}

      {error && <div className="alert alert-error">{error}</div>}

      <button className="btn btn-primary" disabled={!file || busy} onClick={handleUpload}>
        {busy ? 'Uploading…' : 'Load Dataset'}
      </button>
    </section>
  );
}