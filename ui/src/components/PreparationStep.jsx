import { useState } from 'react';
import { runPreparation } from '../api/adapter';

export default function PreparationStep({ profile, roles, onDone, onBack }) {
  const [config, setConfig] = useState({
    numeric_impute: 'mean',
    categorical_impute: 'mode',
    scaling: 'standard',
    encoding: 'onehot',
    build_gower: true,
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function run() {
    setBusy(true); setError(null);
    try { onDone(await runPreparation(profile, roles, config)); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  const field = (label, key, options) => (
    <label className="field">
      <span>{label}</span>
      <select value={config[key]} onChange={(e) => setConfig({ ...config, [key]: e.target.value })}>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );

  return (
    <section className="card">
      <h2>Data Preparation</h2>
      <p className="muted">These settings are forwarded to the Pipeline. UI does not process data.</p>

      <div className="grid">
        {field('Numeric Impute', 'numeric_impute', ['mean', 'median', 'drop'])}
        {field('Categorical Impute', 'categorical_impute', ['mode', 'drop', 'constant'])}
        {field('Scaling', 'scaling', ['standard', 'minmax', 'none'])}
        {field('Encoding', 'encoding', ['onehot', 'ordinal', 'target'])}
      </div>

      <label className="check">
        <input type="checkbox" checked={config.build_gower}
          onChange={(e) => setConfig({ ...config, build_gower: e.target.checked })} />
        Build Gower distance matrix (Mixed data)
      </label>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="actions">
        <button className="btn" onClick={onBack}>Back</button>
        <button className="btn btn-primary" disabled={busy} onClick={run}>
          {busy ? 'Preparing…' : 'Run Preparation'}
        </button>
      </div>
    </section>
  );
}