import { useEffect, useState } from 'react';
import { listAlgorithms, runDetection } from '../api/adapter';

export default function DetectionStep({ prepared, onDone, onBack }) {
  const [algorithms, setAlgorithms] = useState([]);
  const [selected, setSelected] = useState(null);
  const [params, setParams] = useState({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    listAlgorithms(prepared.kind).then(setAlgorithms).catch((e) => setError(e.message));
  }, [prepared.kind]);

  function selectAlgorithm(a) {
    // Skip if the algorithm needs Gower but not built
    if (a.requires_distance_matrix && !prepared.has_distance_matrix) {
      setError(`${a.display_name} requires a distance matrix which was not built.`);
      return;
    }
    setError(null);
    setSelected(a);
    const defaults = {};
    Object.entries(a.parameters || {}).forEach(([k, v]) => (defaults[k] = v.default));
    setParams(defaults);
  }

  async function run() {
    setBusy(true); setError(null);
    try { onDone(await runDetection(prepared, selected.algorithm_id, params)); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  return (
    <section className="card">
      <h2>Algorithm Selection</h2>
      <p className="muted">
        Detected kind: <b>{prepared.kind}</b> · Gower matrix: <b>{prepared.has_distance_matrix ? 'yes' : 'no'}</b>
      </p>

      <div className="algo-list">
        {algorithms.map((a) => {
          const disabled = a.requires_distance_matrix && !prepared.has_distance_matrix;
          return (
            <div key={a.algorithm_id}
              className={`algo ${selected?.algorithm_id === a.algorithm_id ? 'selected' : ''} ${disabled ? 'disabled' : ''}`}
              onClick={() => !disabled && selectAlgorithm(a)}>
              <div className="algo-title">{a.display_name}</div>
              <div className="algo-desc">{a.description}</div>
              {disabled && <div className="algo-warn">Needs distance matrix (not built)</div>}
            </div>
          );
        })}
      </div>

      {selected && (
        <div className="param-form">
          <h3>Parameters</h3>
          <div className="grid">
            {Object.entries(selected.parameters || {}).map(([key, p]) => (
              <label key={key} className="field">
                <span>{key} <small>({p.type})</small></span>
                <input type={p.type === 'int' || p.type === 'float' ? 'number' : 'text'}
                  value={params[key] ?? ''}
                  min={p.minimum} max={p.maximum}
                  step={p.type === 'float' ? '0.001' : '1'}
                  onChange={(e) => setParams({
                    ...params,
                    [key]: p.type === 'int' ? parseInt(e.target.value)
                         : p.type === 'float' ? parseFloat(e.target.value)
                         : e.target.value,
                  })} />
                {p.description && <small className="muted">{p.description}</small>}
              </label>
            ))}
          </div>
        </div>
      )}

      {error && <div className="alert alert-error">{error}</div>}

      <div className="actions">
        <button className="btn" onClick={onBack}>Back</button>
        <button className="btn btn-primary" disabled={!selected || busy} onClick={run}>
          {busy ? 'Running detection…' : 'Run Detection'}
        </button>
      </div>
    </section>
  );
}