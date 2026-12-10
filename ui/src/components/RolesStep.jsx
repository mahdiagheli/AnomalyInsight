const ROLE_OPTIONS = ['feature', 'label', 'timestamp', 'entity_id', 'id', 'ignore'];

export default function RolesStep({ profile, roles, setRoles, onBack, onNext }) {
  return (
    <section className="card">
      <h2>Dataset Preview & Column Roles</h2>
      <div className="stats">
        <div className="stat"><span>Rows</span><b>{profile.rows}</b></div>
        <div className="stat"><span>Columns</span><b>{profile.cols}</b></div>
      </div>

      <table className="table">
        <thead>
          <tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Role</th></tr>
        </thead>
        <tbody>
          {profile.columns.map((c) => (
            <tr key={c.name}>
              <td>{c.name}</td>
              <td><code>{c.dtype}</code></td>
              <td>{c.missing}</td>
              <td>{c.unique}</td>
              <td>
                <select value={roles[c.name]}
                  onChange={(e) => setRoles({ ...roles, [c.name]: e.target.value })}>
                  {ROLE_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                </select>
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <details className="preview">
        <summary>Preview (first rows)</summary>
        <pre>{JSON.stringify(profile.preview, null, 2)}</pre>
      </details>

      <div className="actions">
        <button className="btn" onClick={onBack}>Back</button>
        <button className="btn btn-primary" onClick={onNext}>Continue</button>
      </div>
    </section>
  );
}