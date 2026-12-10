import { useMemo, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
  PieChart, Pie, Cell, Legend,
} from 'recharts';

export default function ResultsStep({ result, onRestart }) {
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const [pageSize] = useState(20);

  const filtered = useMemo(() => {
    return result.records
      .filter((r) => filter === 'all' || (filter === 'anomaly' && r.label === 1) || (filter === 'normal' && r.label === 0))
      .filter((r) => !query || JSON.stringify(r).toLowerCase().includes(query.toLowerCase()));
  }, [result.records, filter, query]);

  const pageRows = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const totalPages = Math.ceil(filtered.length / pageSize);

  const summary = result.summary;
  const pieData = [
    { name: 'Normal', value: summary.normal_count },
    { name: 'Anomaly', value: summary.anomaly_count },
  ];
  const scoreDist = useMemo(() => {
    const scores = result.records
      .map((r) => Number(r.score))
      .filter(Number.isFinite);

    if (scores.length === 0) return [];

    const min = Math.min(...scores);
    const max = Math.max(...scores);
    const binCount = 10;

    // تمام امتیازها یکسان هستند.
    if (min === max) {
      return [{ bin: min.toFixed(3), count: scores.length }];
    }

    const binWidth = (max - min) / binCount;

    const bins = Array.from({ length: binCount }, (_, i) => {
      const lower = min + i * binWidth;
      const upper = min + (i + 1) * binWidth;

      return {
        bin: `${lower.toFixed(2)} - ${upper.toFixed(2)}`,
        count: 0,
      };
    });

    scores.forEach((score) => {
      const index = Math.min(
        binCount - 1,
        Math.max(0, Math.floor((score - min) / binWidth))
      );

      bins[index].count++;
    });

    return bins;
  }, [result.records]);

  return (
    <section className="card">
      <h2>Results</h2>

      <div className="stats">
        <div className="stat"><span>Total</span><b>{summary.total_samples}</b></div>
        <div className="stat"><span>Anomalies</span><b className="red">{summary.anomaly_count}</b></div>
        <div className="stat"><span>Normal</span><b className="green">{summary.normal_count}</b></div>
        <div className="stat"><span>Ratio</span><b>{(summary.anomaly_ratio * 100).toFixed(2)}%</b></div>
        <div className="stat"><span>Algorithm</span><b>{result.algorithm}</b></div>
      </div>

      <div className="charts">
        <div className="chart">
          <h4>Normal vs Anomaly</h4>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={50} outerRadius={80}>
                {pieData.map((_, i) => <Cell key={i} fill={i === 0 ? '#22c55e' : '#ef4444'} />)}
              </Pie>
              <Tooltip /><Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div className="chart">
          <h4>Score Distribution</h4>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={scoreDist}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="bin" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="count" fill="#6366f1" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {result.metrics && (
        <div className="metrics">
          <h3>Evaluation Metrics</h3>
          <div className="stats">
            {Object.entries(result.metrics).map(([k, v]) => (
              <div key={k} className="stat"><span>{k}</span><b>{v.toFixed(3)}</b></div>
            ))}
          </div>
        </div>
      )}

      <div className="filters">
        <select value={filter} onChange={(e) => { setFilter(e.target.value); setPage(0); }}>
          <option value="all">All</option>
          <option value="anomaly">Anomaly only</option>
          <option value="normal">Normal only</option>
        </select>
        <input placeholder="Search…" value={query}
          onChange={(e) => { setQuery(e.target.value); setPage(0); }} />
      </div>

      <table className="table">
        <thead>
          <tr><th>Row ID</th><th>Score</th><th>Label</th><th>City</th><th>Age</th><th>Timestamp</th></tr>
        </thead>
        <tbody>
          {pageRows.map((r) => (
            <tr key={r.row_id} className={r.label === 1 ? 'row-anomaly' : ''}>
              <td>{r.row_id === -1 ? <em>synthetic</em> : r.row_id}</td>
              <td>{r.score.toFixed(4)}</td>
              <td>{r.label === 1 ? <b className="red">Anomaly</b> : 'Normal'}</td>
              <td>{r.city}</td>
              <td>{r.age}</td>
              <td>{r.timestamp}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <div className="pagination">
        <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button>
        <span>Page {page + 1} / {totalPages || 1}</span>
        <button className="btn" disabled={page >= totalPages - 1} onClick={() => setPage(page + 1)}>Next</button>
      </div>

      <div className="actions">
        <button className="btn" onClick={onRestart}>Start New Analysis</button>
      </div>
    </section>
  );
}