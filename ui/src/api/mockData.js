export const MOCK_PROFILE = {
  rows: 500, cols: 6,
  columns: [
    { name: 'id', dtype: 'int64', role: 'id', missing: 0, unique: 500 },
    { name: 'age', dtype: 'float64', role: 'feature', missing: 4, unique: 78 },
    { name: 'income', dtype: 'float64', role: 'feature', missing: 12, unique: 412 },
    { name: 'city', dtype: 'object', role: 'feature', missing: 0, unique: 14 },
    { name: 'signup_date', dtype: 'datetime64', role: 'timestamp', missing: 0, unique: 490 },
    { name: 'is_fraud', dtype: 'int64', role: 'label', missing: 0, unique: 2 },
  ],
  preview: Array.from({ length: 5 }, (_, i) => ({
    id: i + 1, age: 20 + i * 3, income: 30000 + i * 5000,
    city: ['Tehran', 'Shiraz', 'Mashhad', 'Tabriz', 'Isfahan'][i],
    signup_date: '2024-01-0' + (i + 1), is_fraud: i % 2,
  })),
};

export const MOCK_PREPARED = {
  kind: 'mixed',
  X_shape: [488, 12],
  rows_removed: 12,
  imputed_rows: 16,
  has_distance_matrix: true,
  steps: ['drop_duplicates', 'impute_numeric_mean', 'impute_cat_mode', 'encode_onehot', 'scale_standard', 'build_gower'],
  warnings: ['12 rows with >50% missing dropped'],
};

export const MOCK_ALGORITHMS = [
  {
    algorithm_id: 'mixed_lof',
    display_name: 'Mixed Local Outlier Factor',
    description: 'LOF on Gower distance matrix.',
    supported_kinds: ['mixed'],
    parameters: {
      n_neighbors: { type: 'int', default: 20, minimum: 2, maximum: 100, description: 'Neighbors count' },
      contamination: { type: 'float', default: 0.05, minimum: 0.001, maximum: 0.5, description: 'Expected anomaly ratio' },
    },
    requires_distance_matrix: true,
  },
  {
    algorithm_id: 'iforest',
    display_name: 'Isolation Forest',
    description: 'Isolation Forest on encoded features.',
    supported_kinds: ['numeric', 'mixed'],
    parameters: {
      n_estimators: { type: 'int', default: 100, minimum: 10 },
      contamination: { type: 'float', default: 0.05, minimum: 0.001, maximum: 0.5 },
    },
    requires_distance_matrix: false,
  },
];

export function buildMockDetectionResult(algorithm, params) {
  const scores = Array.from({ length: 488 }, () => Math.random());
  const labels = scores.map((s) => (s > 0.9 ? 1 : 0));
  const anomalies = labels.reduce((a, b) => a + b, 0);
  const records = scores.map((s, i) => ({
    row_id: i + 1,
    score: +s.toFixed(4),
    label: labels[i],
    city: ['Tehran', 'Shiraz', 'Mashhad', 'Tabriz', 'Isfahan'][i % 5],
    age: 20 + (i % 40),
    timestamp: `2024-01-${String((i % 28) + 1).padStart(2, '0')}`,
  }));
  return {
    records,
    summary: {
      total_samples: records.length,
      anomaly_count: anomalies,
      normal_count: records.length - anomalies,
      anomaly_ratio: anomalies / records.length,
    },
    algorithm,
    params,
    metrics: { precision: 0.87, recall: 0.79, f1: 0.83, roc_auc: 0.91 },
    metadata: { duration_ms: 1234 },
    warnings: [],
  };
}