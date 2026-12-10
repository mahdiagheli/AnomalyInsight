// true = Mock | false = Real API
export const USE_MOCK = (import.meta.env.VITE_USE_MOCK ?? 'true') === 'true';
export const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';