backend:
	uvicorn anomalyinsight.api:app --reload --host 0.0.0.0 --port 8000
frontend:
	cd ui && npm run dev -- --host 0.0.0.0
