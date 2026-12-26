# job-platform-ai-svc

Python FastAPI service of the Vietnam Job Platform (port 6000): scores a CV against a job, embeds text for search and answers a rule-based chat. Everything runs locally; no third-party AI API is called.

## Run

Prerequisites: `mise`, `tesseract-ocr` with the `eng` and `vie` languages, job-svc and auth-svc.

```bash
mise trust && mise install
mise run install
mise run models    # one-off model download (~235 MB) into ./models
JWT_METADATA_ADDRESS=http://localhost:5001/.well-known/openid-configuration \
JOB_SERVICE_URL=http://localhost:5002 mise run dev    # http://localhost:6000/health
```

## Test

```bash
mise run verify     # ruff + pytest, no model needed
mise run eval       # 240-pair ablation, needs the model and cached CV texts
mise run eval-grid  # full-grid fit, rewrites data/model_params.json
```

The CV texts are not committed; see [eval/REPORT.md](eval/REPORT.md).

## Configuration

| Variable | Purpose |
|----------|---------|
| `JWT_METADATA_ADDRESS` | auth-svc discovery URL. Required unless `DEV_AUTH_ENABLED=true` in Development. |
| `JOB_SERVICE_URL` | job-svc base URL. |
| `AI_INTERNAL_TOKEN_FOR_SEARCH` | search-svc bearer for `/api/internal/*`; required outside Development. |
| `AI_SCORING_SERVICE_TOKEN` | app-svc bearer for background scoring (optional). |

Optional variables: `app/config.py`. API and rules: [AGENTS.md](AGENTS.md).

## More

- [Full stack](https://github.com/dut-pbl6-2026/job-platform-infra#readme)
- [Scoring specification](https://github.com/dut-pbl6-2026/job-platform-docs/blob/main/docs/ai/resume-scoring.md)
