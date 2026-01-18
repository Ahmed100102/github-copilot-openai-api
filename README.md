# GitHub Copilot OpenAI-Compatible API

OpenAI-compatible API wrapper for GitHub Copilot, plus a Streamlit tester UI.

## Install

```bash
pip install -r requirements.txt
```

## Run the API

```bash
python api.py
```

OpenAI-compatible endpoints are under `/v1`:

- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/embeddings`

## Authentication

The API uses GitHub Copilot credentials from the LLM plugin storage or env vars:

- `GH_COPILOT_TOKEN`
- `GITHUB_COPILOT_TOKEN`

You can also pass a token per request:

```bash
Authorization: Bearer <YOUR_COPILOT_TOKEN>
```

Device flow is available via:

- `POST /auth/login/device`
- `POST /auth/login/poll`

## Run the Streamlit Tester

```bash
streamlit run streamlit_app.py
```

The UI lets you test `/v1/models`, `/v1/chat/completions` (streaming too), and `/v1/embeddings`.
