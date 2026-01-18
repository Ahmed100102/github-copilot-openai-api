import json
import httpx
import streamlit as st

st.set_page_config(page_title="Copilot OpenAI-Compatible API Tester", layout="wide")

st.title("Copilot OpenAI-Compatible API Tester")

with st.sidebar:
    st.header("Connection")
    base_url = st.text_input("Base URL", value="http://127.0.0.1:8000")
    api_key = st.text_input("Authorization Bearer Token (optional)", type="password")
    st.markdown("Examples:\n- http://127.0.0.1:8000\n- http://localhost:8000")

headers = {}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"


st.subheader("Models")
col1, col2 = st.columns([1, 3])

with col1:
    if st.button("Fetch /v1/models"):
        try:
            resp = httpx.get(f"{base_url}/v1/models", headers=headers, timeout=30)
            st.session_state["models_response"] = (resp.status_code, resp.json())
        except Exception as e:
            st.session_state["models_response"] = ("error", str(e))

with col2:
    models_response = st.session_state.get("models_response")
    if models_response:
        st.write(models_response[0])
        st.json(models_response[1])


st.subheader("Chat Completions")

model = st.text_input("Model", value="github_copilot/gpt-4o-mini")

system_prompt = st.text_area("System Prompt", value="You are a concise assistant.")
user_prompt = st.text_area("User Prompt", value="Say hi in one short sentence.")

colA, colB, colC = st.columns(3)
with colA:
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
with colB:
    max_tokens = st.number_input("Max Tokens", min_value=1, max_value=8192, value=256, step=1)
with colC:
    stream = st.toggle("Stream", value=False)


payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    "temperature": temperature,
    "max_tokens": max_tokens,
    "stream": stream,
}

if st.button("Send /v1/chat/completions"):
    try:
        if not stream:
            resp = httpx.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers, timeout=60)
            st.write(resp.status_code)
            st.json(resp.json())
        else:
            st.info("Streaming response (raw SSE data)")
            output_area = st.empty()
            collected = ""
            with httpx.Client(timeout=120) as client:
                with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        text = line
                        if line.startswith("data: "):
                            data = line[len("data: "):]
                            if data.strip() == "[DONE]":
                                break
                            try:
                                parsed = json.loads(data)
                                delta = parsed.get("choices", [{}])[0].get("delta", {})
                                if "content" in delta:
                                    collected += delta["content"]
                                    output_area.markdown(collected)
                                    continue
                            except Exception:
                                pass
                        collected += text + "\n"
                        output_area.text(collected)
    except Exception as e:
        st.error(str(e))


st.subheader("Embeddings")
emb_model = st.text_input("Embeddings Model", value="github_copilot/text-embedding-3-small")
emb_input = st.text_area("Input", value="hello world")

if st.button("Send /v1/embeddings"):
    try:
        resp = httpx.post(
            f"{base_url}/v1/embeddings",
            json={"model": emb_model, "input": emb_input},
            headers=headers,
            timeout=60,
        )
        st.write(resp.status_code)
        st.json(resp.json())
    except Exception as e:
        st.error(str(e))
