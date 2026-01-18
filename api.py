"""
Flask API for GitHub Copilot LLM integration.

Run with: flask --app api run --host 0.0.0.0 --port 8000
Or: python api.py
"""

from flask import Flask, request, jsonify, Response
import json
import os
from datetime import datetime, timezone
import httpx

from llm_github_copilot import (
    GitHubCopilotAuthenticator,
    fetch_models_data,
    _fetch_models_data,
)

app = Flask(__name__)


def get_authenticator():
    """Get a GitHubCopilotAuthenticator instance."""
    return GitHubCopilotAuthenticator()


def _get_bearer_token_from_header() -> str | None:
    """Extract Bearer token from Authorization header if present."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip() or None
    return None


def _get_api_key(auth: GitHubCopilotAuthenticator) -> str:
    """Return API key from Authorization header or authenticator."""
    header_token = _get_bearer_token_from_header()
    if header_token:
        return header_token
    return auth.get_api_key()


def _openai_error(message: str, status_code: int, error_type: str = "invalid_request_error", param: str | None = None, code: str | None = None):
    """Return an OpenAI-compatible error response."""
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }
    return jsonify(payload), status_code


# --- Health Check ---
@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "healthy"})


# --- Authentication Endpoints ---
@app.route("/auth/status", methods=["GET"])
def auth_status():
    """
    Check GitHub Copilot authentication status.
    
    Query params:
        verbose: bool - Include detailed information (default: false)
    """
    verbose = request.args.get("verbose", "false").lower() == "true"
    auth = get_authenticator()
    is_authenticated = auth.has_valid_credentials()

    result = {
        "authenticated": is_authenticated,
        "api_key": {
            "valid": False,
            "expires_at": None,
        },
        "access_token": {
            "valid": False,
            "source": None,
        },
    }

    if is_authenticated:
        # Check API key status
        try:
            api_key_info = json.loads(auth.api_key_file.read_text())
            expires_at = api_key_info.get("expires_at", 0)
            if expires_at > datetime.now(timezone.utc).timestamp():
                result["api_key"]["valid"] = True
                result["api_key"]["expires_at"] = datetime.fromtimestamp(
                    expires_at, timezone.utc
                ).isoformat()
                if verbose:
                    result["api_key"]["token"] = api_key_info.get("token", "")
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass

        # Check access token source
        for env_var in ["GH_COPILOT_TOKEN", "GITHUB_COPILOT_TOKEN"]:
            if os.environ.get(env_var):
                result["access_token"]["valid"] = True
                result["access_token"]["source"] = f"env:{env_var}"
                if verbose:
                    result["access_token"]["token"] = os.environ.get(env_var)
                break
        else:
            try:
                import llm
                stored_token = llm.get_key(None, auth.ACCESS_TOKEN_KEY)
                if stored_token:
                    result["access_token"]["valid"] = True
                    result["access_token"]["source"] = "keystore"
                    if verbose:
                        result["access_token"]["token"] = stored_token
            except Exception:
                pass

        # Get user info if verbose
        if verbose:
            try:
                user_info = auth._get_github_user_info()
                if user_info:
                    result["user"] = {
                        "login": user_info.get("login"),
                        "name": user_info.get("name"),
                        "email": user_info.get("email"),
                    }
            except Exception:
                pass

    return jsonify(result)


@app.route("/auth/login/device", methods=["POST"])
def auth_login_device():
    """
    Initiate device code flow login.
    
    Returns the device code and verification URI for the user to complete
    authentication in their browser.
    """
    auth = get_authenticator()
    
    try:
        device_code_info = auth._get_device_code()
        return jsonify({
            "device_code": device_code_info["device_code"],
            "user_code": device_code_info["user_code"],
            "verification_uri": device_code_info["verification_uri"],
            "expires_in": device_code_info.get("expires_in", 900),
            "interval": device_code_info.get("interval", 5),
            "message": f"Please visit {device_code_info['verification_uri']} and enter code {device_code_info['user_code']}"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auth/login/poll", methods=["POST"])
def auth_login_poll():
    """
    Poll for access token after user completes device code authentication.
    
    Request body:
        device_code: str - The device code from /auth/login/device
        save: bool - Whether to save the tokens (default: true)
    """
    data = request.get_json() or {}
    device_code = data.get("device_code")
    save_tokens = data.get("save", True)
    
    if not device_code:
        return jsonify({"error": "device_code is required"}), 400
    
    auth = get_authenticator()
    
    try:
        # Single poll attempt
        client = httpx.Client()
        resp = client.post(
            auth.GITHUB_ACCESS_TOKEN_URL,
            headers=auth._get_github_headers(),
            json={
                "client_id": auth.GITHUB_CLIENT_ID,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=30,
        )
        resp.raise_for_status()
        resp_json = resp.json()
        
        if "access_token" in resp_json:
            access_token = resp_json["access_token"]
            
            # Get the API key
            api_key_info = auth._refresh_api_key(access_token_override=access_token)
            
            if save_tokens:
                # Save access token to LLM key storage
                import llm
                keys_path = llm.user_dir() / "keys.json"
                current_keys = {}
                if keys_path.exists():
                    try:
                        current_keys = json.loads(keys_path.read_text())
                        if not isinstance(current_keys, dict):
                            current_keys = {}
                    except json.JSONDecodeError:
                        current_keys = {}
                
                current_keys[auth.ACCESS_TOKEN_KEY] = access_token
                keys_path.parent.mkdir(parents=True, exist_ok=True)
                keys_path.write_text(json.dumps(current_keys, indent=2) + "\n")
                
                # Save API key
                auth.api_key_file.write_text(json.dumps(api_key_info), encoding="utf-8")
                auth.api_key_file.chmod(0o600)
            
            return jsonify({
                "status": "authenticated",
                "access_token": access_token if not save_tokens else "[saved]",
                "api_key": api_key_info.get("token") if not save_tokens else "[saved]",
                "api_key_expires_at": datetime.fromtimestamp(
                    api_key_info.get("expires_at", 0), timezone.utc
                ).isoformat() if api_key_info.get("expires_at") else None,
            })
        elif resp_json.get("error") == "authorization_pending":
            return jsonify({
                "status": "pending",
                "message": "Waiting for user authorization"
            }), 202
        else:
            error_msg = resp_json.get("error_description", resp_json.get("error", "Unknown error"))
            return jsonify({"error": error_msg}), 400
            
    except httpx.HTTPStatusError as e:
        return jsonify({"error": f"HTTP error {e.response.status_code}: {e.response.text}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auth/refresh", methods=["POST"])
def auth_refresh():
    """Force refresh the GitHub Copilot API key."""
    auth = get_authenticator()
    
    if not auth.has_valid_credentials():
        return jsonify({"error": "Authentication required. Complete login first."}), 401
    
    try:
        api_key_info = auth._refresh_api_key()
        auth.api_key_file.write_text(json.dumps(api_key_info), encoding="utf-8")
        auth.api_key_file.chmod(0o600)
        
        return jsonify({
            "success": True,
            "expires_at": datetime.fromtimestamp(
                api_key_info.get("expires_at", 0), timezone.utc
            ).isoformat() if api_key_info.get("expires_at") else None,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auth/logout", methods=["POST"])
def auth_logout():
    """Remove GitHub Copilot authentication credentials."""
    auth = get_authenticator()
    removed = []
    
    # Remove access token from LLM key storage
    try:
        import llm
        keys_path = llm.user_dir() / "keys.json"
        if keys_path.exists():
            current_keys = json.loads(keys_path.read_text())
            if isinstance(current_keys, dict) and auth.ACCESS_TOKEN_KEY in current_keys:
                del current_keys[auth.ACCESS_TOKEN_KEY]
                keys_path.write_text(json.dumps(current_keys, indent=2) + "\n")
                removed.append("access_token")
    except Exception as e:
        return jsonify({"error": f"Error removing access token: {str(e)}"}), 500
    
    # Remove API key file
    if auth.api_key_file.exists():
        auth.api_key_file.unlink()
        removed.append("api_key")
    
    return jsonify({
        "success": True,
        "removed": removed,
    })


# --- Models Endpoints ---
@app.route("/models", methods=["GET"])
def list_models():
    """
    List available GitHub Copilot models.
    
    Query params:
        raw: bool - Return raw API response (default: false)
    """
    raw = request.args.get("raw", "false").lower() == "true"
    auth = get_authenticator()
    
    if not auth.has_valid_credentials():
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        models_data = fetch_models_data(auth)
        
        if raw:
            return jsonify(models_data)
        
        # Format models for easier consumption
        models = []
        for model in models_data.get("data", []):
            capabilities = model.get("capabilities", {})
            limits = capabilities.get("limits", {})
            supports = capabilities.get("supports", {})
            
            models.append({
                "id": f"github_copilot/{model.get('id')}",
                "name": model.get("name"),
                "vendor": model.get("vendor"),
                "version": model.get("version"),
                "family": capabilities.get("family"),
                "context_length": limits.get("max_context_window_tokens"),
                "max_output_tokens": limits.get("max_output_tokens"),
                "capabilities": {
                    "streaming": supports.get("streaming", False),
                    "tool_calls": supports.get("tool_calls", False),
                    "structured_outputs": supports.get("structured_outputs", False),
                }
            })
        
        return jsonify({"models": models})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/models/<path:model_id>", methods=["GET"])
def get_model(model_id):
    """Get details for a specific model."""
    auth = get_authenticator()
    
    if not auth.has_valid_credentials():
        return jsonify({"error": "Authentication required"}), 401
    
    # Strip prefix if provided
    if model_id.startswith("github_copilot/"):
        model_id = model_id[len("github_copilot/"):]
    
    try:
        models_data = fetch_models_data(auth)
        
        for model in models_data.get("data", []):
            if model.get("id") == model_id:
                return jsonify(model)
        
        return jsonify({"error": f"Model '{model_id}' not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- OpenAI-compatible Models Endpoint ---
@app.route("/v1/models", methods=["GET"])
def list_models_openai():
    """List models in OpenAI-compatible format."""
    auth = get_authenticator()

    if not auth.has_valid_credentials() and not _get_bearer_token_from_header():
        return _openai_error("Authentication required", 401, error_type="authentication_error")

    try:
        models_data = fetch_models_data(auth)

        data = []
        for model in models_data.get("data", []):
            model_id = f"github_copilot/{model.get('id')}"
            data.append({
                "id": model_id,
                "object": "model",
                "owned_by": model.get("vendor", "github_copilot"),
            })

        return jsonify({"object": "list", "data": data})
    except Exception as e:
        return _openai_error(str(e), 500, error_type="server_error")


# --- Chat Completions Endpoint (OpenAI-compatible) ---
def _handle_chat_completions(openai_format: bool = False):
    """
    Send a chat completion request (OpenAI-compatible endpoint).
    
    Request body:
        model: str - Model ID (e.g., "gpt-4o" or "github_copilot/gpt-4o")
        messages: list - List of message objects with "role" and "content"
        stream: bool - Whether to stream the response (default: false)
        temperature: float - Sampling temperature (optional)
        max_tokens: int - Maximum tokens to generate (optional)
        tools: list - List of tool definitions (optional)
    """
    auth = get_authenticator()

    if not auth.has_valid_credentials() and not _get_bearer_token_from_header():
        if openai_format:
            return _openai_error("Authentication required", 401, error_type="authentication_error")
        return jsonify({"error": "Authentication required"}), 401
    
    data = request.get_json()
    if not data:
        if openai_format:
            return _openai_error("Request body is required", 400, error_type="invalid_request_error")
        return jsonify({"error": "Request body is required"}), 400
    
    model = data.get("model", "")
    messages = data.get("messages", [])
    stream = data.get("stream", False)
    
    if not model:
        if openai_format:
            return _openai_error("model is required", 400, error_type="invalid_request_error", param="model")
        return jsonify({"error": "model is required"}), 400
    if not messages:
        if openai_format:
            return _openai_error("messages is required", 400, error_type="invalid_request_error", param="messages")
        return jsonify({"error": "messages is required"}), 400
    
    # Strip prefix if provided
    if model.startswith("github_copilot/"):
        model = model[len("github_copilot/"):]
    
    try:
        api_key = _get_api_key(auth)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "editor-version": "vscode/1.85.1",
        }
        
        # Build request payload
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        
        # Add optional parameters
        for key in [
            "temperature",
            "max_tokens",
            "top_p",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "response_format",
            "stop",
            "seed",
        ]:
            if key in data:
                payload[key] = data[key]
        
        if stream:
            # Streaming response
            def generate():
                with httpx.Client(timeout=120) as client:
                    with client.stream(
                        "POST",
                        "https://api.githubcopilot.com/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if line:
                                yield line + "\n"
            
            return Response(
                generate(),
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                }
            )
        else:
            # Non-streaming response
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    "https://api.githubcopilot.com/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                return jsonify(response.json())
                
    except httpx.HTTPStatusError as e:
        e.response.read()
        if openai_format:
            return _openai_error(e.response.text, e.response.status_code, error_type="server_error")
        return jsonify({
            "error": {
                "message": e.response.text,
                "status_code": e.response.status_code,
            }
        }), e.response.status_code
    except Exception as e:
        if openai_format:
            return _openai_error(str(e), 500, error_type="server_error")
        return jsonify({"error": str(e)}), 500


@app.route("/chat/completions", methods=["POST"])
def chat_completions():
    """
    Send a chat completion request (OpenAI-compatible endpoint).
    
    Request body:
        model: str - Model ID (e.g., "gpt-4o" or "github_copilot/gpt-4o")
        messages: list - List of message objects with "role" and "content"
        stream: bool - Whether to stream the response (default: false)
        temperature: float - Sampling temperature (optional)
        max_tokens: int - Maximum tokens to generate (optional)
        tools: list - List of tool definitions (optional)
    """
    return _handle_chat_completions(openai_format=False)


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions_openai():
    """OpenAI-compatible chat completions endpoint."""
    return _handle_chat_completions(openai_format=True)


# --- Embeddings Endpoint ---
def _handle_embeddings(openai_format: bool = False):
    """
    Generate embeddings for input text.
    
    Request body:
        model: str - Model ID for embeddings
        input: str or list - Text or list of texts to embed
    """
    auth = get_authenticator()

    if not auth.has_valid_credentials() and not _get_bearer_token_from_header():
        if openai_format:
            return _openai_error("Authentication required", 401, error_type="authentication_error")
        return jsonify({"error": "Authentication required"}), 401
    
    data = request.get_json()
    if not data:
        if openai_format:
            return _openai_error("Request body is required", 400, error_type="invalid_request_error")
        return jsonify({"error": "Request body is required"}), 400
    
    model = data.get("model", "")
    input_text = data.get("input", "")
    
    if not model:
        if openai_format:
            return _openai_error("model is required", 400, error_type="invalid_request_error", param="model")
        return jsonify({"error": "model is required"}), 400
    if not input_text:
        if openai_format:
            return _openai_error("input is required", 400, error_type="invalid_request_error", param="input")
        return jsonify({"error": "input is required"}), 400
    
    # Strip prefix if provided
    if model.startswith("github_copilot/"):
        model = model[len("github_copilot/"):]
    
    try:
        api_key = _get_api_key(auth)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "editor-version": "vscode/1.85.1",
        }
        
        with httpx.Client(timeout=60) as client:
            response = client.post(
                "https://api.githubcopilot.com/embeddings",
                headers=headers,
                json={
                    "model": model,
                    "input": input_text,
                },
            )
            response.raise_for_status()
            return jsonify(response.json())
            
    except httpx.HTTPStatusError as e:
        e.response.read()
        if openai_format:
            return _openai_error(e.response.text, e.response.status_code, error_type="server_error")
        return jsonify({
            "error": {
                "message": e.response.text,
                "status_code": e.response.status_code,
            }
        }), e.response.status_code
    except Exception as e:
        if openai_format:
            return _openai_error(str(e), 500, error_type="server_error")
        return jsonify({"error": str(e)}), 500


@app.route("/embeddings", methods=["POST"])
def embeddings():
    """
    Generate embeddings for input text.
    
    Request body:
        model: str - Model ID for embeddings
        input: str or list - Text or list of texts to embed
    """
    return _handle_embeddings(openai_format=False)


@app.route("/v1/embeddings", methods=["POST"])
def embeddings_openai():
    """OpenAI-compatible embeddings endpoint."""
    return _handle_embeddings(openai_format=True)


# --- Error Handlers ---
@app.errorhandler(404)
def not_found(e):
    return _openai_error("Not found", 404, error_type="invalid_request_error")


@app.errorhandler(500)
def internal_error(e):
    return _openai_error("Internal server error", 500, error_type="server_error")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
