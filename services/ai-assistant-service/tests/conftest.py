import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.setdefault("AUDIT_DATABASE_URL", f"sqlite:///{_tmp}/audit.db")
os.environ.setdefault("PROMPTS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts"))
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-1234")
os.environ.setdefault("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-model")
os.environ.setdefault("MAX_INPUT_TOKENS", "100000")  # tokenizer may be offline in CI


def pytest_configure(config):
    """If the real tokenizer cannot be downloaded (offline CI), use a whitespace stand-in for flow tests."""
    import app.extract as ex
    try:
        ex.encoder()
    except Exception:
        class _WS:
            def encode(self, t):
                return t.split()

            def decode(self, toks):
                return " ".join(toks)
        ex._ENC = _WS()
