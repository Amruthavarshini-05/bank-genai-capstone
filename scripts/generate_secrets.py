"""Fill the random platform secrets in .env (creates .env from .env.example if missing). Azure values you paste yourself."""
import pathlib, secrets, shutil
root = pathlib.Path(__file__).resolve().parent.parent
env = root / ".env"
if not env.exists():
    shutil.copy(root / ".env.example", env)
lines = []
for line in env.read_text(encoding="utf-8").splitlines():
    key = line.split("=", 1)[0]
    if key in {"JWT_SECRET", "INTERNAL_API_KEY", "POSTGRES_PASSWORD", "RABBITMQ_PASSWORD"} and "<set-locally" in line:
        line = f"{key}={secrets.token_urlsafe(32)}"
    if key == "ADMIN_PASSWORD" and "<set-locally" in line:
        line = f"ADMIN_PASSWORD=Adm!{secrets.token_urlsafe(9)}"
    lines.append(line)
env.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Secrets written to .env. Now paste your Azure OpenAI and Blob values into .env.")
