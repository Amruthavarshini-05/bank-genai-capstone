"""Copy services/_common/common.py into every service (each service keeps its own copy, no shared runtime lib).
Run after editing the shared file:  python scripts/sync_common.py"""
import pathlib, shutil
root = pathlib.Path(__file__).resolve().parent.parent / "services"
src = root / "_common" / "common.py"
for svc in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
    (svc / "app").mkdir(exist_ok=True)
    shutil.copy(src, svc / "app" / "common.py")
    (svc / "app" / "__init__.py").touch()
    print("synced", svc.name)
