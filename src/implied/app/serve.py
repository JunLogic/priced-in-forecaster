"""Serve the local calculator and build the frontend only when necessary."""
import shutil
import subprocess
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles

from .api import create_app

ROOT = Path(__file__).resolve().parents[3]


def built_web():
    web = ROOT / "web"
    if not (web / "dist" / "index.html").is_file():
        npm = shutil.which("npm")
        if not npm:
            raise SystemExit("Building the frontend requires npm. Use the prebuilt demo for Node-free startup.")
        subprocess.run([npm, "ci"], cwd=web, check=True)
        subprocess.run([npm, "run", "build"], cwd=web, check=True)
    return web / "dist"


def cmd_serve(args):
    from .demo import DemoBundleError

    try:
        app = create_app(demo=args.demo, bundle_dir=Path(args.bundle))
    except DemoBundleError as exc:
        raise SystemExit(str(exc)) from exc
    web = app.state.implied.bundle.web if args.demo else built_web()
    app.mount("/", StaticFiles(directory=web, html=True), name="web")
    if not args.no_browser:
        timer = threading.Timer(1, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
