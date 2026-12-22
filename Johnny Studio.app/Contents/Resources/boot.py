"""Run by the Johnny Studio.app launcher: puts the project's venv on the path, then runs johnny_studio.py."""
import plistlib, runpy, site, sys
from pathlib import Path

contents = Path(__file__).resolve().parent.parent
project = Path(plistlib.loads((contents / "Info.plist").read_bytes())["JohnnyStudioProject"])
venv = project / ".venv"
for sp in sorted((venv / "lib").glob("python3.*/site-packages")):
    site.addsitedir(str(sp))
sys.executable = str(venv / "bin" / "python")   # the mock robot is spawned with sys.executable
log = project / "studio" / "cache" / "studio.log"
log.parent.mkdir(parents=True, exist_ok=True)
sys.stdout = sys.stderr = open(log, "a", buffering=1)
sys.argv = [str(project / "johnny_studio.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
