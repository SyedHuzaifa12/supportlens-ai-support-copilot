set -eu
pip install -q pip-tools
cd /src
# Optional: mount pre-downloaded wheels at /wheels (e.g. a resumable curl of the ~196 MB CPU torch wheel on a
# flaky network). Index hashes are still recorded; pip only reads the local copy instead of re-downloading.
FL=""
if [ -d /wheels ]; then FL="--find-links /wheels"; fi
C="pip-compile -q --generate-hashes --strip-extras --pip-args=--retries=10"

if [ "${ONLY:-all}" = "all" ] || [ "${ONLY:-all}" = "rag" ]; then
# --allow-unsafe: torch declares setuptools>=77.0.3; without it pip-compile omits setuptools and
# --require-hashes then refuses to install it.
$C --allow-unsafe --extra rag -c requirements/api.lock -c requirements/agents.lock -c requirements/rag.constraints.txt \
   --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple $FL \
   pyproject.toml -o requirements/rag.lock
# The temporary find-links directory must not leak into the committed lock (CI/Docker has no /wheels).
python - <<'PY'
import re
p = "requirements/rag.lock"
t = open(p, encoding="utf-8").read()
t = t.replace("--find-links /wheels\n", "").replace(" --find-links=/wheels", "")
open(p, "w", encoding="utf-8", newline="\n").write(t)
PY
fi

# Langfuse 3.x requires packaging<26 while the agents stack resolves to packaging 26.x. The tracer is written
# against the v3 SDK, so keep v3 and let this *optional* lock choose its own packaging: constrain against the
# agents lock with only the packaging entry removed. (Installing observability.lock on top of the others
# therefore downgrades packaging; `pip check` verifies the combined environment.)
python - <<'PY'
import re
src = open("requirements/agents.lock", encoding="utf-8").read()
out, skip = [], False
for line in src.splitlines():
    if re.match(r"^packaging==", line):
        skip = True
        continue
    if skip and (line.startswith(" ") or line.startswith("\t")):
        continue
    skip = False
    out.append(line)
open("/tmp/agents.no_packaging.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
PY
if [ "${ONLY:-all}" = "all" ] || [ "${ONLY:-all}" = "observability" ]; then
$C --extra observability -c requirements/api.lock -c /tmp/agents.no_packaging.txt pyproject.toml -o requirements/observability.lock
fi
if [ "${ONLY:-all}" = "all" ] || [ "${ONLY:-all}" = "dev" ]; then
$C --extra dev -c requirements/api.lock pyproject.toml -o requirements/dev.lock
fi
echo LOCKS-OK
