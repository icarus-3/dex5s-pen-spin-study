#!/usr/bin/env bash
# Run from a clean Linux/WSL workspace with NVIDIA CUDA support, git and uv.
# Checks upstream revisions and creates a local, isolated IsaacLab/.venv.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/.."
release=0f39c6abad551d3d796b335b89b9449cfda1da9d
lab=e4df255fc38a2d1faf995774cfc4efbdf3b7936e
fetch_project() {
    local dir="$1" repo="$2" sha="$3"
    if [[ ! -e "$dir" ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "$repo"
        git -C "$dir" fetch --depth=1 origin "$sha"
        git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    if [[ ! -d "$dir/.git" ]] || [[ "$(git -C "$dir" rev-parse HEAD)" != "$sha" ]]; then
        echo "$dir already exists but is not the required revision. Use an isolated working directory." >&2
        exit 1
    fi
}
fetch_project unitree https://github.com/unitreerobotics/unitree_dex5s_pen_spin.git "$release"
fetch_project IsaacLab https://github.com/isaac-sim/IsaacLab.git "$lab"
echo '018508c1e7550b2ea663d0223692846260d2e5d2d5c5b5cb4c9301dc51c2bf2b  unitree/checkpoints/ref_model.pt' | sha256sum -c -
if command -v python3.12 >/dev/null; then
    interpreter="$(command -v python3.12)"
    (cd IsaacLab && UV_PYTHON_PREFERENCE=only-system uv sync --frozen --extra importers --python "$interpreter")
else
    (cd IsaacLab && uv sync --frozen --extra importers --python 3.12)
fi
source IsaacLab/.venv/bin/activate
uv pip install -r unitree/requirements.txt
python -c 'import torch,warp,mujoco; print(torch.__version__,warp.__version__,mujoco.__version__,torch.cuda.get_device_name())'

