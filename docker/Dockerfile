# Dum-E runtime for the Jetson (or any arm64/x86 Linux box whose host OS is too old for
# lerobot's wheels). Dependencies only: the repo is bind-mounted at /work by docker/dume, so
# code edits on the host take effect without a rebuild. No pybullet — the sim is a desktop
# tool; the headless runner only drives hardware.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/work/src \
    SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libgl1 libglib2.0-0 libsdl2-2.0-0 \
        build-essential linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv

# lerobot pinned to the release the Mac setup was built against (pyproject says >=0.5.1;
# 0.6/0.7 may have moved the so_follower API). torch comes from the CPU index: arm control
# never touches the GPU, and JetPack 4's CUDA 10 can't run modern torch anyway.
RUN uv venv --python 3.12 /opt/venv \
    && uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "lerobot[feetech,kinematics,gamepad]==0.5.1" "numpy>=1.26" "scipy>=1.11" "pytest>=8.0" \
    && rm -rf /root/.cache

# placo's wheel links liburdfdom_*.so.4.0 but bundles 6.0.0 (the bug src/dume/_placo_fix.py
# heals at import on a writable venv). This venv is root-owned and the container runs as the
# host user, so do it here.
RUN cd /opt/venv/lib/python3.12/site-packages/cmeel.prefix/lib \
    && for l in sensor model world; do ln -sf liburdfdom_$l.so.6.0.0 liburdfdom_$l.so.4.0; done \
    && python -c "import placo"

WORKDIR /work
ENTRYPOINT ["python", "-m", "dume.cli"]
