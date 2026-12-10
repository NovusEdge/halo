# syntax=docker/dockerfile:1.7
FROM ubuntu:24.04 AS godot
ARG GODOT_VERSION=4.7.2
ARG GODOT_SHA512=9aa00f7a605200940bce3027a567b782f49bd8e940dd06ae9e987bd65aee1b1467edd56ed84fcdcbdd44354bf613bdbb4e5d2913e925850368e150c59ed54c65
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates unzip \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/godot.zip \
      "https://github.com/godotengine/godot/releases/download/${GODOT_VERSION}-stable/Godot_v${GODOT_VERSION}-stable_linux.x86_64.zip" \
 && echo "${GODOT_SHA512}  /tmp/godot.zip" | sha512sum -c - \
 && unzip -q /tmp/godot.zip -d /opt \
 && mv "/opt/Godot_v${GODOT_VERSION}-stable_linux.x86_64" /opt/godot

FROM ubuntu:24.04 AS pyenv
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python
WORKDIR /app
# .python-version must be in this layer: without it uv picks the newest Python `>=3.12` allows (no glcontext wheel) and the later sync rebuilds the venv.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      xvfb xauth libgl1 libgl1-mesa-dri=25.2.8-0ubuntu0.24.04.5 libegl1 libegl-mesa0=25.2.8-0ubuntu0.24.04.5 libgles2 \
      libx11-6 libxcursor1 libxinerama1 libxrandr2 libxi6 libxext6 libxrender1 libfontconfig1 \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# Gallery clips; a layer of its own so the pinned Mesa layer above stays cached and unchanged.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
COPY --from=godot /opt/godot /usr/local/bin/godot
COPY --from=pyenv /opt/python /opt/python
COPY --from=pyenv /opt/venv /opt/venv
COPY --from=pyenv /app /app
WORKDIR /app
ENV LIBGL_ALWAYS_SOFTWARE=1 \
    EGL_PLATFORM=surfaceless \
    PATH=/opt/venv/bin:$PATH
