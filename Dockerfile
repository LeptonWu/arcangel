# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS runtime-base

ARG TARGETARCH
# The 2026.2.0-863 compiler runtime package omits the Level Zero adapters.
ARG ONEAPI_VERSION=2026.1.1-325
# oneMKL's SYCL BLAS: the prompt path's matrix multiplies (~2.5x faster prompt reading)
ARG ONEMKL_VERSION=2026.1.0-236

RUN test "$TARGETARCH" = amd64 || { echo 'ArcAngel requires linux/amd64' >&2; exit 1; }
# Keep downloaded .debs in BuildKit's cache instead of letting the base image purge them.
RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB -o /etc/apt/keyrings/intel-oneapi.asc \
    && curl -fsSL 'https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x0C0E6AF955CE463C03FC51574D098D70AFBE5E1F' -o /etc/apt/keyrings/intel-graphics.asc \
    && echo 'deb [signed-by=/etc/apt/keyrings/intel-oneapi.asc] https://apt.repos.intel.com/oneapi all main' > /etc/apt/sources.list.d/intel-oneapi.list \
    && echo 'deb [signed-by=/etc/apt/keyrings/intel-graphics.asc,0C0E6AF955CE463C03FC51574D098D70AFBE5E1F] https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu noble main' > /etc/apt/sources.list.d/intel-graphics.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.1=$ONEAPI_VERSION" libgomp1 libhwloc15 libze-intel-gpu1 libze1 python3

COPY <<EOF /etc/ld.so.conf.d/oneapi.conf
/opt/intel/oneapi/compiler/latest/lib
/opt/intel/oneapi/tbb/latest/lib
/opt/intel/oneapi/umf/latest/lib
EOF
RUN ldconfig

FROM runtime-base AS build

RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake "intel-oneapi-compiler-dpcpp-cpp-2026.1=$ONEAPI_VERSION" intel-ocloc ninja-build python3-venv \
        "intel-oneapi-mkl-sycl-devel-2026.1=$ONEMKL_VERSION"

RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=server/requirements.txt,target=/tmp/requirements.txt \
    python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --disable-pip-version-check --only-binary=:all: -r /tmp/requirements.txt

COPY server/chat_template.sha256 server/tokenizer.sha256 /assets/
WORKDIR /assets
# Both assets come from the same Hugging Face revision. The GGUF is mounted at runtime.
RUN base=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
    && curl -fsSL --retry 3 "$base/tokenizer.json" -o tokenizer.json \
    && curl -fsSL --retry 3 "$base/chat_template.jinja" -o chat_template.jinja \
    && printf '%s  %s\n' "$(cat tokenizer.sha256)" tokenizer.json "$(cat chat_template.sha256)" chat_template.jinja | sha256sum -c

WORKDIR /src

RUN --mount=type=bind,source=tools,target=/src/tools \
    --mount=type=bind,source=third_party,target=/src/third_party \
    bash tools/build_qwen4_image.sh /build -G Ninja

# bmg_g31 is required for Arc Pro B70; the other profiles use bmg_g21.
ARG INK_AOT_TARGETS=bmg_g21
RUN --mount=type=bind,source=CMakeLists.txt,target=/src/CMakeLists.txt \
    --mount=type=bind,source=src,target=/src/src \
    --mount=type=bind,source=tools,target=/src/tools \
    --mount=type=bind,source=tests,target=/src/tests \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx \
        -DINK_AOT_TARGETS="$INK_AOT_TARGETS" -DINK_MKL=ON \
    && cmake --build /build --target inkling \
    && mkdir -p /onemkl \
    && cp -L /opt/intel/oneapi/mkl/2026.1/lib/libmkl_sycl_blas.so.6 /opt/intel/oneapi/mkl/2026.1/lib/libmkl_core.so.3 \
        /opt/intel/oneapi/mkl/2026.1/lib/libmkl_intel_ilp64.so.3 /opt/intel/oneapi/mkl/2026.1/lib/libmkl_sequential.so.3 /onemkl/

FROM build AS video-build
ARG WITH_FFMPEG=0
RUN --mount=type=bind,source=tools/video,target=/src/tools/video \
    mkdir -p /video && if [ "$WITH_FFMPEG" = 1 ]; then \
        apt-get update && apt-get install -y --no-install-recommends \
            pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev && \
        cmake -S tools/video -B /video-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=/video && \
        cmake --build /video-build; fi

FROM build AS diagnostics-build

RUN --mount=type=bind,source=CMakeLists.txt,target=/src/CMakeLists.txt \
    --mount=type=bind,source=src,target=/src/src \
    --mount=type=bind,source=tools,target=/src/tools \
    --mount=type=bind,source=tests,target=/src/tests \
    cmake --build /build --target ink-probe bench-decode bench-prefill

FROM runtime-base AS serving
ARG WITH_FFMPEG=0
RUN if [ "$WITH_FFMPEG" = 1 ]; then apt-get update && apt-get install -y --no-install-recommends libavformat60 libavcodec60 libavutil58 libswscale7; fi

WORKDIR /opt/arcangel
COPY --link --from=build /opt/venv /opt/venv
COPY --link --from=video-build /video/ build/
RUN if [ "$WITH_FFMPEG" = 1 ]; then python3 -c "import ctypes; ctypes.CDLL('build/libqwen4_video.so').ink_video_decode_budget"; fi
COPY --link --from=build /build/libinkling.so build/libinkling.so
COPY --link --from=build /build/libqwen4_vision.so build/libqwen4_vision.so
# the four oneMKL libraries libinkling.so loads (176 MB; the runtime packages would add ~750 MB)
COPY --link --from=build /onemkl/ /opt/intel/oneapi/mkl/2026.1/lib/
COPY <<EOF /etc/ld.so.conf.d/onemkl.conf
/opt/intel/oneapi/mkl/2026.1/lib
EOF
RUN ldconfig
COPY --link --from=build /assets/tokenizer.json /assets/chat_template.jinja /assets/chat_template.sha256 server/
COPY server/inkling_server.py server/qwen4_image.py server/qwen4_video.py server/prompt_filter.py server/web_search.py server/chat.html server/

ENV PYTHONDONTWRITEBYTECODE=1
USER 10001:10001

# SYCL loads the Level Zero adapter on demand, so loading the engine alone won't catch a missing adapter.
RUN ["/opt/venv/bin/python", "-c", "import ctypes; ctypes.CDLL('build/libinkling.so'); ctypes.CDLL('build/libqwen4_vision.so'); ctypes.CDLL('libur_adapter_level_zero_v2.so.0'); ctypes.CDLL('libze_loader.so.1'); ctypes.CDLL('libze_intel_gpu.so.1')"]

EXPOSE 8082
ENTRYPOINT ["/opt/venv/bin/python", "-u", "server/inkling_server.py", "--host", "0.0.0.0"]
CMD ["--help"]

FROM serving AS diagnostics

COPY --link --from=diagnostics-build /build/ink-probe /build/bench-decode /build/bench-prefill build/

FROM serving AS runtime
