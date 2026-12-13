FROM python:3.15-slim AS mimalloc-builder

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl ca-certificates \
    && curl -fsSL https://github.com/microsoft/mimalloc/archive/refs/tags/v3.7.2.tar.gz \
       | tar -xz -C /tmp \
    && cmake -S /tmp/mimalloc-3.7.2 -B /tmp/mimalloc-build \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=/out \
       -DCMAKE_INSTALL_LIBDIR=lib \
       -DMI_BUILD_SHARED=ON \
       -DMI_BUILD_STATIC=OFF \
       -DMI_BUILD_OBJECT=OFF \
       -DMI_BUILD_TESTS=OFF \
       -DMI_NO_OPT_ARCH=ON \
       -DMI_INSTALL_TOPLEVEL=ON \
    && cmake --build /tmp/mimalloc-build --parallel "$(nproc)" \
    && cmake --install /tmp/mimalloc-build \
    && find /out/lib -type f -name 'libmimalloc.so*' -exec strip --strip-unneeded {} +


FROM python:3.15-slim AS py-builder

RUN apt-get update && apt-get install -y --no-install-recommends binutils \
    && python -m venv /opt/venv

COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -rf /opt/venv/lib/python3.15/site-packages/pip* /opt/venv/bin/pip* \
    && rm -rf /opt/venv/lib/python3.15/site-packages/torch/test \
              /opt/venv/lib/python3.15/site-packages/torch/include \
              /opt/venv/lib/python3.15/site-packages/torch/share \
              /opt/venv/lib/python3.15/site-packages/torch/lib/lib*test*.so* \
    && find /opt/venv/lib/python3.15/site-packages/torch/bin -mindepth 1 ! -name 'torch_shm_manager' -delete 2>/dev/null || true \
    && rm -rf /opt/venv/lib/python3.15/site-packages/pyarrow/tests \
              /opt/venv/lib/python3.15/site-packages/pyarrow/include \
              /opt/venv/lib/python3.15/site-packages/pyarrow/libarrow_flight* \
              /opt/venv/lib/python3.15/site-packages/pyarrow/_flight* \
              /opt/venv/lib/python3.15/site-packages/pyarrow/libarrow_s3* \
              /opt/venv/lib/python3.15/site-packages/pyarrow/_s3fs* \
              /opt/venv/lib/python3.15/site-packages/pyarrow/_gcsfs* \
              /opt/venv/lib/python3.15/site-packages/pyarrow/_azurefs* \
    && find /opt/venv/lib/python3.15/site-packages -type d \( \
         -name 'tests' -o -name 'test' -o -name 'benchmarks' -o -name 'examples' \
         -o -name 'docs' -o -name 'include' -o -name '__pycache__' \
       \) -prune -exec rm -rf {} + \
    && find /opt/venv/lib/python3.15/site-packages -type f \( \
         -name '*.a' -o -name '*.h' -o -name '*.hpp' -o -name '*.cuh' \
         -o -name '*.pyi' -o -name '*.pxd' -o -name '*.pyx' -o -name '*.c' \
         -o -name '*.cpp' -o -name '*.cmake' -o -name '*.pyc' -o -name '*.pyo' \
       \) -delete \
    && find /opt/venv/lib/python3.15/site-packages -type f -name '*.so*' -exec strip --strip-unneeded {} + 2>/dev/null || true


FROM cloudflare/cloudflared:2026.12.0 AS cloudflared


FROM python:3.15-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /usr/share/doc/* /usr/share/man/* \
    && rm -rf /usr/local/lib/python3.15/test \
              /usr/local/lib/python3.15/idlelib \
              /usr/local/lib/python3.15/tkinter \
              /usr/local/lib/python3.15/turtledemo \
              /usr/local/lib/python3.15/ensurepip \
              /usr/local/lib/python3.15/pydoc_data \
    && find /usr/local/lib/python3.15 -type d -name '__pycache__' -prune -exec rm -rf {} +

COPY --from=mimalloc-builder /out/lib/libmimalloc.so* /usr/local/lib/
RUN ldconfig

COPY --from=cloudflared /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --from=py-builder /opt/venv /opt/venv

COPY app ./app
COPY frontend ./frontend
COPY data ./data
COPY models ./models
COPY entrypoint.sh ./entrypoint.sh

RUN chmod +x /app/entrypoint.sh && chmod -R a+rX /app/data /app/models

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONMALLOC=mimalloc \
    LD_PRELOAD=libmimalloc.so \
    NO_AUTOUPDATE=true

ENTRYPOINT ["/app/entrypoint.sh"]
