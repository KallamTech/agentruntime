# AgentRuntime's peer relay (PEERS.md §8), from this repository's Python package. The `peers` extra
# includes `websockets`, for --ws-port behind an HTTPS ingress (§8.4).
# Build from the repository root: docker build -f deploy/relay/Dockerfile .
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY python/pyproject.toml python/README.md /src/
COPY python/src /src/src
RUN pip install --no-cache-dir "/src[peers]" && rm -rf /src

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin relay
USER 10001
EXPOSE 8080 7300

ENTRYPOINT ["python", "-m", "agentruntime.peers"]
CMD ["--host", "0.0.0.0", "--ws-port", "8080"]
