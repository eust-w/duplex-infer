#!/usr/bin/env bash
# Installs SGLang into /tmp/sg, for images that do not have it. Then run, for example:
#   PATH=/tmp/sg/bin:$PATH SERVERS=sglang bash bench/salty_job.sh
export UV_INDEX_URL=${UV_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/} UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=8
retry() { for _ in 1 2 3 4 5 6; do "$@" && return; sleep 2; done; echo "FAILED: $*"; exit 1; }
if [ ! -e /usr/include/python3.12/Python.h ]; then  # Triton compiles its driver on first use
  sed -i -E 's#https?://(archive|security).ubuntu.com#http://mirrors.aliyun.com#' /etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null
  retry apt-get update -qq
  retry apt-get install -y -qq python3.12-dev libssl-dev >/dev/null  # the latter for HiCache
fi
uv venv /tmp/sg --python python3.12
retry uv pip install -q --python /tmp/sg/bin/python --prerelease=allow "sglang[all]==${SGLANG_VERSION:-1.0.1}"
/tmp/sg/bin/python -c "
from triton.runtime import driver
driver.active.get_current_device()
import sglang; print('sglang', sglang.__version__, 'ready')" || { echo "FAILED: SGLang does not work"; exit 1; }
