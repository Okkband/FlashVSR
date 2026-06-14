#!/bin/bash
# 批量 URL 测试：需先启动 FlashVSR API（./start_flashvsr_api.sh）
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WANVSR_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
export FLASHVSR_BASE_URL="${FLASHVSR_BASE_URL:-http://127.0.0.1:9891}"

cd "$SCRIPT_DIR"
source /root/anaconda3/etc/profile.d/conda.sh
conda activate flashvsr

exec python batch_test_from_urls.py "$@"
