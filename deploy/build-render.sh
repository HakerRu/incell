#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r deploy/requirements.txt

# Sber's documented trust anchor for the GitHub/Render build. Verify the certificate
# fingerprint before placing it in the runtime path.
certificate="$(mktemp)"
trap 'rm -f "$certificate"' EXIT
curl --fail --silent --show-error --location --retry 2 --max-time 30 \
  --proto '=https' --proto-redir '=https' \
  --output "$certificate" https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt
fingerprint="$(openssl x509 -in "$certificate" -noout -fingerprint -sha256)"
expected='D2:6D:2D:02:31:B7:C3:9F:92:CC:73:85:12:BA:54:10:35:19:E4:40:5D:68:B5:BD:70:3E:97:88:CA:8E:CF:31'
if [[ "${fingerprint#*=}" != "$expected" ]]; then
  echo 'Unexpected GigaChat CA fingerprint' >&2
  exit 1
fi
install -m 644 "$certificate" deploy/gigachat-root-ca.pem
