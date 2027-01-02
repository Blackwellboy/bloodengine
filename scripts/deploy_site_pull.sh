#!/usr/bin/env bash
# deploy_site_pull.sh — Zero-key VPS pull-sync script for ai.shieldstack.dev:/var/www/bloodengine/
#
# Fetches the latest bloodengine-site-<tag>.tar.gz artifact from GitHub Releases (or a pinned tag),
# safely rsyncs static files while preserving server-hosted assets/brand/ and logos/,
# restores ownership/ACL/SELinux contexts, and optionally purges Cloudflare cache.
#
# Usage (on VPS):
#   /usr/local/bin/deploy_site_pull.sh [v0.1.0-beta.2]

set -euo pipefail

REPO="${BLOODENGINE_REPO:-jjang-ai/bloodengine}"
WEBROOT="${BLOODENGINE_WEBROOT:-/var/www/bloodengine}"
STATE_FILE="/var/lib/bloodengine-site-tag"
TAG="${1:-}"

if [ -z "$TAG" ]; then
    TAG="$(curl -fsSL -H 'Accept: application/vnd.github+json' \
        "https://api.github.com/repos/${REPO}/releases?per_page=5" | \
        grep -oE '"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"' | head -n 1 | sed -E 's/.*"([^"]+)"/\1/')"
fi

if [ -z "$TAG" ]; then
    echo "error: could not resolve latest release tag" >&2
    exit 1
fi

if [ -f "$STATE_FILE" ] && [ "$(cat "$STATE_FILE")" = "$TAG" ] && [ -z "${FORCE_DEPLOY:-}" ]; then
    echo "[bloodengine-site] Already deployed ${TAG}."
    exit 0
fi

ASSET="bloodengine-site-${TAG}.tar.gz"
URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[bloodengine-site] Downloading ${URL}..."
curl -fsSL "$URL" -o "${TMP}/${ASSET}"
mkdir -p "${TMP}/dist"
tar -xzf "${TMP}/${ASSET}" -C "${TMP}/dist"

rsync -avz --delete \
    --exclude "assets/brand" \
    --exclude "assets/brand/**" \
    --exclude "logos" \
    --exclude "logos/**" \
    "${TMP}/dist/" "${WEBROOT}/"

chown -R nginx:nginx "${WEBROOT}"
command -v setfacl >/dev/null 2>&1 && setfacl -m u:andrew:--- "${WEBROOT}" || true
command -v restorecon >/dev/null 2>&1 && restorecon -RF "${WEBROOT}" || true

mkdir -p "$(dirname "$STATE_FILE")"
printf '%s\n' "$TAG" > "$STATE_FILE"
echo "[bloodengine-site] Deployed ${TAG} to ${WEBROOT}."
