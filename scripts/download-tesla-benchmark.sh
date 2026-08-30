#!/usr/bin/env sh
set -eu

destination="${1:-data/sample_documents/TSLA-Q1-2026-Update.pdf}"
source_url="https://ir.tesla.com/_flysystem/s3/sec/000162828026026551/tsla-20260422-gen.pdf"

mkdir -p "$(dirname "$destination")"
curl --fail --location --proto '=https' --tlsv1.2 --output "$destination" "$source_url"

printf 'Downloaded Tesla Q1 2026 Update to %s\n' "$destination"
printf '%s\n' "This third-party document is not covered by Margin's license."
