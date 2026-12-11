#!/usr/bin/env bash
# Runs every check config and compares the simulated time with the expected
# value listed in README.md. Run from the repository root after building:
#     bash eval/check_configs/run_checks.sh
set -u
cd "$(dirname "$0")/../../build" || { echo "build/ not found: build first"; exit 1; }
readme=../eval/check_configs/README.md
pass=0; fail=0
while IFS='|' read -r _ name _ expected _; do
  name=$(echo "$name" | xargs); expected=$(echo "$expected" | tr -d ' ,')
  [[ "$name" =~ ^(bandwidth_only|ideal|plane) ]] || continue
  got=$(./run "../eval/check_configs/$name.yaml" 2>&1 | awk '/^Total:/ {printf "%.2f", $2}')
  if [ "$got" = "$expected" ]; then
    echo "PASS  $name  $got"; pass=$((pass + 1))
  else
    echo "FAIL  $name  expected $expected  got ${got:-nothing}"; fail=$((fail + 1))
  fi
done < "$readme"
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
