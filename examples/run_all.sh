#!/usr/bin/env bash
# Check and run every REX example from the repository root, and verify VM parity
# across every runnable example. Requires no Python or external tools beyond bash.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${REX:-}" ]]; then
    REX_BIN="$REX"
elif [[ -x "./build-cmake/rex" ]]; then
    REX_BIN="./build-cmake/rex"
elif [[ -x "./build-cmake/rex.exe" ]]; then
    REX_BIN="./build-cmake/rex.exe"
elif command -v rex >/dev/null 2>&1; then
    REX_BIN="$(command -v rex)"
else
    echo "error: could not find 'rex' binary (set REX=/path/to/rex or build into ./build-cmake/rex)" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rex_examples.XXXXXX")"
cleanup() {
    rm -rf "$TMP_DIR"
    rm -f "$REPO_ROOT/rex_xor_example.rexm" "$REPO_ROOT/iris_classifier.rexm" \
          "$REPO_ROOT/rex_v4_example.onnx" "$REPO_ROOT/rex_v4_example.rexd"
}
trap cleanup EXIT

passed=0
failed=0

run_check_only() {
    local f="$1"
    if "$REX_BIN" check "$f" >"$TMP_DIR/out.txt" 2>&1; then
        echo "[PASS] check  $f"
        passed=$((passed + 1))
    else
        echo "[FAIL] check  $f"
        cat "$TMP_DIR/out.txt"
        failed=$((failed + 1))
    fi
}

run_example() {
    local f="$1"
    local mode="$2" # interp | vm-exact | vm-exit
    if ! "$REX_BIN" run "$f" >"$TMP_DIR/run.out" 2>"$TMP_DIR/run.err"; then
        echo "[FAIL] run    $f"
        cat "$TMP_DIR/run.err"
        failed=$((failed + 1))
        return
    fi
    if grep -q '^\[FAIL\]' "$TMP_DIR/run.out"; then
        echo "[FAIL] assert $f"
        cat "$TMP_DIR/run.out"
        failed=$((failed + 1))
        return
    fi

    if [[ "$mode" == "interp" ]]; then
        echo "[PASS] run    $f"
        passed=$((passed + 1))
        return
    fi

    local bc="$TMP_DIR/prog.rexc"
    if ! "$REX_BIN" compile "$f" "$bc" >"$TMP_DIR/cmp.out" 2>&1; then
        echo "[FAIL] cmp    $f"
        cat "$TMP_DIR/cmp.out"
        failed=$((failed + 1))
        return
    fi
    if ! "$REX_BIN" vm "$bc" >"$TMP_DIR/vm.out" 2>"$TMP_DIR/vm.err"; then
        echo "[FAIL] vm     $f"
        cat "$TMP_DIR/vm.err"
        failed=$((failed + 1))
        return
    fi
    if [[ "$mode" == "vm-exact" ]] && ! diff -u "$TMP_DIR/run.out" "$TMP_DIR/vm.out" >"$TMP_DIR/diff.txt"; then
        echo "[FAIL] parity $f (run vs vm stdout differ)"
        cat "$TMP_DIR/diff.txt"
        failed=$((failed + 1))
        return
    fi

    echo "[PASS] $mode $f"
    passed=$((passed + 1))
}

echo "Using REX binary: $REX_BIN"

# Library modules (check only)
run_check_only "examples/02_modules/math_ops.rex"
run_check_only "examples/02_modules/stats.rex"
run_check_only "examples/02_modules/assert_utils.rex"

# 01_basics
run_example "examples/01_basics/hello.rex" "vm-exact"
run_example "examples/01_basics/pipeline.rex" "vm-exact"
run_example "examples/01_basics/language_features.rex" "vm-exact"
run_example "examples/01_basics/closures_and_recursion.rex" "vm-exact"
run_example "examples/01_basics/option_result.rex" "vm-exact"
run_example "examples/01_basics/collections_and_json.rex" "vm-exact"

# 02_modules
run_example "examples/02_modules/main.rex" "vm-exact"
run_example "examples/02_modules/aliased_main.rex" "vm-exact"

# 03_tensors_and_ml
run_example "examples/03_tensors_and_ml/tensors_autograd.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/dtypes_and_broadcasting.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/gradient_descent.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/train_xor.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/csv_dataset_train.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/train_iris.rex" "vm-exact"
run_example "examples/03_tensors_and_ml/cnn_and_schedulers.rex" "vm-exit"
run_example "examples/03_tensors_and_ml/transformer_attention.rex" "vm-exact"

# 04_data_and_interop
run_example "examples/04_data_and_interop/streaming_csv.rex" "vm-exact"
run_example "examples/04_data_and_interop/json_hash_env_devices.rex" "vm-exact"
run_example "examples/04_data_and_interop/onnx_and_rexd.rex" "vm-exact"

# 05_vm_and_systems
run_example "examples/05_vm_and_systems/bytecode_simd_concurrency.rex" "vm-exact"
run_example "examples/05_vm_and_systems/debug_walkthrough.rex" "vm-exact"

# 06_playground
run_example "examples/06_playground/sandbox.rex" "vm-exact"
run_example "examples/06_playground/mini_test_suite.rex" "vm-exact"
run_example "examples/06_playground/experiment_lr_sweep.rex" "vm-exact"
run_example "examples/06_playground/experiment_activation_compare.rex" "vm-exact"

echo ""
echo "Examples summary: $passed passed, $failed failed."
exit "$failed"
