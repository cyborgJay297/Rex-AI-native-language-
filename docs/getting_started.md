# Getting Started with REX

This guide gets REX running on Linux, macOS, or Windows, then points you to a
first program, bundled examples, and the next lessons. REX is still early-stage:
the command-line runtime is usable, while some language, GPU, and package
features are limited or experimental. See [`status.md`](status.md) for current
status, [`language_spec.md`](language_spec.md) for exact syntax, and
[`testing_matrix.md`](testing_matrix.md) for the current test/CI baseline and
historical v4.0.0 testing snapshot.

## Pre-built release downloads

Open the [REX GitHub Releases page](https://github.com/cyborgJay297/Rex-AI-native-language-/releases)
and download the artifact for your operating system (earlier releases such as
v4.1.0 included the Windows installer only; newer version-tagged releases also
publish Linux and macOS archives, plus `SHA256SUMS` starting with `v4.2.0`).

| Platform | Artifact |
|---|---|
| Windows x64 | `REX-<version>-Windows-x64.exe` |
| Linux x86_64 | `REX-<version>-Linux-x86_64.tar.gz` |
| macOS | `REX-<version>-macOS-<architecture>.tar.gz` |

Run the Windows installer and, if offered, select the option to add REX to your
user PATH. Open a **new** PowerShell window and check:

```powershell
rex version
rex help
```

The Linux and macOS archives contain a `REX-<version>` directory. Extract it,
then run the executable from its `bin` directory:

```sh
tar -xzf REX-<version>-Linux-x86_64.tar.gz
./REX-<version>/bin/rex version
```

Use the matching macOS archive name in place of the Linux filename.

**Limitations of pre-built binaries:**
- The Windows installer and macOS archives are unsigned; Windows may show a
  SmartScreen warning, and macOS may warn that the app is from an unidentified
  developer. Download release files only from the official Releases page.
- Linux and macOS archives have not yet been validated across a broad range of
  distributions or hardware. If an archive does not run on your machine, build
  from source below.

## Build from source

**Requirements:** Git, CMake 3.20+, a C++20 compiler, Ninja, and OpenSSL
development files. Python is **not** required to build or run REX.

### Linux (Ubuntu / Debian)

Install dependencies:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake ninja-build libssl-dev
```

Clone, build, and run the test suite:

```bash
git clone https://github.com/cyborgJay297/Rex-AI-native-language-.git
cd Rex-AI-native-language-
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

Verify the binary:

```bash
./build-cmake/rex version
./build-cmake/rex run examples/01_basics/hello.rex
```

### macOS (Homebrew)

Install the Xcode Command Line Tools (if not already installed) and Homebrew
dependencies:

```bash
xcode-select --install
brew install git cmake ninja openssl@3
```

Clone, build (pointing CMake at Homebrew's OpenSSL), and test:

```bash
git clone https://github.com/cyborgJay297/Rex-AI-native-language-.git
cd Rex-AI-native-language-
export OPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

Verify the binary:

```bash
./build-cmake/rex version
./build-cmake/rex run examples/01_basics/hello.rex
```

### Windows (MSYS2 UCRT64 — recommended)

The simplest and CI-tested Windows source-build route is MSYS2 UCRT64. Install
MSYS2 from [msys2.org](https://www.msys2.org/), open the **MSYS2 UCRT64**
terminal, and update its package database:

```bash
pacman -Syu
```

If MSYS2 asks you to close the terminal, reopen UCRT64 and run the update again.
Then install the compiler and dependencies:

```bash
pacman -S --needed git mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-openssl
```

Clone, build, and test:

```bash
git clone https://github.com/cyborgJay297/Rex-AI-native-language-.git
cd Rex-AI-native-language-
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

Run REX from the same UCRT64 terminal so its runtime DLLs are available:

```bash
./build-cmake/rex.exe version
./build-cmake/rex.exe run examples/01_basics/hello.rex
```

### Windows (MSVC)

`CMakeLists.txt` also supports MSVC (C++20, Visual Studio 2022 or newer), though
hosted CI currently builds Windows with MSYS2 UCRT64. From an **x64 Native Tools
Command Prompt for VS** (with CMake, Ninja, and OpenSSL installed — e.g. via
`vcpkg` or by setting `OPENSSL_ROOT_DIR`):

```bat
git clone https://github.com/cyborgJay297/Rex-AI-native-language-.git
cd Rex-AI-native-language-
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPENSSL_ROOT_DIR=C:\path\to\openssl
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
build-cmake\rex.exe version
```

If you install OpenSSL through `vcpkg`, replace `-DOPENSSL_ROOT_DIR=...` with
`-DCMAKE_TOOLCHAIN_FILE=C:\path\to\vcpkg\scripts\buildsystems\vcpkg.cmake`.
Note that `rex build` invokes a GCC/Clang-style compiler (`g++` by default, or
`REX_CXX`), so MSYS2 UCRT64 is recommended on Windows if you plan to use
`rex build`.

### Useful CMake options

- `-DREX_WERROR=ON` — treat compiler warnings as errors (used in CI).
- `-DREX_BUILD_TESTS=OFF` / `-DREX_BUILD_BENCHMARKS=OFF` — skip `rex_tests` / `rex_bench`.
- `-DREX_ENABLE_CUDA=ON` / `-DREX_ENABLE_VULKAN=ON` — optional GPU backends (see [`gpu_and_dependencies.md`](gpu_and_dependencies.md)).

## Your first REX program

Create `hello.rex` with:

```rex
fn greet(name: str) -> str {
  return "Hello, " + name + "!"
}

let message = "REX" |> greet
print(message)
```

Check and run it:

```bash
rex check hello.rex
rex run hello.rex
```

Expected output:

```text
Hello, REX!
```

The `|>` operator passes the value on its left to the function on its right.
For example, `"REX" |> greet` calls `greet("REX")`.

You can also run compatible scripts on the bytecode VM or, from a built source
checkout, compile them into a standalone native executable:

```bash
rex vm hello.rex
rex build hello.rex hello_app && ./hello_app
```

> **Note on `rex build`:** Native builds link against `librex_core.a` and
> `src/` headers from a source checkout using a GCC/Clang-compatible C++20
> compiler (`g++` by default, override with `REX_CXX`). Pre-built release
> archives do not bundle the static library or headers, so `rex build` is not
> available from installed release binaries alone.

## Run a bundled example

From the repository root:

```bash
rex run examples/01_basics/language_features.rex
rex run examples/03_tensors_and_ml/train_xor.rex
rex run examples/03_tensors_and_ml/train_iris.rex
```

On Linux, macOS, or MSYS2, you can check, run, and verify VM parity across the
entire example suite at once:

```bash
./examples/run_all.sh
```

The machine-learning examples demonstrate REX's training and inference APIs;
they are small examples, not evidence of production-scale model quality.
If you are using the Windows installer, copy its `examples` folder into a
writable workspace and run these commands from the workspace's parent folder.
The Iris script reads `examples/data/iris_150.csv` relative to the current directory
and writes its saved model there.

## Where to go next

- Browse the [examples catalog & playground](../examples/README.md).
- Follow the curated [tutorial path](tutorials.md).
- Keep the [cheat sheet](cheat_sheet.md) nearby for syntax and command names.
- Read the [language specification](language_spec.md) when you need exact syntax.
- Review [ONNX compatibility](onnx_compatibility.md) before exporting or importing models.
- Check [GPU backends and dependencies](gpu_and_dependencies.md) before expecting
  a hardware backend to be available.
