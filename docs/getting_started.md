# Getting Started with REX

This guide gets REX running on Windows, then points you to a first program and
the next lessons. REX is still new: the command-line runtime is usable, while
some language and package features are limited or experimental. See
[`language_spec.md`](language_spec.md) and [`testing_matrix.md`](testing_matrix.md)
for implementation details.

## Windows x64 installer

Open the [REX GitHub Releases page](https://github.com/cyborgJay297/Rex-AI-native-language-/releases)
and download `REX-<version>-Windows-x64.exe`. Run the installer and, if offered,
select the option to add REX to your user PATH. Open a **new** PowerShell window
and check:

```powershell
rex version
rex help
```

The installer is built for future version-tagged releases. If no installer is
listed yet, use the source-build steps below. The release workflow does not
code-sign the installer, so Windows may show an unknown-publisher or
SmartScreen warning; download it only from the official Releases page.

## Build from source on Windows

The simplest supported source-build route is MSYS2 UCRT64. Install MSYS2 from
[msys2.org](https://www.msys2.org/), open the **MSYS2 UCRT64** terminal, and
update its package database:

```bash
pacman -Syu
```

If MSYS2 asks you to close the terminal, reopen UCRT64 and run the update again.
Then install the compiler and dependencies:

```bash
pacman -S --needed git mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-openssl
```

Clone and build REX:

```bash
git clone https://github.com/cyborgJay297/Rex-AI-native-language-.git
cd Rex-AI-native-language-
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
```

Run REX from the same UCRT64 terminal so its runtime DLLs are available:

```bash
./build-cmake/rex.exe version
./build-cmake/rex.exe run examples/hello.rex
```

Python is not required to build or run REX. CMake 3.20+, a C++20 compiler,
Ninja, and OpenSSL development files are required.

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

## Run a bundled example

From the repository root:

```bash
rex run examples/language_features.rex
rex run examples/train_xor.rex
rex run examples/train_iris.rex
```

The machine-learning examples demonstrate REX's training and inference APIs;
they are small examples, not evidence of production-scale model quality.
If you are using the Windows installer, copy its `examples` folder into a
writable workspace and run these commands from the workspace's parent folder.
The Iris script reads `examples/iris_150.csv` relative to the current directory
and writes its saved model there.

## Where to go next

- Follow the curated [tutorial path](tutorials.md).
- Keep the [cheat sheet](cheat_sheet.md) nearby for syntax and command names.
- Read the [language specification](language_spec.md) when you need exact syntax.
- Check [GPU backends and dependencies](gpu_and_dependencies.md) before expecting
  a hardware backend to be available.
