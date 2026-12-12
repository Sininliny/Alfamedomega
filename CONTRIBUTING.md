# Contributing to Alfamedomega

The [Audio Tensor Space mission](docs/audio-tensor-space/mission.md) is the project direction and
[STATUS.md](STATUS.md) says what works today. See the
[runtime contract](docs/audio-tensor-space/runtime-contract.md) for current behavior and limits.

## Layout

| Path | Target | Notes |
|---|---|---|
| `src/tensor/` | `Alfa::tensor`, `alfa_tensor_c` | Deterministic lowering, shared recurrent state, explicit clocks and primitive kernels (including the DSP helpers in `include/alfa/dsp/detail`). Plain C++20, **no JUCE**. `alfa_tensor_c` is the C API that `training/amo` renders through. |
| `src/tensor_plugin/` | `Alfa::tensorHost` | Processor, editor, presets, theme and look-and-feel. |
| `src/plugin/` | `Alfamedomega` | Only the `juce_add_plugin` product target (VST3, Standalone, AU, AAX). |
| `training/` | – | `training/amo`: data contracts, corpus/mix generation, learners and runtime-model export. |
| `apps/control-center/`, `docs/control-center/` | – | AMO Centre: Python + Qt front end for AMO training, WAV to Preset, preferences and plugin assimilation. |
| `preference/`, `docs/preference/` | – | Adaptive preference learning (frozen: kept, not developed). |
| `programs/` | – | Factory and reference tensor programs. |
| `docs/` | – | Design docs; superseded ones are in `docs/archive/`. |
| root, `cmake/`, `scripts/`, `tools/` | – | Build system, packaging, conventions. |

Shared third-party dependencies live in `cmake/Dependencies.cmake`, pinned, through CPM.
The pre-tensor plugin, DSP library, ONNX inference host and method trainer were removed on
2026-12-05; they are in git history before that date. CTest coverage includes `alfa_tensor_tests`,
`alfa_tensor_host_tests` and, when Python is available, `alfa_amo_training_contracts`.

## Building

Requirements: CMake 3.25+, Ninja, a C++20 compiler (Clang 15+, GCC 12+, MSVC 2022),
clang-format 18. On Linux the plugin also needs the JUCE dependencies
(`libasound2-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxcomposite-dev libfreetype-dev libfontconfig1-dev libgl-dev`).

```bash
export CPM_SOURCE_CACHE=$HOME/.cache/CPM   # share downloads between build trees

cmake --preset core      # tensor runtime + tests, no JUCE (fastest)
cmake --build --preset core
ctest --preset core

cmake --preset dev       # everything, including the plugin (downloads JUCE)
cmake --build --preset dev
```

Presets: `core`, `dev`, `asan` (core with AddressSanitizer + UBSan), `release`.
Build trees go in `build/<preset>/`, which git ignores. When several people or agents work in
the same checkout at once, give each its own tree outside it:
`cmake --preset core -B /tmp/alfa-core`.

AAX is built only when `-DALFA_AAX_SDK_PATH=<path>` is set; the SDK is not redistributable and
never goes in git.

## Tests

Each component has a `tests/` directory. Register a test executable with:

```cmake
alfa_add_test(alfa_tensor_tests
    SOURCES RuntimeTests.cpp FilterTests.cpp
    LIBRARIES Alfa::tensor)
```

Catch2 v3. Every `TEST_CASE` is registered with CTest. Tag slow or benchmark tests with
`[.slow]` so they don't run by default. DSP code should be tested against reference values
(known frequencies, impulse responses, energy), not only "it doesn't crash".

## Code style

- C++20. Formatting is `clang-format` 18 with the repo's `.clang-format`; run
  `bash scripts/format.sh` before committing, CI runs `--check`.
- Namespaces `alfa::<component>`; types `PascalCase`, functions and variables `camelCase`,
  constants `kPascalCase`, files named after their main type.
- Public headers under `include/alfa/<component>/`, sources under `src/`.
- Warnings are errors in CI (`-DALFA_WARNINGS_AS_ERRORS=ON`); build with it locally too.
- **Real-time rules** for anything reachable from `processBlock` or a DSP `process()`:
  no allocation, no locks, no system calls, no exceptions, no logging. Allocate in
  `prepare()`. Communicate with other threads through lock-free queues or atomics.

## Version control

### Commits

[Conventional Commits](https://www.conventionalcommits.org/), with the component as scope:

```
feat(tensor): add band-limited wavetable primitive
fix(plugin): keep notes across a compatible edit
build: pin JUCE to 8.0.9
docs(adr): record frame-rate decision
```

Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`.
Scopes: `tensor`, `plugin`, `ui`, `training`, `control-center`, `preference`, `adr`, or none for repo-wide changes.
Keep commits small and building.

### Branches

`main` is always green. Work happens on one branch per component or feature,
merged through a pull request once CI passes:

```
tensor/wavetable-primitive
plugin/parameter-layout
training/export-check
```

The GitHub repository is https://github.com/Sininliny/Alfamedomega.

Several agents share the one repository in `/mnt/project-files/Alfamedomega`. Each works in
its own `git worktree` on its own branch, so nobody switches branches under anyone else:

```bash
git -C /mnt/project-files/Alfamedomega worktree add ~/wt-tensor -b tensor/wavetable-primitive main
```

- Stage **only your own directory** (`git add src/tensor`); never `git add -A` from the root.
- Merge `main` into your branch to pick up changes; never rewrite history
  (`rebase`, `amend`, `reset --hard`, force-push) on a branch someone else may have.
- If `.git/index.lock` exists, another commit is in progress: wait and retry. Never delete it.
- The repo-and-workflow thread pushes branches and opens pull requests; a branch merges to
  `main` only with green CI.
- In a fresh container, trust the folder once:
  `git config --global --add safe.directory /mnt/attach/project-files/Alfamedomega`
  (and the same for `/mnt/project-files/Alfamedomega`).

### Versions and releases

Semantic versioning in `project(VERSION ...)` of the root `CMakeLists.txt`. Releases are
tagged `vMAJOR.MINOR.PATCH`; signing, notarization and installers run only on tags
(see `docs/packaging/packaging-plan.md`). Model weights are versioned separately
(`<tier>-<version>`) and never committed to git.

## Decisions

Anything that is hard to reverse (a dependency, a file format, plugin identity codes, the
model's output representation) gets an ADR in `docs/decisions/`, numbered in order, with
status `Proposed` until Sinin confirms it.
