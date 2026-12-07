---
name: zword-re
description: Fast whole-binary reverse engineering via the local `zword` Rust CLI (PE, ELF, Mach-O, .NET CIL, Android DEX/APK, JVM, WASM, firmware). Load ONLY when inspecting, disassembling, decompiling, finding callers/strings/vtables, or diffing compiled binaries.
---

# Zword Fast Binary Reverse Engineering

Use `zword` (standalone Rust binary, JSON stdout, millisecond startup) instead of slow ad-hoc Python disassembly scripts whenever `zword` is installed on `PATH`.

## Preflight
1. Verify `zword --version` succeeds. If `zword` is not installed, fall back cleanly to Python (`pefile` / `capstone` / `objdump` / `readelf`) or `rea`.
2. Note: `zword` creates a local `./.zword` cache in the current working directory unless `--store <dir>` is passed. Pass a **user-owned** directory such as `--store ~/zword/store` (do **not** use `%TEMP%` on Windows — `zword` rejects shared/world-writable temp folders for security, and avoid dirtying git repos with `./.zword`).

## Verified High-Signal Commands

Run these directly via `terminal` (all commands auto-import `<file>` on first use — no full sweep needed):

```bash
# 1. Binary overview: arch, entry points (CRT + user_entry), segments, PDB/CodeView, mitigations
zword inspect <file>

# 2. Search functions by name or substring
zword find-function <file> <name> --contains

# 3. Decompile a function by symbol or hex address to clean typed C pseudocode
zword decompile <file> <name-or-0xaddress> --text

# 4. Find callers / xrefs (optionally inspect call arguments and decompile top callers)
zword callers <file> <name-or-0xaddress>

# 5. Locate strings and their code xrefs
zword find-string <file> <text>

# 6. PE imports, exports, and resources (manifests, version info, string tables)
zword pe-imports <file>
zword pe-exports <file>
zword resources <file>

# 7. C++ RTTI classes, vtables, constructors, and virtual methods (MSVC & Itanium)
zword classes <file>
zword class <file> <ClassName>

# 8. Managed (.NET CIL / Android DEX / JVM / WASM) inspection
zword cil-decompile <file> <method-token>
zword dex-decompile <file> <method>
zword jvm-decompile <file> <method>
```

## Working Rules
- **Start with `zword inspect <file>`** to grab `entry_points` (e.g. `wmain` / `main`), architecture, and segments in ~20 ms.
- **Stay evidence-backed:** cite exact hex addresses (`0x...`), section/file offsets, and symbol names returned by `zword`. Never guess unverified offsets or struct layouts.
- **Keep repos clean:** pass `--store ~/zword/store` (user-owned, not `%TEMP%` on Windows) so `./.zword` is never committed to a git repo.
- **For binary patching:** always inspect changes with `zword patch-preview` before writing a copy with `zword patch-write` (never overwrite an original binary in place without user approval).
