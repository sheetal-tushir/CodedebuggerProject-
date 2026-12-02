# -*- coding: utf-8 -*-
"""
sandbox.py
==========
Safe multi-language runtime sandbox, toolchain discovery, and execution engine for CodeDebugger.
Supports: Python, JavaScript, TypeScript, Java, C, C++ and C#.
"""

import ast
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SECURITY_PATTERNS = [
    (r"\b(os\.system|subprocess\.Popen|subprocess\.call|subprocess\.run)\s*\(", "Command Execution", "high"),
    (r"\b(__import__|importlib\.import_module)\s*\(", "Dynamic Import", "high"),
    (r"\b(eval|exec|compile)\s*\(", "Dynamic Code Execution", "high"),
    (r"\b(shutil\.rmtree|os\.remove|os\.unlink)\s*\(", "Destructive File Operation", "high"),
]

def static_security_scan(code: str) -> List[Dict]:
    findings = []
    for pattern, label, severity in _SECURITY_PATTERNS:
        for match in re.finditer(pattern, code, re.IGNORECASE):
            findings.append({"label": label, "severity": severity})
    return findings

SANDBOX_TIMEOUT_SECONDS: Optional[int] = None
MAX_OUTPUT_CHARS = 10000
MAX_SOURCE_CHARS = 1_000_000

# ==========================================
# TOOLCHAIN DISCOVERY & ENVIRONMENT SETUP
# ==========================================
_DISCOVERED_TOOLS: Dict[str, str] = {}
_TOOL_VERSIONS: Dict[str, str] = {}
_DISCOVERY_INITIALIZED = False

def _search_project_and_user_local_dirs() -> List[str]:
    """Gather project-local, user-local, and portable tool directory paths."""
    candidates = []
    workspace_root = os.path.dirname(os.path.abspath(__file__))

    # Project-local directories
    for folder_name in [".tools", "toolchains", "runtime", "vendor", "bin"]:
        local_dir = os.path.join(workspace_root, folder_name)
        if os.path.isdir(local_dir):
            candidates.append(local_dir)
            # Also include subdirectories like .tools/w64devkit/bin, .tools/jdk/bin
            for sub in glob.glob(os.path.join(local_dir, "**", "bin"), recursive=True):
                if os.path.isdir(sub):
                    candidates.append(sub)

    # User-local directories
    home = os.path.expanduser("~")
    user_tools = [
        os.path.join(home, ".tools"),
        os.path.join(home, ".deno", "bin"),
        os.path.join(home, ".bun", "bin"),
        os.path.join(home, ".volta", "bin"),
        os.path.join(home, "AppData", "Roaming", "npm"),
        os.path.join(home, "AppData", "Local", "Programs"),
        os.path.join(home, "AppData", "Local", "Microsoft", "WinGet", "Links"),
        os.path.join(home, "scoop", "shims"),
    ]
    for ut in user_tools:
        if os.path.isdir(ut):
            candidates.append(ut)
            for sub in glob.glob(os.path.join(ut, "**", "bin"), recursive=True):
                if os.path.isdir(sub):
                    candidates.append(sub)

    return candidates

def discover_toolchains() -> Dict[str, str]:
    """
    Search system paths, environment variables, known standard installation directories,
    package managers (npm, winget, scoop, choco), and project-local portable tool directories (.tools/)
    to find installed compilers, interpreters, and runtime tools across Windows, Linux, and macOS.
    Automatically prepends found tool directories to PATH.
    """
    global _DISCOVERED_TOOLS, _DISCOVERY_INITIALIZED

    tools: Dict[str, str] = {}
    extra_paths: List[str] = []

    def _add_if_exists(tool_key: str, candidate_path: Optional[str]):
        if not candidate_path:
            return
        if os.path.isfile(candidate_path) and os.access(candidate_path, os.X_OK if sys.platform != "win32" else os.R_OK):
            tools[tool_key] = candidate_path
            parent_dir = os.path.dirname(candidate_path)
            if parent_dir not in extra_paths:
                extra_paths.append(parent_dir)

    # Add project-local & user-local tool directories to path search
    local_tool_dirs = _search_project_and_user_local_dirs()
    for ltd in local_tool_dirs:
        if ltd not in extra_paths:
            extra_paths.append(ltd)

    # 1. Python
    tools["python"] = sys.executable

    # 2. Node.js / JavaScript
    node_exe = shutil.which("node")
    if not node_exe:
        candidates = [
            r"C:\Program Files\nodejs\node.exe",
            r"C:\Program Files (x86)\nodejs\node.exe",
            os.path.expanduser(r"~\AppData\Roaming\npm\node.exe"),
            os.path.expanduser(r"~\AppData\Local\Programs\node.exe"),
            "/usr/local/bin/node",
            "/usr/bin/node",
            "/opt/homebrew/bin/node",
        ]
        for c in candidates:
            if os.path.isfile(c):
                node_exe = c
                break
    if node_exe:
        _add_if_exists("node", node_exe)
        tools["javascript"] = tools["node"]
    elif sys.platform == "darwin":
        jsc_candidate = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
        if os.path.isfile(jsc_candidate):
            tools["jsc"] = jsc_candidate
            tools["javascript"] = jsc_candidate

    # 3. TypeScript (tsc, tsx, ts-node, deno, bun)
    for ts_tool in ["tsc", "tsx", "ts-node", "deno", "bun"]:
        found_ts = shutil.which(ts_tool)
        if not found_ts and sys.platform == "win32":
            win_candidates = [
                os.path.expanduser(rf"~\AppData\Roaming\npm\{ts_tool}.cmd"),
                os.path.expanduser(rf"~\AppData\Roaming\npm\{ts_tool}.exe"),
                rf"C:\Program Files\nodejs\{ts_tool}.cmd",
                os.path.expanduser(rf"~\.deno\bin\{ts_tool}.exe"),
                os.path.expanduser(rf"~\.bun\bin\{ts_tool}.exe"),
            ]
            for wc in win_candidates:
                if os.path.isfile(wc):
                    found_ts = wc
                    break
        if found_ts:
            _add_if_exists(ts_tool, found_ts)

    # 4. Java / JDK (javac, java)
    javac_exe = shutil.which("javac")
    java_exe = shutil.which("java")

    if not javac_exe or not java_exe:
        jdk_search_dirs = [
            os.environ.get("JAVA_HOME", ""),
            os.environ.get("JDK_HOME", ""),
            os.path.expanduser(r"~/.tools/jdk17"),
            os.path.expanduser(r"~/.tools/jdk21"),
            r"C:\Program Files\Java",
            r"C:\Program Files\Microsoft",
            r"C:\Program Files\Eclipse Adoptium",
            r"C:\Program Files\Semeru",
            r"C:\Program Files (x86)\Java",
            "/usr/lib/jvm",
            "/Library/Java/JavaVirtualMachines",
        ]
        found_javac = None
        found_java = None
        for root in jdk_search_dirs:
            if not root or not os.path.exists(root):
                continue
            direct_javac = os.path.join(root, "bin", "javac.exe" if sys.platform == "win32" else "javac")
            direct_java = os.path.join(root, "bin", "java.exe" if sys.platform == "win32" else "java")
            if os.path.isfile(direct_javac) and os.path.isfile(direct_java):
                found_javac = direct_javac
                found_java = direct_java
                break
            sub_javacs = glob.glob(os.path.join(root, "**", "bin", "javac.exe" if sys.platform == "win32" else "javac"), recursive=True)
            if sub_javacs:
                found_javac = sub_javacs[0]
                bin_dir = os.path.dirname(found_javac)
                sibling_java = os.path.join(bin_dir, "java.exe" if sys.platform == "win32" else "java")
                if os.path.isfile(sibling_java):
                    found_java = sibling_java
                break

        if found_javac:
            javac_exe = found_javac
        if found_java:
            java_exe = found_java

    # On macOS, verify javac is not an unconfigured stub prompting for install
    if sys.platform == "darwin" and javac_exe:
        try:
            chk = subprocess.run([javac_exe, "-version"], capture_output=True, text=True, timeout=2)
            if chk.returncode != 0 or "Unable to locate a Java Runtime" in (chk.stderr + chk.stdout):
                javac_exe = None
                java_exe = None
        except Exception:
            javac_exe = None
            java_exe = None

    _add_if_exists("javac", javac_exe)
    _add_if_exists("java", java_exe)

    # 5. C / C++ (GCC, G++, Clang, Clang++)
    gcc_exe = shutil.which("gcc")
    gpp_exe = shutil.which("g++")
    clang_exe = shutil.which("clang")
    clangpp_exe = shutil.which("clang++")

    if not gcc_exe or not gpp_exe:
        c_search_dirs = [
            os.path.expanduser(r"~/.tools/w64devkit"),
            r"C:\msys64\mingw64",
            r"C:\msys64\ucrt64",
            r"C:\msys64\clang64",
            r"C:\MinGW",
            r"C:\Program Files\LLVM",
            "/usr/bin",
            "/usr/local/bin",
            "/opt/homebrew/bin",
        ]
        for root in c_search_dirs:
            if not root or not os.path.exists(root):
                continue
            sub_gccs = glob.glob(os.path.join(root, "**", "bin", "gcc.exe" if sys.platform == "win32" else "gcc"), recursive=True)
            if sub_gccs:
                gcc_exe = sub_gccs[0]
                bin_dir = os.path.dirname(gcc_exe)
                sibling_gpp = os.path.join(bin_dir, "g++.exe" if sys.platform == "win32" else "g++")
                if os.path.isfile(sibling_gpp):
                    gpp_exe = sibling_gpp
                break

    _add_if_exists("gcc", gcc_exe)
    _add_if_exists("g++", gpp_exe)
    _add_if_exists("clang", clang_exe)
    _add_if_exists("clang++", clangpp_exe)

    # 6. C# (csc, dotnet)
    csc_exe = shutil.which("csc")
    if not csc_exe and sys.platform == "win32":
        csc_candidates = [
            r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
            r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
        ]
        for c in csc_candidates:
            if os.path.isfile(c):
                csc_exe = c
                break
    _add_if_exists("csc", csc_exe)
    _add_if_exists("dotnet", shutil.which("dotnet"))

    # Update PATH with discovered paths
    if extra_paths:
        current_path = os.environ.get("PATH", "")
        paths_to_add = [p for p in extra_paths if p not in current_path.split(os.pathsep)]
        if paths_to_add:
            os.environ["PATH"] = os.pathsep.join(paths_to_add) + os.pathsep + current_path

    _DISCOVERED_TOOLS = tools
    _DISCOVERY_INITIALIZED = True
    return tools

discover_toolchains()

def get_tool(tool_name: str) -> Optional[str]:
    """Retrieve discovered executable path for a given tool or language."""
    if not _DISCOVERY_INITIALIZED:
        discover_toolchains()

    t = (tool_name or "").strip().lower()
    if t in ("c",):
        return _DISCOVERED_TOOLS.get("gcc") or _DISCOVERED_TOOLS.get("clang") or shutil.which("gcc") or shutil.which("clang")
    if t in ("cpp", "c++", "cc", "cxx"):
        return _DISCOVERED_TOOLS.get("g++") or _DISCOVERED_TOOLS.get("clang++") or shutil.which("g++") or shutil.which("clang++")
    if t in ("js", "javascript"):
        return _DISCOVERED_TOOLS.get("node") or _DISCOVERED_TOOLS.get("jsc") or shutil.which("node")
    if t in ("ts", "typescript"):
        return _DISCOVERED_TOOLS.get("tsc") or _DISCOVERED_TOOLS.get("tsx") or _DISCOVERED_TOOLS.get("node") or _DISCOVERED_TOOLS.get("jsc")
    if t in ("cs", "csharp"):
        return _DISCOVERED_TOOLS.get("csc") or _DISCOVERED_TOOLS.get("dotnet") or shutil.which("csc") or shutil.which("dotnet")
    if t in ("py", "python", "python3"):
        return sys.executable or _DISCOVERED_TOOLS.get("python") or shutil.which("python3")

    if tool_name in _DISCOVERED_TOOLS:
        tool = _DISCOVERED_TOOLS.get(tool_name)
        if tool and os.path.exists(tool):
            return tool
        return None
    found = shutil.which(tool_name)
    if found:
        if sys.platform == "darwin" and tool_name in ("javac", "java"):
            return None
        _DISCOVERED_TOOLS[tool_name] = found
    return found

def get_tool_version(tool_name: str) -> Optional[str]:
    """Retrieve version string for an executable tool."""
    global _TOOL_VERSIONS
    if tool_name in _TOOL_VERSIONS:
        return _TOOL_VERSIONS[tool_name]

    exe = get_tool(tool_name)
    if not exe:
        return None

    flag_map = {
        "python": ["--version"],
        "node": ["-v"],
        "tsc": ["-v"],
        "tsx": ["--version"],
        "javac": ["-version"],
        "java": ["-version"],
        "gcc": ["--version"],
        "g++": ["--version"],
        "clang": ["--version"],
        "clang++": ["--version"],
        "dotnet": ["--version"]
    }
    cmd = [exe] + flag_map.get(tool_name, ["--version"])

    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        raw = (res.stdout or res.stderr or "").strip()
        first_line = raw.splitlines()[0] if raw.splitlines() else raw
        _TOOL_VERSIONS[tool_name] = first_line[:60]
        return _TOOL_VERSIONS[tool_name]
    except Exception:
        return None

def get_all_toolchains_diagnostic() -> Dict[str, Dict[str, Any]]:
    """Return comprehensive diagnostic status of all 9+ supported languages."""
    discover_toolchains()
    languages = [
        ("Python", "python", "python", "sys.executable"),
        ("JavaScript", "javascript", "node", "node"),
        ("TypeScript", "typescript", "tsc", "tsc / tsx"),
        ("Java", "java", "javac", "javac & java"),
        ("C", "c", "gcc", "gcc / clang"),
        ("C++", "cpp", "g++", "g++ / clang++"),
        ("C#", "csharp", "csc", "csc / dotnet")
    ]

    diagnostic: Dict[str, Dict[str, Any]] = {}
    for display_name, lang_key, primary_tool, tool_desc in languages:
        avail = language_runtime_available(lang_key)
        exe_path = get_tool(primary_tool)
        version = get_tool_version(primary_tool) if exe_path else None
        
        status = "AVAILABLE" if avail else "MISSING"
        val_mode = "compiler" if lang_key in ("c", "cpp", "java", "csharp", "typescript") else "syntax_lint"
        if not avail:
            val_mode = "unavailable"

        reason = "" if avail else f"Required toolchain ({tool_desc}) not found in PATH or standard paths."
        install_hint = ""
        if not avail:
            if lang_key == "typescript":
                install_hint = "Run: npm install -g typescript tsx"

        diagnostic[display_name] = {
            "language": display_name,
            "lang_key": lang_key,
            "tool": primary_tool,
            "path": exe_path,
            "version": version,
            "available": avail,
            "validation_mode": val_mode,
            "execution_supported": avail,
            "status": status,
            "reason": reason,
            "install_hint": install_hint,
        }

    return diagnostic

def _limit_resources():
    try:
        import resource
        # Memory, process count and file size limits preserved for security isolation without artificial CPU timers
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
    except Exception:
        pass

def language_runtime_available(language: str) -> bool:
    """Check if the compiler/runtime for a given language is genuinely available on this system."""
    language = (language or "").strip().lower()
    if language in ("python", "py", "python3"):
        return True
    if language in ("js", "javascript"):
        return get_tool("node") is not None or get_tool("jsc") is not None
    if language in ("ts", "typescript"):
        return any(get_tool(x) is not None for x in ("tsc", "tsx", "ts-node", "deno", "bun")) or get_tool("node") is not None or get_tool("jsc") is not None
    if language == "java":
        return get_tool("javac") is not None and get_tool("java") is not None
    if language in ("cpp", "c++", "cc", "cxx"):
        return get_tool("g++") is not None or get_tool("clang++") is not None
    if language == "c":
        return get_tool("gcc") is not None or get_tool("clang") is not None
    if language in ("csharp", "cs", "c#"):
        return get_tool("csc") is not None or get_tool("dotnet") is not None
    return False

def preflight_check_imports(code: str, known_local_modules: Optional[set] = None) -> List[str]:
    """Check for missing third-party python imports."""
    known_local_modules = known_local_modules or set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                seen.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            seen.add(node.module.split(".")[0])
    missing = []
    for name in sorted(seen):
        if name in known_local_modules:
            continue
        try:
            available = importlib.util.find_spec(name) is not None
        except (ImportError, AttributeError, ValueError):
            available = False
        if not available:
            missing.append(name)
    return missing

def extract_diagnostic_location(text: str, language: str = "") -> Optional[Dict[str, Any]]:
    """Extract line number, column number, and error message from compiler/runtime diagnostic output."""
    if not text or not text.strip():
        return None

    lang = (language or "").strip().lower()

    # 3. Python: File "main.py", line 10
    py_matches = list(re.finditer(r'File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+([^\n\r]+))?', text))
    if py_matches:
        last_m = py_matches[-1]
        msg_match = re.search(r"([A-Za-z0-9_]+Error|[A-Za-z0-9_]+Exception):\s*([^\n\r]+)", text)
        msg = f"{msg_match.group(1)}: {msg_match.group(2)}" if msg_match else ""
        return {"file": last_m.group(1), "line": int(last_m.group(2)), "col": None, "message": msg}

    # 4. Java: Main.java:12: error: ... OR at Main.main(Main.java:15)
    java_comp = re.search(r"([A-Za-z0-9_\-\./\\]+\.java):(\d+):\s*(?:error|warning):\s*([^\n\r]+)", text, re.I)
    if java_comp:
        return {"file": java_comp.group(1), "line": int(java_comp.group(2)), "col": None, "message": java_comp.group(3).strip()}
    java_run = re.search(r"\bat\s+[A-Za-z0-9_.$]+\(([A-Za-z0-9_\-\./\\]+\.java):(\d+)\)", text)
    if java_run:
        ex_match = re.search(r"([A-Za-z0-9_.]+(?:Exception|Error)):\s*([^\n\r]*)", text)
        msg = f"{ex_match.group(1)}: {ex_match.group(2)}" if ex_match else "Runtime Exception"
        return {"file": java_run.group(1), "line": int(java_run.group(2)), "col": None, "message": msg}

    # 4b. C# (csc / dotnet): Check.cs(10,5): error CS0103: ...
    cs_match = re.search(r"([A-Za-z0-9_\-\./\\]+\.cs)(?:\((\d+),(\d+)\)|:(\d+):(\d+))\s*:\s*(?:error|warning)\s*(CS\d+)?:\s*([^\n\r]+)", text, re.I)
    if cs_match:
        file_p = cs_match.group(1)
        line = int(cs_match.group(2) or cs_match.group(4))
        col = int(cs_match.group(3) or cs_match.group(5))
        code = cs_match.group(6) or ""
        msg = cs_match.group(7).strip() if cs_match.group(7) else ""
        return {"file": file_p, "line": line, "col": col, "code": code, "message": msg}

    # 5. TypeScript / JavaScript (tsc / tsx / node): main.ts(10,5): error TS2322: ... OR main.ts:10:5 - error TS...
    ts_match = re.search(r"([A-Za-z0-9_\-\./\\]+)(?:\((\d+),(\d+)\)|:(\d+):(\d+))\s*(?:-\s*error\s*(TS\d+|CS\d+)?:\s*|:\s*error\s*(TS\d+|CS\d+)?:\s*|\s*:\s*)([^\n\r]+)", text)
    if ts_match:
        file_p = ts_match.group(1)
        line = int(ts_match.group(2) or ts_match.group(4))
        col = int(ts_match.group(3) or ts_match.group(5))
        code = ts_match.group(6) or ts_match.group(7) or ""
        msg = ts_match.group(8).strip() if ts_match.group(8) else ""
        return {"file": file_p, "line": line, "col": col, "code": code, "message": msg}

    # 6. JavaScript Node runtime stack trace: at ... (main.js:10:5)
    js_run = re.search(r"\bat\s+(?:.*?\s+\()?(?:.*?[/\\])?([A-Za-z0-9_\-\.]+):(\d+):(\d+)\)?", text)
    if js_run:
        ex_match = re.search(r"([A-Za-z0-9_]+Error):\s*([^\n\r]+)", text)
        msg = f"{ex_match.group(1)}: {ex_match.group(2)}" if ex_match else ""
        return {"file": js_run.group(1), "line": int(js_run.group(2)), "col": int(js_run.group(3)), "message": msg}

    # 6. C / C++ (GCC/Clang): file.ext:10:5: error: ...
    c_match = re.search(r"([A-Za-z0-9_\-\./\\]+\.[a-zA-Z0-9]+):(\d+):(?:(\d+):)?\s*(?:(?:fatal\s+)?error|warning|note)?:\s*([^\n\r]+)", text, re.I)
    if c_match:
        col = int(c_match.group(3)) if c_match.group(3) else None
        return {"file": c_match.group(1), "line": int(c_match.group(2)), "col": col, "message": c_match.group(4).strip()}

    # 9. Generic line:col match: file:10:5
    gen_match = re.search(r"([A-Za-z0-9_\-\./\\]+):(\d+):(?:(\d+):)?\s*(.*)", text)
    if gen_match:
        try:
            line = int(gen_match.group(2))
            col = int(gen_match.group(3)) if gen_match.group(3) else None
            msg = gen_match.group(4).strip()
            return {"file": gen_match.group(1), "line": line, "col": col, "message": msg}
        except (ValueError, IndexError):
            pass

    return None

def _empty_result(
    reason: str,
    stage: str = "preflight",
    error_type: str = "preflight",
    unsupported: bool = False,
    tool: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "blocked": error_type == "security",
        "block_reason": reason if error_type == "security" else "",
        "stage": stage,
        "findings": [],
        "stdout": "",
        "stderr": reason,
        "returncode": None,
        "timed_out": False,
        "duration": 0.0,
        "error_type": error_type,
        "unsupported": unsupported,
        "command": [],
        "tool": tool,
        "diagnostic": reason,
        "location": extract_diagnostic_location(reason),
    }

def _safe_decode(val: Any) -> str:
    """Safely decode bytes/strings with robust multi-encoding fallback for Windows/Linux."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (bytes, bytearray)):
        for enc in ("utf-8", "utf-16", "cp1252", "latin-1"):
            try:
                return val.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue
        return val.decode("utf-8", errors="replace")
    return str(val)

def _trim(value) -> str:
    val_str = _safe_decode(value)
    if len(val_str) > MAX_OUTPUT_CHARS:
        return val_str[: MAX_OUTPUT_CHARS // 2] + "\n...[truncated output]...\n" + val_str[-MAX_OUTPUT_CHARS // 2 :]
    return val_str

def _determine_error_type(stage: str, returncode: Optional[int], stderr: str, stdout: str, timed_out: bool) -> str:
    """Classify the execution/compilation result into a normalized error_type."""
    if timed_out:
        return "timeout"
    if returncode == 0 or (returncode is None and not stderr):
        return "none"

    combined = (stderr + "\n" + stdout).lower()

    if stage in ("preflight", "compile"):
        # Syntax errors
        if any(w in combined for w in ["syntaxerror", "syntax error", "parse error", "expected ';'", "unexpected token",
                                       "illegal start of expression", "reached end of file while parsing", "expected one of"]):
            return "syntax"
        # Type errors during compilation / type-checking
        if any(w in combined for w in ["incompatible types", "cannot be converted to", "mismatched types", "typeerror",
                                       "type mismatch", "cannot borrow", "borrow of moved value", "lifetime",
                                       "ts2322", "ts2345", "ts2304", "cannot use", "invalid operation"]):
            return "type"
        # Missing modules / imports / packages
        if any(w in combined for w in ["package does not exist", "cannot find module", "cannot find package",
                                       "modulenotfounderror", "importerror", "no such file or directory"]):
            return "import"
        return "compilation"

    if stage == "run":
        if "syntaxerror" in combined or "parse error" in combined:
            return "syntax"
        if "typeerror" in combined:
            return "type"
        if any(w in combined for w in ["importerror", "modulenotfounderror", "cannot find module", "loaderror"]):
            return "import"
        if any(w in combined for w in ["nullpointerexception", "indexerror", "out of bounds", "indexoutofrange",
                                       "segmentation fault", "sigsegv", "panic:", "panicked at", "zerodivisionerror",
                                       "referenceerror", "rangeerror", "fatal error", "uncaught exception"]):
            return "runtime"
        return "runtime" if stderr else "process_failure"

    return "error"

def _execute(args: List[str], cwd: str, timeout: Optional[int] = None, stage: str = "run") -> Dict[str, Any]:
    if not args:
        return _empty_result("No executable command was supplied.", stage=stage)
    env = dict(os.environ)
    if "PATH" not in env:
        env["PATH"] = ""
    env["TMPDIR"] = tempfile.gettempdir()
    env["TEMP"] = tempfile.gettempdir()
    env["TMP"] = tempfile.gettempdir()

    kwargs = dict(args=args, cwd=cwd, capture_output=True, env=env)
    if timeout is not None and int(timeout) > 0:
        kwargs["timeout"] = int(timeout)
    if sys.platform != "win32":
        kwargs["preexec_fn"] = _limit_resources

    start = time.time()
    try:
        result = subprocess.run(**kwargs)
        duration = round(time.time() - start, 3)
        stdout = _trim(result.stdout)
        stderr = _trim(result.stderr)
        # Some compilers like csc.exe output errors to stdout instead of stderr
        if result.returncode != 0 and not stderr and stdout:
            stderr = stdout

        err_type = _determine_error_type(stage, result.returncode, stderr, stdout, False)
        location = extract_diagnostic_location(stderr or stdout, language=stage)

        return {
            "blocked": False,
            "block_reason": "",
            "stage": stage if result.returncode != 0 else "complete",
            "stdout": stdout,
            "stderr": stderr,
            "returncode": result.returncode,
            "timed_out": False,
            "duration": duration,
            "error_type": err_type,
            "unsupported": False,
            "command": args,
            "tool": os.path.basename(args[0]) if args else None,
            "diagnostic": stderr or stdout,
            "location": location,
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.time() - start, 3)
        stdout = _trim(exc.stdout)
        stderr = _trim(exc.stderr) or "Process timed out."
        return {
            "blocked": False,
            "block_reason": "",
            "stage": stage,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": None,
            "timed_out": True,
            "duration": duration,
            "error_type": "timeout",
            "unsupported": False,
            "command": args,
            "diagnostic": stderr,
            "location": None,
        }
    except FileNotFoundError as exc:
        duration = round(time.time() - start, 3)
        return {
            "blocked": False,
            "block_reason": "",
            "stage": stage,
            "stdout": "",
            "stderr": f"Toolchain executable not found: {exc}",
            "returncode": 127,
            "timed_out": False,
            "duration": duration,
            "error_type": "toolchain_unavailable",
            "unsupported": True,
            "command": args,
            "tool": os.path.basename(args[0]) if args else None,
            "diagnostic": f"Executable not found: {exc}",
            "location": None,
        }
    except (PermissionError, OSError) as exc:
        duration = round(time.time() - start, 3)
        exc_str = str(exc)
        is_security_blocked = any(k in exc_str.lower() for k in [
            "application control policy", "blocked this file", "blocked by group policy",
            "operation not permitted", "1260", "4551"
        ])
        return {
            "blocked": is_security_blocked,
            "block_reason": f"Execution blocked by system security policy: {exc}" if is_security_blocked else "",
            "stage": stage,
            "stdout": "",
            "stderr": f"Execution OS error: {exc}",
            "returncode": 1,
            "timed_out": False,
            "duration": duration,
            "error_type": "security" if is_security_blocked else "process_failure",
            "unsupported": False,
            "command": args,
            "tool": os.path.basename(args[0]) if args else None,
            "diagnostic": str(exc),
            "location": None,
        }

def _security_gate(code: str, language: str, force: bool) -> Optional[Dict[str, Any]]:
    if language != "python":
        return None
    findings = static_security_scan(code)
    if isinstance(findings, list):
        high = [f for f in findings if isinstance(f, dict) and f.get("severity") == "high"]
        if high and not force:
            labels = sorted({f.get("label", "Security Risk") for f in high})
            return {
                "blocked": True,
                "block_reason": "Potentially dangerous operations detected (" + ", ".join(labels) + "). Confirm to override.",
                "stage": "preflight",
                "findings": high,
                "stdout": "",
                "stderr": "Execution blocked by security policy.",
                "returncode": None,
                "timed_out": False,
                "duration": 0.0,
                "error_type": "security",
                "unsupported": False,
                "command": [],
                "tool": None,
                "diagnostic": "Execution blocked by security policy.",
                "location": None,
            }
    return None

def _safe_source(code: str) -> Optional[Dict[str, Any]]:
    if len(code) > MAX_SOURCE_CHARS:
        return _empty_result(f"Source exceeds sandbox limit of {MAX_SOURCE_CHARS} characters.", stage="preflight")
    return None

def _write(tmpdir: str, filename: str, code: str) -> str:
    path = os.path.join(tmpdir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(code)
    return path

def _java_main_class_and_package(code: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract class containing main() or public class, and package name."""
    pkg_match = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", code, re.MULTILINE)
    package_name = pkg_match.group(1) if pkg_match else None

    # 1. Public class
    pub_match = re.search(r"\bpublic\s+(?:final\s+|abstract\s+)?class\s+([A-Za-z_$][\w$]*)\b", code)
    if pub_match:
        return pub_match.group(1), package_name

    # 2. Class containing static void main
    main = re.compile(r"\bstatic\s+void\s+main\s*\(\s*(?:String\s*\[\]|String\.\.\.)\s+\w+\s*\)")
    for match in re.finditer(r"\bclass\s+([A-Za-z_$][\w$]*)\b", code):
        after_class = code[match.end():]
        if main.search(after_class):
            return match.group(1), package_name

    # 3. Any class
    any_class = re.search(r"\bclass\s+([A-Za-z_$][\w$]*)\b", code)
    if any_class:
        return any_class.group(1), package_name

    return None, package_name

# ==========================================
# SPECIFIC LANGUAGE EXECUTION PIPELINES
# ==========================================

def _run_c(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """C execution: compile with gcc/clang -> if compile succeeds, execute binary."""
    compiler = get_tool("gcc") or get_tool("clang")
    if not compiler:
        return _empty_result("C compiler (gcc or clang) is not installed on this system.", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

    script = _write(tmpdir, "main.c", code)
    binary = os.path.join(tmpdir, "program.exe" if sys.platform == "win32" else "program")

    # 1. Compile with C11, no optimizations, all warnings
    cmd = [compiler, "-std=c11", "-O0", "-Wall", script, "-o", binary]
    compile_res = _execute(cmd, tmpdir, timeout, stage="compile")
    if compile_res["returncode"] != 0:
        compile_res["stage"] = "compile"
        return compile_res

    # 2. Run compiled binary
    run_res = _execute([binary], tmpdir, timeout, stage="run")
    return run_res

def _run_cpp(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """C++ execution: compile with g++/clang++ -> if compile succeeds, execute binary."""
    compiler = get_tool("g++") or get_tool("clang++")
    if not compiler:
        return _empty_result("C++ compiler (g++ or clang++) is not installed on this system.", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

    script = _write(tmpdir, "main.cpp", code)
    binary = os.path.join(tmpdir, "program.exe" if sys.platform == "win32" else "program")

    # 1. Compile with C++17
    cmd = [compiler, "-std=c++17", "-O0", "-Wall", script, "-o", binary]
    compile_res = _execute(cmd, tmpdir, timeout, stage="compile")
    if compile_res["returncode"] != 0:
        compile_res["stage"] = "compile"
        return compile_res

    # 2. Run compiled binary
    run_res = _execute([binary], tmpdir, timeout, stage="run")
    return run_res

def _skip_js_str_or_comment(src: str, idx: int) -> Optional[int]:
    """Return index immediately after string/comment starting at idx, or None."""
    n = len(src)
    ch = src[idx]
    nxt = src[idx + 1] if idx + 1 < n else ""
    if ch == "/" and nxt == "/":
        j = src.find("\n", idx + 2)
        return n if j == -1 else j
    if ch == "/" and nxt == "*":
        j = src.find("*/", idx + 2)
        return n if j == -1 else j + 2
    if ch in ("'", '"', "`"):
        j = idx + 1
        while j < n:
            if src[j] == "\\":
                j += 2
                continue
            if src[j] == ch:
                return j + 1
            j += 1
        return n
    return None


def _skip_ts_type_expr(src: str, idx: int, stop_chars: set, stop_on_arrow: bool = False) -> int:
    """Advance past a TypeScript type expression while respecting balanced delimiters."""
    n = len(src)
    paren = brace = bracket = angle = 0
    j = idx
    while j < n:
        skipped = _skip_js_str_or_comment(src, j)
        if skipped is not None:
            j = skipped
            continue
        ch = src[j]
        if paren == 0 and brace == 0 and bracket == 0 and angle == 0:
            if stop_on_arrow and src[j:j + 2] == "=>":
                return j
            if ch in stop_chars:
                if ch == "=" and src[j:j + 2] == "=>":
                    j += 2
                    continue
                return j
        if ch == "(":
            paren += 1
        elif ch == ")":
            if paren == 0 and ")" in stop_chars:
                return j
            paren = max(0, paren - 1)
        elif ch == "{":
            if paren == 0 and brace == 0 and bracket == 0 and angle == 0 and "{" in stop_chars:
                k = j + 1
                b_depth = 1
                while k < n and b_depth > 0:
                    sk = _skip_js_str_or_comment(src, k)
                    if sk is not None:
                        k = sk
                        continue
                    if src[k] == "{":
                        b_depth += 1
                    elif src[k] == "}":
                        b_depth -= 1
                    k += 1
                rest = src[k:].lstrip()
                if rest.startswith(("{", "=>", "|", "&", "[")):
                    j = k
                    continue
                return j
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "<":
            angle += 1
        elif ch == ">":
            if j > 0 and src[j - 1] == "=":
                pass
            else:
                angle = max(0, angle - 1)
        j += 1
    return j


def _strip_typescript_types(code: str) -> str:
    """Best-effort TypeScript type-annotation stripper for JS-runtime fallback when tsc is absent."""
    if not code or not code.strip():
        return code

    n = len(code)
    out: List[str] = []
    i = 0
    while i < n:
        skipped = _skip_js_str_or_comment(code, i)
        if skipped is not None:
            out.append(code[i:skipped])
            i = skipped
            continue

        line_start = (i == 0 or code[i - 1] == "\n")
        if line_start:
            ws_end = i
            while ws_end < n and code[ws_end] in (" ", "\t"):
                ws_end += 1
            tail = code[ws_end:]
            if re.match(r"^(?:export\s+)?(?:declare\s+)?interface\s+[A-Za-z_$][\w$]*", tail):
                brace_pos = code.find("{", ws_end)
                if brace_pos != -1:
                    k = brace_pos + 1
                    depth = 1
                    while k < n and depth > 0:
                        sk = _skip_js_str_or_comment(code, k)
                        if sk is not None:
                            k = sk
                            continue
                        if code[k] == "{":
                            depth += 1
                        elif code[k] == "}":
                            depth -= 1
                        k += 1
                    out.append("\n" * code[i:k].count("\n"))
                    i = k
                    continue
            if re.match(r"^(?:export\s+)?type\s+[A-Za-z_$][\w$]*(?:\s*<[^>]*>)?\s*=", tail):
                eq_pos = code.find("=", ws_end)
                k = _skip_ts_type_expr(code, eq_pos + 1, {";", "\n"})
                if k < n and code[k] == ";":
                    k += 1
                out.append("\n" * code[i:k].count("\n"))
                i = k
                continue
            if re.match(r"^(?:import|export)\s+type\b", tail):
                k = code.find(";", ws_end)
                if k == -1:
                    k = code.find("\n", ws_end)
                    if k == -1:
                        k = n
                else:
                    k += 1
                out.append("\n" * code[i:k].count("\n"))
                i = k
                continue

        out.append(code[i])
        i += 1

    def _find_matching_paren(src_s: str, open_idx: int) -> Optional[int]:
        k = open_idx + 1
        depth = 1
        while k < len(src_s) and depth > 0:
            sk = _skip_js_str_or_comment(src_s, k)
            if sk is not None:
                k = sk
                continue
            if src_s[k] == "(":
                depth += 1
            elif src_s[k] == ")":
                depth -= 1
            k += 1
        return (k - 1) if depth == 0 else None

    def _clean_param_slice(src_s: str, p_start: int, params_end: int) -> str:
        parts: List[str] = []
        j = p_start
        while j < params_end:
            sk = _skip_js_str_or_comment(src_s, j)
            if sk is not None:
                parts.append(src_s[j:sk])
                j = sk
                continue
            m_param = re.match(
                r"(\s*(?:\.\.\.)?\s*(?:public|private|protected|readonly)?\s*)([A-Za-z_$][\w$]*|\{[^}]*\}|\[[^\]]*\])\s*(\?)?\s*:",
                src_s[j:params_end],
            )
            if m_param and (j == p_start or src_s[j - 1] in (",", "(")):
                prefix = re.sub(r"\b(?:public|private|protected|readonly)\s+", "", m_param.group(1))
                parts.append(prefix + m_param.group(2))
                j = min(_skip_ts_type_expr(src_s, j + m_param.end(), {",", "=", ")"}), params_end)
                continue
            parts.append(src_s[j])
            j += 1
        return "".join(parts)

    stage1 = "".join(out)
    code = stage1
    n = len(code)
    res: List[str] = []
    i = 0
    while i < n:
        skipped = _skip_js_str_or_comment(code, i)
        if skipped is not None:
            res.append(code[i:skipped])
            i = skipped
            continue

        m_var = re.match(r"\b(let|const|var)\s+([A-Za-z_$][\w$]*)\s*(!)?\s*:", code[i:])
        if m_var and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] in "_$")):
            res.append(f"{m_var.group(1)} {m_var.group(2)}")
            type_start = i + m_var.end()
            i = _skip_ts_type_expr(code, type_start, {"=", ";", "\n"})
            continue

        m_fn = re.match(r"\bfunction\b(\s+[A-Za-z_$][\w$]*)?\s*(?:<[^>{}()]*>)?\s*\(", code[i:])
        if m_fn and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] in "_$")):
            res.append("function" + (m_fn.group(1) or "") + "(")
            p_start = i + m_fn.end()
            close_idx = _find_matching_paren(code, p_start - 1)
            params_end = close_idx if close_idx is not None else n
            res.append(_clean_param_slice(code, p_start, params_end))
            if close_idx is not None:
                res.append(")")
                i = params_end + 1
                m_ret = re.match(r"\s*:", code[i:])
                if m_ret:
                    rt_end = _skip_ts_type_expr(code, i + m_ret.end(), {"{", ";", "\n"}, stop_on_arrow=True)
                    res.append(" ")
                    i = rt_end
                continue
            i = params_end
            continue

        # Arrow function `(params): ReturnType =>` or `(params) =>`
        if code[i] == "(":
            close_idx = _find_matching_paren(code, i)
            if close_idx is not None:
                after = close_idx + 1
                m_ret = re.match(r"\s*:", code[after:])
                is_arrow_or_method = False
                ret_end = after
                if m_ret:
                    ret_end = _skip_ts_type_expr(code, after + m_ret.end(), {"{"}, stop_on_arrow=True)
                    if ret_end < n and (code[ret_end:ret_end + 2] == "=>" or code[ret_end] == "{"):
                        is_arrow_or_method = True
                elif code[after:].lstrip().startswith("=>"):
                    is_arrow_or_method = True
                if is_arrow_or_method:
                    res.append("(")
                    res.append(_clean_param_slice(code, i + 1, close_idx))
                    res.append(")")
                    if m_ret:
                        res.append(" ")
                        i = ret_end
                    else:
                        i = close_idx + 1
                    continue

        if code[i] == ")":
            m_ret = re.match(r"\)\s*:", code[i:])
            if m_ret:
                rt_end = _skip_ts_type_expr(code, i + m_ret.end(), {"{"}, stop_on_arrow=True)
                if rt_end < n and (code[rt_end] == "{" or code[rt_end:rt_end + 2] == "=>"):
                    res.append(") ")
                    i = rt_end
                    continue

        m_as = re.match(r"\s+as\s+[A-Za-z_$][\w$.<>[\]|&\s]*(?=[;,\)\]\.\n]|$)", code[i:])
        if m_as and not re.search(r"\bimport\b[^;\n]*$", "".join(res[-40:])):
            i += m_as.end()
            continue

        res.append(code[i])
        i += 1

    return "".join(res)


def _run_javascript(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """JavaScript execution: syntax check with node/jsc -> execute."""
    node = get_tool("node") or get_tool("jsc")
    if not node:
        return _empty_result("JavaScript runtime (node or jsc) is not installed on this system.", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

    is_jsc = "jsc" in os.path.basename(node).lower()
    if is_jsc:
        raw_script = _write(tmpdir, "check.js", code)
        syntax_res = _execute([node, "-e", f"checkSyntax({json.dumps(raw_script)})"], tmpdir, timeout, stage="preflight")
        if syntax_res["returncode"] != 0:
            syntax_res["error_type"] = "syntax"
            syntax_res["stage"] = "preflight"
            return syntax_res
        shim = "if (typeof console === 'undefined') { var console = { log: print, error: print, warn: print, info: print }; }\n"
        script = _write(tmpdir, "main.js", shim + code)
        run_res = _execute([node, script], tmpdir, timeout, stage="run")
        if run_res["returncode"] != 0 and "SyntaxError" in (run_res["stdout"] + run_res["stderr"]):
            run_res["error_type"] = "syntax"
            run_res["stage"] = "preflight"
        return run_res

    script = _write(tmpdir, "main.js", code)

    # 1. Preflight syntax validation
    check_res = _execute([node, "--check", script], tmpdir, timeout, stage="preflight")
    if check_res["returncode"] != 0:
        check_res["error_type"] = "syntax"
        return check_res

    # 2. Execute script
    run_res = _execute([node, script], tmpdir, timeout, stage="run")
    return run_res

def _run_typescript(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """TypeScript execution: type-check/transpile with tsc -> run JS with node, or run via tsx/ts-node/deno."""
    tsc = get_tool("tsc")
    node = get_tool("node")
    tsx = get_tool("tsx")
    ts_node = get_tool("ts-node")
    deno = get_tool("deno")
    bun = get_tool("bun")

    script = _write(tmpdir, "main.ts", code)

    # Priority 1: Real TypeScript compiler (tsc)
    if tsc and node:
        out_dir = os.path.join(tmpdir, "dist")
        os.makedirs(out_dir, exist_ok=True)
        # Type-check and transpile
        cmd = [tsc, "--target", "es2020", "--module", "commonjs", "--outDir", out_dir, script]
        compile_res = _execute(cmd, tmpdir, timeout, stage="compile")
        if compile_res["returncode"] != 0:
            compile_res["stage"] = "compile"
            return compile_res
        # Execute generated JavaScript
        js_entry = os.path.join(out_dir, "main.js")
        if os.path.exists(js_entry):
            return _execute([node, js_entry], tmpdir, timeout, stage="run")

    # Priority 2: Direct TypeScript runners (tsx, bun, ts-node, deno)
    for runner, runner_cmd in [
        (tsx, [tsx, script]),
        (bun, [bun, "run", script]),
        (ts_node, [ts_node, script]),
        (deno, [deno, "run", "--allow-all", script]),
    ]:
        if runner:
            res = _execute(runner_cmd, tmpdir, timeout, stage="run")
            if res["returncode"] != 0:
                combined = (res["stderr"] + "\n" + res["stdout"])
                if re.search(r"TS\d{4}|Type '.*?' is not assignable|Cannot find name", combined):
                    res["stage"] = "compile"
                    res["error_type"] = "type" if "assignable" in combined or "TS2322" in combined else "compilation"
            return res

    # Priority 3: Lightweight transpilation fallback to JS runtime (jsc / node)
    js_runtime = get_tool("node") or get_tool("jsc")
    if js_runtime:
        clean_code = _strip_typescript_types(code)
        return _run_javascript(clean_code, tmpdir, timeout)

    return _empty_result("TypeScript toolchain is unavailable (tsc, tsx, ts-node, or deno not found).", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

def _run_java(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """Java execution: compile with javac -> execute with java."""
    javac = get_tool("javac")
    java = get_tool("java")

    if not javac or not java:
        return _empty_result("Java JDK (javac & java) is not installed on this system.", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

    class_name, package_name = _java_main_class_and_package(code)
    if not class_name:
        if "void main" not in code and "class" not in code:
            wrapped_code = f"public class Main {{\n    public static void main(String[] args) {{\n{code}\n    }}\n}}"
            class_name = "Main"
            package_name = None
            code = wrapped_code
        else:
            class_name = "Main"

    if package_name:
        rel_path = os.path.join(*package_name.split("."), class_name + ".java")
        full_class = f"{package_name}.{class_name}"
    else:
        rel_path = class_name + ".java"
        full_class = class_name

    script_path = _write(tmpdir, rel_path, code)

    # 1. Compile with javac
    compile_res = _execute([javac, "-encoding", "UTF-8", script_path], tmpdir, timeout, stage="compile")
    if compile_res["returncode"] != 0:
        compile_res["stage"] = "compile"
        return compile_res

    # 2. Run with java
    run_res = _execute([java, "-cp", tmpdir, full_class], tmpdir, timeout, stage="run")
    return run_res

def _run_csharp(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """C# execution: compile with csc/dotnet -> execute binary."""
    csc = get_tool("csc")
    dotnet = get_tool("dotnet")

    if not csc and not dotnet:
        return _empty_result("C# compiler (csc.exe or dotnet) is not installed on this system.", stage="preflight", error_type="toolchain_unavailable", unsupported=True)

    script = _write(tmpdir, "Program.cs", code)
    binary = os.path.join(tmpdir, "Program.exe")

    if csc:
        compile_res = _execute([csc, "/nologo", f"/out:{binary}", script], tmpdir, timeout, stage="compile")
        if compile_res["returncode"] != 0:
            compile_res["stage"] = "compile"
            return compile_res
        return _execute([binary], tmpdir, timeout, stage="run")
    else:
        # ``dotnet run --project <directory>`` requires a project file.  The
        # old path always failed on machines that have the .NET SDK but not csc.
        project = """<Project Sdk=\"Microsoft.NET.Sdk\">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
  </PropertyGroup>
</Project>
"""
        _write(tmpdir, "SandboxProgram.csproj", project)
        return _execute([dotnet, "run", "--project", os.path.join(tmpdir, "SandboxProgram.csproj"), "--no-restore"], tmpdir, timeout, stage="run")

def _run_python(code: str, tmpdir: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """Python execution: ast syntax check -> execute with sys.executable."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {
            "blocked": False,
            "block_reason": "",
            "stage": "preflight",
            "stdout": "",
            "stderr": f"SyntaxError: {e.msg} (line {e.lineno})",
            "returncode": 1,
            "timed_out": False,
            "duration": 0.0,
            "error_type": "syntax",
            "unsupported": False,
            "command": [sys.executable, "-m", "py_compile"],
            "tool": "python",
            "diagnostic": f"SyntaxError: {e.msg} (line {e.lineno})",
            "location": {"file": "main.py", "line": e.lineno, "col": e.offset, "message": e.msg},
        }

    script = _write(tmpdir, "main.py", code)
    return _execute([sys.executable, script], tmpdir, timeout, stage="run")

# ==========================================
# SYNTAX & STATIC COMPILATION VALIDATOR
# ==========================================

def validate_code_syntax(code: str, language: str) -> Tuple[bool, str, str]:
    """
    Fast, best-effort compiler/syntax validation for supported languages.
    Returns: (is_valid: bool, error_message: str, error_type: str).
    If the required toolchain is missing, returns (True, "Validator unavailable", "toolchain_unavailable").
    """
    if not code or not code.strip():
        return True, "", "none"

    language = (language or "python").strip().lower()
    if language in ("py", "python3"):
        language = "python"
    elif language in ("js", "javascript"):
        language = "javascript"
    elif language in ("ts", "typescript"):
        language = "typescript"
    elif language in ("c++", "cpp", "cc", "cxx"):
        language = "cpp"
    elif language in ("c#", "cs", "csharp"):
        language = "csharp"

    with tempfile.TemporaryDirectory(dir=SANDBOX_BASE_DIR) as tmpdir:
        if language == "python":
            try:
                ast.parse(code)
                return True, "", "none"
            except SyntaxError as exc:
                return False, f"SyntaxError: {exc.msg} (line {exc.lineno})", "syntax"

        if language == "javascript":
            node = get_tool("node") or get_tool("jsc")
            if not node:
                return True, "JavaScript validator (node) unavailable.", "toolchain_unavailable"
            is_jsc = "jsc" in os.path.basename(node).lower()
            if is_jsc:
                path = os.path.join(tmpdir, "check.js")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code)
                res = subprocess.run(
                    [node, "-e", f"checkSyntax({json.dumps(path)})"],
                    capture_output=True,
                    timeout=8,
                )
                stderr_s = _safe_decode(res.stderr).strip()
                stdout_s = _safe_decode(res.stdout).strip()
                if res.returncode != 0:
                    return False, (stdout_s or stderr_s), "syntax"
                return True, "", "none"

            path = os.path.join(tmpdir, "check.js")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            res = subprocess.run([node, "--check", path], capture_output=True, timeout=8)
            stderr_s = _safe_decode(res.stderr).strip()
            stdout_s = _safe_decode(res.stdout).strip()
            if res.returncode != 0:
                return False, (stderr_s or stdout_s), "syntax"
            return True, "", "none"

        if language == "typescript":
            tsc = get_tool("tsc")
            if tsc:
                path = os.path.join(tmpdir, "check.ts")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code)
                res = subprocess.run([tsc, "--noEmit", "--pretty", "false", path], capture_output=True, timeout=8)
                stderr_s = _safe_decode(res.stderr).strip()
                stdout_s = _safe_decode(res.stdout).strip()
                if res.returncode != 0:
                    err_msg = stderr_s or stdout_s
                    err_type = "type" if "TS2322" in err_msg or "TS2345" in err_msg or "Type " in err_msg else "syntax"
                    return False, err_msg, err_type
                return True, "", "none"
            js_tool = get_tool("node") or get_tool("jsc")
            if js_tool:
                clean_ts = _strip_typescript_types(code)
                return validate_code_syntax(clean_ts, "javascript")
            return True, "TypeScript validator (tsc) unavailable.", "toolchain_unavailable"

        if language == "java":
            javac = get_tool("javac")
            if not javac:
                return True, "Java validator (javac) unavailable.", "toolchain_unavailable"
            class_name, package_name = _java_main_class_and_package(code)
            if not class_name:
                class_name = "Main"
                if "void main" not in code and "class" not in code:
                    code = f"public class Main {{\n    public static void main(String[] args) {{\n{code}\n    }}\n}}"
            rel_path = os.path.join(*package_name.split("."), class_name + ".java") if package_name else class_name + ".java"
            path = os.path.join(tmpdir, rel_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            res = subprocess.run([javac, "-encoding", "UTF-8", path], capture_output=True)
            stderr_s = _safe_decode(res.stderr).strip()
            stdout_s = _safe_decode(res.stdout).strip()
            if res.returncode != 0:
                err_msg = stderr_s or stdout_s
                err_type = "type" if "incompatible types" in err_msg.lower() else "syntax" if "expected" in err_msg.lower() else "compilation"
                return False, err_msg, err_type
            return True, "", "none"

        if language in ("c", "cpp"):
            compiler = get_tool("g++" if language == "cpp" else "gcc") or get_tool("clang++" if language == "cpp" else "clang")
            if not compiler:
                return True, f"{language.upper()} validator (gcc/g++) unavailable.", "toolchain_unavailable"
            ext = ".cpp" if language == "cpp" else ".c"
            std = "-std=c++17" if language == "cpp" else "-std=c11"
            path = os.path.join(tmpdir, "check" + ext)
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            res = subprocess.run([compiler, std, "-fsyntax-only", path], capture_output=True)
            stderr_s = _safe_decode(res.stderr).strip()
            stdout_s = _safe_decode(res.stdout).strip()
            if res.returncode != 0:
                err_msg = stderr_s or stdout_s
                err_type = "type" if "type" in err_msg.lower() or "conversion" in err_msg.lower() else "syntax"
                return False, err_msg, err_type
            return True, "", "none"

        if language == "csharp":
            csc = get_tool("csc")
            if not csc:
                return True, "C# validator (csc) unavailable.", "toolchain_unavailable"
            path = os.path.join(tmpdir, "Check.cs")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            out_target = os.path.join(tmpdir, "Check.dll")
            res = subprocess.run([csc, "/nologo", "/t:library", f"/out:{out_target}", path], capture_output=True)
            stderr_s = _safe_decode(res.stderr).strip()
            stdout_s = _safe_decode(res.stdout).strip()
            if res.returncode != 0:
                return False, (stderr_s or stdout_s), "compilation"
            return True, "", "none"

        return True, "", "none"

# ==========================================
# PUBLIC ENTRYPOINTS
# ==========================================

SANDBOX_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".sandbox_tmp")
try:
    os.makedirs(SANDBOX_BASE_DIR, exist_ok=True)
except Exception:
    SANDBOX_BASE_DIR = None

def run_code_sandbox(
    code: str,
    timeout: Optional[int] = None,
    force: bool = False,
    language: str = "python",
) -> Dict[str, Any]:
    """
    Execute source code in a safe sandbox; compiled languages compile -> run.
    Returns uniform structured results with stdout, stderr, returncode, stage, error_type, duration, location.
    """
    if not code or not code.strip():
        return _empty_result("No code to run.", stage="preflight")

    language = (language or "python").strip().lower()
    if language in ("py", "python3"):
        language = "python"
    elif language in ("js", "javascript"):
        language = "javascript"
    elif language in ("ts", "typescript"):
        language = "typescript"
    elif language in ("c++", "cpp", "cc", "cxx"):
        language = "cpp"
    elif language in ("c#", "cs", "csharp"):
        language = "csharp"

    limit = _safe_source(code)
    if limit:
        return limit

    if not language_runtime_available(language):
        return {
            **_empty_result(
                f"Toolchain/runtime execution is not available for {language} in this environment.",
                stage="preflight",
                error_type="toolchain_unavailable",
                unsupported=True,
            ),
        }

    gate = _security_gate(code, language, force)
    if gate:
        return gate

    with tempfile.TemporaryDirectory(prefix="code_debugger_", dir=SANDBOX_BASE_DIR) as tmpdir:
        if language == "python":
            return _run_python(code, tmpdir, timeout)
        elif language == "javascript":
            return _run_javascript(code, tmpdir, timeout)
        elif language == "typescript":
            return _run_typescript(code, tmpdir, timeout)
        elif language == "java":
            return _run_java(code, tmpdir, timeout)
        elif language == "c":
            return _run_c(code, tmpdir, timeout)
        elif language == "cpp":
            return _run_cpp(code, tmpdir, timeout)
        elif language == "csharp":
            return _run_csharp(code, tmpdir, timeout)

        return _empty_result(f"Unsupported execution language: {language}", stage="preflight", error_type="unsupported", unsupported=True)

def _project_entry(project_dir: str, entry_relpath: str) -> Optional[str]:
    if not project_dir or not entry_relpath:
        return None
    root = os.path.realpath(project_dir)
    candidate = os.path.realpath(os.path.join(root, entry_relpath))
    try:
        if os.path.commonpath([root, candidate]) != root:
            return None
    except ValueError:
        return None
    return candidate

def detect_project_dependencies(project_dir: str, language: str) -> Dict[str, Any]:
    """Detect project-level dependency configuration files without modifying them."""
    dep_info: Dict[str, Any] = {
        "has_config": False,
        "config_files": [],
        "missing_dependencies": [],
        "notes": "",
    }
    if not project_dir or not os.path.isdir(project_dir):
        return dep_info

    lang = (language or "").strip().lower()
    config_maps = {
        "javascript": ["package.json"],
        "typescript": ["package.json", "tsconfig.json"],
        "python": ["requirements.txt", "pyproject.toml", "setup.py", "Pipfile"],
        "java": ["pom.xml", "build.gradle", "build.gradle.kts"],
    }
    check_files = config_maps.get(lang, [])
    for cf in check_files:
        full_p = os.path.join(project_dir, cf)
        if os.path.isfile(full_p):
            dep_info["has_config"] = True
            dep_info["config_files"].append(cf)

    return dep_info

def run_project_sandbox(
    project_dir: str,
    entry_relpath: str,
    updated_code: Optional[str] = None,
    timeout: Optional[int] = None,
    force: bool = False,
    language: str = "python",
) -> Dict[str, Any]:
    """
    Execute a file in an extracted multi-file project folder, preserving directory structure,
    dependencies, and package declarations.
    """
    language = (language or "python").strip().lower()
    if not language_runtime_available(language):
        return {
            **_empty_result(
                f"Runtime execution isn't available for {language} in this environment.",
                stage="preflight",
                error_type="toolchain_unavailable",
                unsupported=True,
            ),
        }

    if not os.path.isdir(project_dir):
        return _empty_result("Project directory does not exist.")
    entry_path = _project_entry(project_dir, entry_relpath)
    if not entry_path:
        return _empty_result("Invalid project directory or entry path.")
    if updated_code is None and not os.path.isfile(entry_path):
        return _empty_result("Project entry file does not exist.")

    if updated_code is None:
        with open(entry_path, "r", encoding="utf-8", errors="ignore") as handle:
            code_to_check = handle.read()
    else:
        code_to_check = updated_code

    limit = _safe_source(code_to_check)
    if limit:
        return limit
    gate = _security_gate(code_to_check, language, force)
    if gate:
        return gate

    if updated_code is not None:
        try:
            with open(entry_path, "w", encoding="utf-8") as handle:
                handle.write(updated_code)
        except OSError as exc:
            return _empty_result(f"Could not write updated code: {exc}")

    # Python multi-file project
    if language == "python":
        env = dict(os.environ)
        env["PYTHONPATH"] = project_dir + os.pathsep + env.get("PYTHONPATH", "")
        return _execute([sys.executable, entry_relpath], project_dir, timeout, stage="run")

    # JavaScript multi-file project
    if language == "javascript":
        node = get_tool("node") or "node"
        return _execute([node, entry_relpath], project_dir, timeout, stage="run")

    # TypeScript multi-file project
    if language == "typescript":
        tsconfig = os.path.join(project_dir, "tsconfig.json")
        tsc = get_tool("tsc")
        node = get_tool("node")
        if tsc and node and os.path.isfile(tsconfig):
            compile_res = _execute([tsc, "--noEmit"], project_dir, timeout, stage="compile")
            if compile_res["returncode"] != 0:
                return compile_res
        for runner in ["tsx", "bun", "ts-node", "deno"]:
            exe = get_tool(runner)
            if exe:
                cmd = [exe, entry_relpath] if runner != "deno" else [exe, "run", "--allow-all", entry_relpath]
                return _execute(cmd, project_dir, timeout, stage="run")
        return _run_typescript(code_to_check, project_dir, timeout)

    # Java multi-file project
    if language == "java":
        javac = get_tool("javac") or "javac"
        java = get_tool("java") or "java"
        # Compile all .java files in project directory tree
        java_files = glob.glob(os.path.join(project_dir, "**", "*.java"), recursive=True)
        if not java_files:
            java_files = [entry_path]
        compile_res = _execute([javac, "-encoding", "UTF-8", "-cp", project_dir] + java_files, project_dir, timeout, stage="compile")
        if compile_res["returncode"] != 0:
            compile_res["stage"] = "compile"
            return compile_res

        class_name, package_name = _java_main_class_and_package(code_to_check)
        full_class = f"{package_name}.{class_name}" if package_name else (class_name or "Main")
        return _execute([java, "-cp", project_dir, full_class], project_dir, timeout, stage="run")

    # C / C++ multi-file project
    if language in ("c", "cpp"):
        is_cpp = language in ("cpp", "c++")
        compiler = get_tool("g++" if is_cpp else "gcc") or ("g++" if is_cpp else "gcc")
        ext_pattern = "**/*.cpp" if is_cpp else "**/*.c"
        src_files = glob.glob(os.path.join(project_dir, ext_pattern), recursive=True)
        if not src_files:
            src_files = [entry_path]
        binary = os.path.join(project_dir, "project_bin.exe" if sys.platform == "win32" else "project_bin")
        std = "-std=c++17" if is_cpp else "-std=c11"
        compile_res = _execute([compiler, std, "-O0", "-I", project_dir] + src_files + ["-o", binary], project_dir, timeout, stage="compile")
        if compile_res["returncode"] != 0:
            compile_res["stage"] = "compile"
            return compile_res
        return _execute([binary], project_dir, timeout, stage="run")

    return run_code_sandbox(code_to_check, timeout=timeout, force=force, language=language)
