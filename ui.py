import os
import re
import sqlite3
import requests
import urllib.parse
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from streamlit_ace import st_ace
from streamlit_lottie import st_lottie

import history_db as db
from diff_utils import make_side_by_side_diff, diff_stats
from sandbox import run_code_sandbox, run_project_sandbox, preflight_check_imports
from project_loader import (
    extract_zip_project, detect_language, format_project_context,
    known_local_module_names, RUNTIME_SUPPORTED_LANGUAGES,
)
from CodeDebugger import (
    extract_code_block, DEFAULT_ENABLED_FEATURES, run_pipeline_with_tracking,
    get_user_gamification, save_user_gamification, render_auth_modal
)

if "app_initialized" not in st.session_state:
    st.session_state.app_initialized = True

# Optional dependencies
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from report_pdf import build_pdf_report
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    build_pdf_report = None


# Persistent SQLite Connection
def get_db_connection():
    conn = sqlite3.connect("users.db", check_same_thread=False)
    return conn

def init_user_db():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            identifier TEXT PRIMARY KEY,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_user_db()

def _get_user_password(identifier: str):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE identifier = ?", (identifier.lower(),))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

def _save_user_credentials(identifier: str, password: str):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO users (identifier, password) VALUES (?, ?)", (identifier.lower(), password))
    conn.commit()
    conn.close()


def configure_page():
    st.set_page_config(
        page_title="AI-Powered Multi-Agent Code Debugging and Optimization System",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def load_css():
    # Load the full stylesheet when it is available.
    if os.path.exists("style.css"):
        with open("style.css", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)



def load_lottie(url):
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception:
        return None
def particle_background():
    stars_html = "".join(f'<div class="star s{i}"></div>' for i in range(1, 21))
    st.markdown(
        f"""
        <div class="space-backdrop">
            <div class="space-aurora aurora-1"></div>
            <div class="space-aurora aurora-2"></div>
            <div class="space-aurora aurora-3"></div>
            <svg class="curved-trails" viewBox="0 0 1600 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <filter id="glow-cyan" x="-20%" y="-20%" width="140%" height="140%">
                        <feGaussianBlur stdDeviation="3" result="blur1" />
                        <feGaussianBlur stdDeviation="7" result="blur2" />
                        <feMerge>
                            <feMergeNode in="blur2" />
                            <feMergeNode in="blur1" />
                            <feMergeNode in="SourceGraphic" />
                        </feMerge>
                    </filter>
                    <filter id="glow-purple" x="-20%" y="-20%" width="140%" height="140%">
                        <feGaussianBlur stdDeviation="3.5" result="blur1" />
                        <feGaussianBlur stdDeviation="8" result="blur2" />
                        <feMerge>
                            <feMergeNode in="blur2" />
                            <feMergeNode in="blur1" />
                            <feMergeNode in="SourceGraphic" />
                        </feMerge>
                    </filter>
                    <linearGradient id="grad-cyan-1" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#22d3ee" stop-opacity="0" />
                        <stop offset="25%" stop-color="#06b6d4" stop-opacity="0.85" />
                        <stop offset="60%" stop-color="#22d3ee" stop-opacity="0.95" />
                        <stop offset="85%" stop-color="#3b82f6" stop-opacity="0.7" />
                        <stop offset="100%" stop-color="#3b82f6" stop-opacity="0" />
                    </linearGradient>
                    <linearGradient id="grad-purple-1" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#c084fc" stop-opacity="0" />
                        <stop offset="30%" stop-color="#a855f7" stop-opacity="0.9" />
                        <stop offset="70%" stop-color="#8b5cf6" stop-opacity="0.85" />
                        <stop offset="100%" stop-color="#ec4899" stop-opacity="0" />
                    </linearGradient>
                    <linearGradient id="grad-teal-blue" x1="100%" y1="0%" x2="0%" y2="100%">
                        <stop offset="0%" stop-color="#14b8a6" stop-opacity="0" />
                        <stop offset="35%" stop-color="#2dd4bf" stop-opacity="0.85" />
                        <stop offset="75%" stop-color="#38bdf8" stop-opacity="0.9" />
                        <stop offset="100%" stop-color="#60a5fa" stop-opacity="0" />
                    </linearGradient>
                    <linearGradient id="grad-violet-pink" x1="0%" y1="100%" x2="100%" y2="0%">
                        <stop offset="0%" stop-color="#a78bfa" stop-opacity="0" />
                        <stop offset="40%" stop-color="#c084fc" stop-opacity="0.9" />
                        <stop offset="80%" stop-color="#e879f9" stop-opacity="0.8" />
                        <stop offset="100%" stop-color="#ec4899" stop-opacity="0" />
                    </linearGradient>
                    <linearGradient id="grad-blue-cyan" x1="0%" y1="0%" x2="100%" y2="50%">
                        <stop offset="0%" stop-color="#2563eb" stop-opacity="0" />
                        <stop offset="40%" stop-color="#3b82f6" stop-opacity="0.8" />
                        <stop offset="75%" stop-color="#22d3ee" stop-opacity="0.85" />
                        <stop offset="100%" stop-color="#22d3ee" stop-opacity="0" />
                    </linearGradient>
                </defs>
                <path class="flow-path trail-curve-1" d="M-40,190 C150,120 360,260 790,145" fill="none" stroke="url(#grad-cyan-1)" stroke-width="2.5" filter="url(#glow-cyan)" />
                <path class="flow-path trail-curve-2" d="M810,275 C1030,205 1240,335 1640,185" fill="none" stroke="url(#grad-purple-1)" stroke-width="2.5" filter="url(#glow-purple)" />
                <path class="flow-path trail-curve-3" d="M-30,650 C180,585 420,720 790,610" fill="none" stroke="url(#grad-teal-blue)" stroke-width="2" filter="url(#glow-cyan)" />
                <path class="flow-path trail-curve-4" d="M810,730 C1030,650 1260,800 1640,680" fill="none" stroke="url(#grad-violet-pink)" stroke-width="2" filter="url(#glow-purple)" />
            </svg>
            <div class="star-field">
                {stars_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero_section():


    st.markdown('<div class="hero-shell">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2.4, 1])
    with col2:
        st.markdown(
            """
            <div class="hero-coder-art">
                <svg width="120" height="95" viewBox="0 0 140 110" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <radialGradient id="hero-glow-grad" cx="50%" cy="50%" r="50%">
                            <stop offset="0%" stop-color="#8b5cf6" stop-opacity="0.65" />
                            <stop offset="60%" stop-color="#22d3ee" stop-opacity="0.3" />
                            <stop offset="100%" stop-color="#22d3ee" stop-opacity="0" />
                        </radialGradient>
                    </defs>
                    <circle cx="70" cy="55" r="45" fill="url(#hero-glow-grad)" opacity="0.6" filter="blur(8px)" />
                    <circle cx="28" cy="28" r="4" fill="#22d3ee" opacity="0.85" />
                    <rect x="25" y="25" width="6" height="6" rx="1.5" stroke="#38bdf8" stroke-width="1" fill="none" />
                    <circle cx="112" cy="32" r="4" fill="#a78bfa" opacity="0.85" />
                    <rect x="109" y="29" width="6" height="6" rx="1.5" stroke="#c084fc" stroke-width="1" fill="none" />
                    <circle cx="70" cy="16" r="3" fill="#22d3ee" opacity="0.9" />
                    <circle cx="18" cy="62" r="3" fill="#818cf8" opacity="0.75" />
                    <circle cx="122" cy="66" r="3" fill="#2dd4bf" opacity="0.75" />
                    <path d="M30,30 Q70,5 110,32" stroke="rgba(129,140,248,0.35)" stroke-width="1" stroke-dasharray="2 3" />
                    <path d="M20,62 Q45,45 60,50" stroke="rgba(34,211,238,0.35)" stroke-width="1" stroke-dasharray="2 3" />
                    <path d="M42,88 L98,88 L104,95 L36,95 Z" fill="#0f172a" stroke="rgba(129,140,248,0.4)" stroke-width="1" />
                    <rect x="52" y="60" width="36" height="24" rx="2.5" fill="#090e24" stroke="#22d3ee" stroke-width="1.5" />
                    <rect x="56" y="64" width="28" height="16" rx="1.5" fill="#06122c" />
                    <line x1="60" y1="69" x2="76" y2="69" stroke="#38bdf8" stroke-width="1.5" stroke-linecap="round" />
                    <line x1="60" y1="73" x2="70" y2="73" stroke="#a78bfa" stroke-width="1.5" stroke-linecap="round" />
                    <line x1="60" y1="77" x2="80" y2="77" stroke="#22d3ee" stroke-width="1.5" stroke-linecap="round" />
                    <polygon points="34,62 48,65 48,82 34,80" fill="#090e24" stroke="#a78bfa" stroke-width="1.2" />
                    <line x1="37" y1="68" x2="45" y2="70" stroke="#c084fc" stroke-width="1.2" stroke-linecap="round" />
                    <line x1="37" y1="73" x2="43" y2="74" stroke="#818cf8" stroke-width="1.2" stroke-linecap="round" />
                    <polygon points="106,62 92,65 92,82 106,80" fill="#090e24" stroke="#22d3ee" stroke-width="1.2" />
                    <line x1="95" y1="70" x2="103" y2="68" stroke="#38bdf8" stroke-width="1.2" stroke-linecap="round" />
                    <line x1="95" y1="74" x2="101" y2="73" stroke="#2dd4bf" stroke-width="1.2" stroke-linecap="round" />
                    <path d="M70,38 C62,38 57,44 57,52 C57,56 60,60 63,62 L77,62 C80,60 83,56 83,52 C83,44 78,38 70,38 Z" fill="#1e1b4b" stroke="rgba(167,139,250,0.6)" stroke-width="1.2" />
                    <rect x="65" y="47" width="10" height="4" rx="2" fill="#22d3ee" opacity="0.9" />
                    <path d="M50,78 C50,68 58,63 70,63 C82,63 90,68 90,78 Z" fill="#1e1b4b" stroke="rgba(129,140,248,0.45)" stroke-width="1" />
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="hero-title">AI-Powered Multi-Agent Code Debugging<br>and Optimization System</div>
            <div class="hero-sub">Multi-Agent Debugging • Security • Dual Refactor • Tests • LangGraph + Groq</div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)


def dashboard_cards():
    language = st.session_state.get("selected_language", "python")
    lang_display = {
        "python": "Python",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "java": "Java",
        "cpp": "C++",
        "c": "C",
        "csharp": "C#",
    }.get(str(language).lower(), str(language).title())

    cards = [
        ("🤖", "Model", "GPT-OSS-20B", "card-model"),
        ("⚡", "Status", "Ready", "card-status"),
        ("👥", "Agents", "10 Nodes", "card-agents"),
        ("🐍", "Language", lang_display, "card-lang"),
    ]

    cols = st.columns(4)
    for col, (icon, label, value, accent) in zip(cols, cards):
        with col:
            st.markdown(
                f'''
                <div class="dashboard-metric {accent}">
                    <div class="metric-icon-wrap">
                        <span class="metric-icon">{icon}</span>
                    </div>
                    <div class="metric-copy">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                </div>
                ''',
                unsafe_allow_html=True,
            )


def feature_cards():
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🛡️ Security Scan</h4>
                <p>Detects vulnerabilities, AST flaws, and dependency risks automatically.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with fc2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>⚡ Performance Boost</h4>
                <p>Optimizes execution speed, memory footprint, and refactors logic.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with fc3:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🧪 Auto Tests & Patch</h4>
                <p>Generates unit tests and applies line-by-line auto-fixing patches.</p>
            </div>
            """,
            unsafe_allow_html=True
        )


def _init_gamification_state():
    """Load gamification from the currently authenticated user's account."""
    current_user = str(st.session_state.get("user_email") or "").strip().lower()
    loaded_user = st.session_state.get("gamification_user")

    if current_user and loaded_user != current_user:
        profile = get_user_gamification(current_user)
        st.session_state["xp"] = int(profile.get("xp", 0))
        st.session_state["streak"] = int(profile.get("streak", 0))
        st.session_state["badges"] = set(profile.get("badges", []))
        st.session_state["gamification_loaded"] = True
        st.session_state["gamification_user"] = current_user
    elif not current_user and "gamification_loaded" not in st.session_state:
        st.session_state["xp"] = 0
        st.session_state["streak"] = 0
        st.session_state["badges"] = set()
        st.session_state["gamification_loaded"] = True

    st.session_state.setdefault("xp", 0)
    st.session_state.setdefault("streak", 0)
    st.session_state.setdefault("badges", set())
    st.session_state.setdefault("editor_version", 0)
    st.session_state.setdefault("preload_code", "")
    st.session_state.setdefault("project", None)
    st.session_state.setdefault("project_entry", None)
    st.session_state.setdefault("selected_language", "python")


def award_run_xp(response: dict, code: str, language: str = "python"):
    _init_gamification_state()

    metrics = response.get("metrics", {})
    health_score = response.get("health_score", 50)

    xp_gain = 10
    xp_gain += min(len(code.splitlines()) // 20, 10)
    if health_score >= 80:
        xp_gain += 15
    if metrics.get("chunked"):
        xp_gain += 10

    st.session_state["xp"] += xp_gain
    st.session_state["streak"] += 1

    badges = st.session_state["badges"]
    if st.session_state["streak"] == 1:
        badges.add("🐣 First Debug")
    if metrics.get("chunked"):
        badges.add("🏗 Big File Slayer")
    static_findings = response.get("security_static_findings", [])
    if not any(f.get("severity") == "high" for f in static_findings):
        badges.add("🛡 Security Sentinel")
    if health_score == 100:
        badges.add("💯 Perfectionist")
    if st.session_state["streak"] >= 5:
        badges.add("🔥 5-Run Streak")
    if language != "python":
        badges.add("🌐 Polyglot")

    current_user = str(st.session_state.get("user_email") or "").strip().lower()
    if current_user:
        save_user_gamification(
            current_user,
            st.session_state["xp"],
            st.session_state["streak"],
            badges,
        )

    # Keep the existing debugging-history database exactly as before.
    db.save_run(code, response, language=language)

    return xp_gain


def gamification_panel():
    _init_gamification_state()
    xp = int(st.session_state["xp"])
    level = xp // 100 + 1
    xp_into_level = xp % 100
    progress = max(0, min(100, xp_into_level))

    st.markdown(
        f"""
        <div class="rank-title">🏆 Debugger Rank</div>
        <div class="rank-level">Level {level} • {xp_into_level}/100 XP</div>
        <div class="xp-track"><div class="xp-fill" style="width:{progress}%"></div></div>
        <div class="rank-stats">
            <div class="rank-stat">
                <div class="rank-stat-label">Total Runs</div>
                <div class="rank-stat-value">{xp}</div>
            </div>
            <div class="rank-stat">
                <div class="rank-stat-label">Streak</div>
                <div class="rank-stat-value">{st.session_state["streak"]} 🔥</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["badges"]:
        badges_html = "".join(
            f'<span class="badge-chip">{b}</span>'
            for b in sorted(st.session_state["badges"])
        )
        st.markdown(
            f'<div class="badges-label">Badges earned:</div><div class="badges-wrap">{badges_html}</div>',
            unsafe_allow_html=True,
        )


def session_history_panel():
    runs = db.list_recent_runs(limit=15)

    if not runs:
        st.caption("No runs yet.")
        return

    if st.button("🗑 Clear history", use_container_width=True, key="clear_history_btn_fixed"):
        db.delete_all_history()
        st.rerun()

    for run in runs:
        ts = datetime.fromtimestamp(run["created_at"]).strftime("%H:%M:%S")
        label = f"🕒 {ts} · Health {run['health_score']} · {run['language']} — {run['preview']}"
        with st.expander(label, expanded=False):
            st.caption(f"AST-chunked: {run['chunked']}")
            if st.button("↩ Reload this code", key=f"history_load_{run['id']}", use_container_width=True):
                full = db.get_run(run["id"])
                st.session_state["preload_code"] = full["code"]
                st.session_state["selected_language"] = run["language"]
                st.session_state["project"] = None
                st.session_state["project_entry"] = None
                st.session_state["editor_version"] += 1
                st.rerun()


_UPLOAD_EXTENSIONS = ["py", "js", "ts", "java", "c", "cpp", "cs", "zip"]

_LANGUAGE_OPTIONS = ["python", "javascript", "typescript", "java", "cpp", "c", "c#"]

def upload_and_language_panel():
    _init_gamification_state()

    col_upload, col_lang = st.columns([2.8, 1.2])

    with col_upload:
        uploaded = st.file_uploader(
            "📁 Upload Files",
            type=_UPLOAD_EXTENSIONS,
            key="file_uploader"
        )

    with col_lang:
        current_lang = st.session_state.get("selected_language", "python")
        if current_lang not in _LANGUAGE_OPTIONS:
            current_lang = "python"
        default_index = _LANGUAGE_OPTIONS.index(current_lang)
        selected = st.selectbox(
            "Language",
            _LANGUAGE_OPTIONS,
            index=default_index,
            format_func=lambda x: {"cpp": "C++", "csharp": "C#"}.get(x, x.title()),
            key="selected_language_widget"
        )
        st.session_state["selected_language"] = selected

    language = st.session_state["selected_language"]
    if language not in RUNTIME_SUPPORTED_LANGUAGES:
        st.caption(
            f"ℹ️ {language} gets full LLM-based debugging, refactors, and tests. AST-aware chunking "
            f"is Python-specific, so large {language} files use line-block chunking instead. Runtime "
            f"execution will run only if a {language} interpreter is available on the server."
        )

    if uploaded is None:
        return

    if st.session_state.get("_last_uploaded_name") == uploaded.name:
        return
    st.session_state["_last_uploaded_name"] = uploaded.name

    if uploaded.name.lower().endswith(".zip"):
        project = extract_zip_project(uploaded.getvalue())
        code_files = [f for f in project["files"] if f["content"] is not None and f["language"] != "unknown"]

        if not code_files:
            st.warning("No recognizable code files found in that ZIP.")
            return

        default_idx = 0
        for i, f in enumerate(code_files):
            if os.path.basename(f["rel_path"]).lower() in ("main.py", "app.py", "index.js", "main.js"):
                default_idx = i
                break

        st.session_state["project"] = project
        entry = code_files[default_idx]
        st.session_state["project_entry"] = entry["rel_path"]
        st.session_state["preload_code"] = entry["content"] or ""
        st.session_state["selected_language"] = entry["language"] if entry["language"] != "unknown" else "python"
        st.session_state["editor_version"] += 1
        st.success(
            f"Loaded project with {len(code_files)} code file(s) — {len(project['skipped'])} skipped. "
            f"Debugging entry file: {entry['rel_path']}"
        )
        st.rerun()
    else:
        content = uploaded.getvalue().decode("utf-8", errors="replace")
        detected = detect_language(uploaded.name)
        st.session_state["project"] = None
        st.session_state["project_entry"] = None
        st.session_state["preload_code"] = content
        st.session_state["selected_language"] = detected if detected != "unknown" else "python"
        st.session_state["editor_version"] += 1
        st.success(f"Loaded {uploaded.name} ({detected}).")
        st.rerun()


def project_entry_selector():
    project = st.session_state.get("project")
    if not project:
        return

    code_files = [f for f in project["files"] if f["content"] is not None and f["language"] != "unknown"]
    options = [f["rel_path"] for f in code_files]
    current = st.session_state.get("project_entry", options[0] if options else None)

    chosen = st.selectbox(
        "📂 Project file to debug", options,
        index=options.index(current) if current in options else 0,
        key="project_entry_widget",
    )

    if chosen != st.session_state.get("project_entry"):
        st.session_state["project_entry"] = chosen
        entry = next(f for f in code_files if f["rel_path"] == chosen)
        st.session_state["preload_code"] = entry["content"] or ""
        st.session_state["selected_language"] = entry["language"] if entry["language"] != "unknown" else "python"
        st.session_state["editor_version"] += 1
        st.rerun()

    other_files = [f for f in code_files if f["rel_path"] != chosen]
    if other_files:
        st.caption("Other files in this project (used as cross-file context): " +
                   ", ".join(f["rel_path"] for f in other_files))


def feature_toggles():
    st.markdown("#### 🧪 Optional Agents")
    st.caption("Turn off what you don't need to speed things up.")

    features = {}
    features["security"] = st.checkbox("🛡 Security Scanner", value=False, key="feat_security")
    features["dual_refactor"] = st.checkbox("🎭 Dual Refactor Paths", value=False, key="feat_dual")
    features["tests"] = st.checkbox("🧪 Auto Unit Tests", value=False, key="feat_tests")
    features["commit_message"] = st.checkbox("📝 Commit Message", value=False, key="feat_commit")
    features["personality"] = st.checkbox("🎪 Code Personality", value=False, key="feat_personality")
    features["hindi"] = st.checkbox("🇮🇳 Hindi Explanation", value=False, key="feat_hindi")
    return features


def toolchain_status_panel():
    with st.expander("🛠 Toolchains & Compilers", expanded=False):
        from sandbox import get_all_toolchains_diagnostic, discover_toolchains
        from setup_toolchains import install_typescript_via_npm, get_available_package_managers

        if st.button("🔄 Refresh Toolchains", key="refresh_tools_btn", use_container_width=True):
            discover_toolchains()
            st.rerun()

        diags = get_all_toolchains_diagnostic()
        pms = get_available_package_managers()
        st.caption(f"Package Managers: **{', '.join(pms) if pms else 'None'}**")

        for lang, info in sorted(diags.items()):
            avail = info.get("available")
            icon = "🟢" if avail else "⚪"
            version_str = f" ({info['version']})" if info.get("version") else ""
            st.markdown(f"**{icon} {lang}** `{info.get('tool')}` — {'Available' if avail else 'Missing'}{version_str}")
            if not avail and info.get("install_hint"):
                st.caption(f"💡 {info['install_hint']}")
                if info.get("lang_key") == "typescript" and "npm" in pms:
                    if st.button("⚡ Install TypeScript (npm)", key="install_ts_btn", use_container_width=True):
                        with st.spinner("Installing TypeScript via npm..."):
                            ok, msg = install_typescript_via_npm()
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)


def sidebar():
    with st.sidebar:
        st.title("⚙ Settings")

        if st.session_state.get("user_email"):
            st.caption(f"👤 Logged in as: **{st.session_state.user_email}**")
            if st.button("🚪 Logout", key="logout_sidebar_btn", use_container_width=True):
                st.session_state.user_email = None
                if "user_session" in st.query_params:
                    del st.query_params["user_session"]
                st.rerun()

        st.markdown("---")

        st.success("AI Status : Online")
        st.info("Model : GPT-OSS-20B (Groq)")

        st.markdown("---")
        features = feature_toggles()

        st.markdown("---")
        gamification_panel()

        st.markdown("---")
        st.markdown('<div class="session-history-title">📜 Session History</div>', unsafe_allow_html=True)
        session_history_panel()

        st.markdown("---")
        st.caption("AI Code Debugger v3.0 — Multi-Agent Edition")

    return features


_ACE_MODE_MAP = {
    "python": "python", "javascript": "javascript", "typescript": "typescript",
    "java": "java", "cpp": "c_cpp", "c": "c_cpp","c#": "csharp"
}
    


def code_editor():
    _init_gamification_state()
    language = st.session_state.get("selected_language", "python")
    lang_display = {
        "python": "Python",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "java": "Java",
        "cpp": "C++",
        "c": "C",
        "c#": "C#",
    }.get(str(language).lower(), str(language).title())

    initial_value = st.session_state.get("preload_code", "")

    st.markdown(
        f"""
        <div class="editor-card">
            <div class="editor-head">
                <div class="editor-title-row">
                    <span class="editor-python-icon">🐍</span>
                    <span class="editor-title">{lang_display} Code Editor</span>
                </div>
                <div class="editor-actions">
                    <span class="editor-action" title="Copy">📋</span>
                </div>
            </div>
            <div class="editor-subtitle">Paste code, or upload a file — long files are auto-chunked for analysis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    code = st_ace(
        value=initial_value,
        language=_ACE_MODE_MAP.get(language, "python"),
        theme="monokai",
        key=f"editor_{st.session_state['editor_version']}",
        height=330,
        font_size=14,
        auto_update=True,
        wrap=True,
        show_gutter=True,
        show_print_margin=False,
        placeholder=f"Paste your {language} code here...",
    )

    return code


def debug_button():
    left, center, right = st.columns([1, 2, 1])

    with center:
        return st.button("🚀 Debug Code", use_container_width=True, type="primary")


_TRACKER_STAGES = [
    ("decompose_code", "🧩 Decomposing Code (AST)"),
    ("analyze_chunk", "🔍 Detecting Errors"),
    ("reduce_errors", "🧵 Consolidating Findings"),
    ("summary", "🤖 Reconstructing Final Code"),
    ("health_node", "📊 Calculating Dynamic Health Score"),
    ("security_scan", "🛡 Scanning for Vulnerabilities"),
    ("generate_tests", "🧪 Writing Unit Tests"),
]


def make_execution_tracker():
    placeholder = st.empty()
    state = {"current": None, "done": set()}

    def render():
        rows = []
        for key, label in _TRACKER_STAGES:
            if key in state["done"]:
                css_class, icon = "done", "✅"
            elif key == state["current"]:
                css_class, icon = "active", "🔄"
            else:
                css_class, icon = "pending", "⏳"
            rows.append(
                f'<div class="tracker-step {css_class}"><span class="tracker-icon">{icon}</span>{label}</div>'
            )
        placeholder.markdown(f'<div class="tracker">{"".join(rows)}</div>', unsafe_allow_html=True)

    def update(node_name):
        state["done"].add(node_name)
        state["current"] = node_name
        render()

    def finish():
        state["current"] = None
        render()

    render()
    return update, finish


def health_score_gauge(score: int):
    if not PLOTLY_AVAILABLE:
        st.markdown("##### 🩺 Code Health Score")
        st.progress(min(max(score, 0), 100) / 100, text=f"{score} / 100")
        return

    color = "#10b981" if score >= 75 else "#f59e0b" if score >= 45 else "#ef4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"color": "white", "size": 30}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "white"},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 45], "color": "rgba(239,68,68,.18)"},
                {"range": [45, 75], "color": "rgba(245,158,11,.18)"},
                {"range": [75, 100], "color": "rgba(16,185,129,.18)"},
            ],
        },
        title={"text": "Code Health Score", "font": {"color": "#cbd5e1", "size": 16}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(l=20, r=20, t=50, b=10),
        font={"color": "white"},
    )
    st.plotly_chart(fig, use_container_width=True)


def risk_radar_chart(radar: dict):
    if not PLOTLY_AVAILABLE:
        st.markdown("##### 🎯 Risk Radar")
        for label, value in radar.items():
            st.progress(min(max(value, 0), 100) / 100, text=f"{label}: {value}/100")
        return

    categories = list(radar.keys())
    values = list(radar.values())

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor="rgba(124,58,237,.35)",
        line=dict(color="#7c3aed"),
        name="Risk Radar",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], color="#94a3b8", gridcolor="rgba(255,255,255,.15)"),
            angularaxis=dict(color="#e2e8f0", gridcolor="rgba(255,255,255,.15)"),
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=30, r=30, t=30, b=30),
        font={"color": "white"},
    )
    st.plotly_chart(fig, use_container_width=True)


def code_personality_banner(text: str):
    if not text or not text.strip():
        return
    st.markdown(f'<div class="personality-banner">{text.strip()}</div>', unsafe_allow_html=True)


def result_dashboard(code, metrics=None):
    metrics = metrics or {}
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📄 Lines", len(code.splitlines()))
    with col2:
        st.metric("🧩 Chunks Analyzed", metrics.get("chunk_count", 1))
    with col3:
        avg_c = metrics.get("complexity", {}).get("average", "-")
        st.metric("🌀 Avg. Complexity", avg_c)
    with col4:
        mode = "AST Map-Reduce" if metrics.get("chunked") else "Single Pass"
        st.metric("🧠 Mode", mode)


def sandbox_panel(code: str, corrected_code: str, language: str = "python"):
    st.markdown("##### 🧪 Real Code Sandbox Execution")
    project = st.session_state.get("project")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        run_orig = st.button("▶ Run Original Code in Sandbox", use_container_width=True)
    with col_btn2:
        run_fix = st.button("▶ Run Corrected Code in Sandbox", type="primary", use_container_width=True)

    target_code = None
    if run_orig:
        target_code = code
        st.info("Running Original Code...")
    elif run_fix:
        target_code = corrected_code
        st.info("Running Corrected Code...")

    if target_code is not None:
        with st.spinner("Executing in isolated subprocess..."):
            if project and st.session_state.get("project_entry"):
                res = run_project_sandbox(
                    project["tmpdir"],
                    st.session_state["project_entry"],
                    updated_code=target_code,
                    language=language,
                )
            else:
                res = run_code_sandbox(target_code, language=language)

            if res.get("blocked"):
                st.error(f"⛔ Execution Blocked: {res.get('block_reason')}")
            elif res.get("unsupported"):
                st.warning(f"⚠️ Toolchain Unavailable: {res.get('stderr')}")
            else:
                st.caption(f"⏱ Execution Duration: {res.get('duration', 0)}s | Stage: {res.get('stage', 'complete').title()} | Status: {res.get('error_type', 'none').title()}")
                if res.get("stdout"):
                    st.markdown("**Output (stdout):**")
                    st.code(res["stdout"], language="text")
                if res.get("stderr"):
                    st.markdown("**Errors/Logs (stderr):**")
                    st.code(res["stderr"], language="text")
                if not res.get("stdout") and not res.get("stderr") and res.get("returncode") == 0:
                    st.success("Program finished successfully with no output.")


_SEVERITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}


def security_panel(static_findings, llm_findings, static_analysis=None):
    if static_findings:
        st.markdown("##### Static Scan Findings (regex, Python-only)")
        for f in static_findings:
            icon = _SEVERITY_ICON.get(f.get("severity"), "⚪")
            st.markdown(
                f'<div class="security-chip sev-{f.get("severity", "low")}">{icon} <b>{f.get("label", "Finding")}</b> '
                f'— line {f.get("line", 1)} ({f.get("severity", "low").upper()})</div>',
                unsafe_allow_html=True,
            )
    else:
        st.success("✅ No static security patterns detected.")

    st.markdown("##### AI Security Review")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(llm_findings or "_Security scan was skipped for this run._")
    st.markdown("</div>", unsafe_allow_html=True)


def show_result(code, response):
    metrics = response.get("metrics", {})
    health_score = response.get("health_score", 50)
    language = st.session_state.get("selected_language", "python")

    code_personality_banner(response.get("code_personality", ""))
    result_dashboard(code, metrics)

    col_gauge, col_radar = st.columns(2)
    with col_gauge:
        health_score_gauge(health_score)
    with col_radar:
        if response.get("risk_radar"):
            risk_radar_chart(response.get("risk_radar"))

    # PDF Export Section
    if PDF_AVAILABLE and build_pdf_report is not None:
        try:
            pdf_bytes = build_pdf_report(
                code=code,
                response=response,
                language=language 
            )
            st.download_button(
                label="📄 Download PDF Debug Report",
                data=pdf_bytes,
                file_name=f"debug_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.warning(f"Could not generate PDF: {e}")

    tab_errors, tab_code, tab_security, tab_tests, tab_hindi = st.tabs([
        "🐞 Errors", "🧾 Corrected Code", "🛡 Security", "🧪 Unit Tests", "🇮🇳 हिंदी"
    ])

    with tab_errors:
        st.markdown(response.get("error", "_No errors reported._"))
    with tab_code:
        corrected = response.get("applied_fix") or extract_code_block(response.get("final_observations", ""))
        if corrected:
            st.code(corrected, language=language)

            stats = diff_stats(code, corrected)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Lines Added", f"+{stats['added']}")
            with c2:
                st.metric("Lines Removed", f"-{stats['removed']}")
            with c3:
                st.metric("Lines Unchanged", stats["unchanged"])

            with st.expander("🔍 Side-by-Side Visual Diff", expanded=False):
                diff_html = make_side_by_side_diff(code, corrected)
                st.markdown(diff_html, unsafe_allow_html=True)

            file_extension = {
                "python": "py",
                "javascript": "js",
                "typescript": "ts",
                "java": "java",
                "cpp": "cpp",
                "c": "c",
                "c#": "cs",
            }.get(language, "txt")

            st.download_button(
                label="💾 Download Corrected Code",
                data=corrected,
                file_name=f"corrected_code.{file_extension}",
                mime="text/plain",
                use_container_width=True,
            )

            sandbox_panel(code, corrected, language=language)
        else:
            st.info("No code changes suggested.")
    with tab_security:
        security_panel(response.get("security_static_findings", []), response.get("security_findings", ""))
    with tab_tests:
        st.markdown(response.get("unit_tests", "_No unit tests generated._"))
    with tab_hindi:
        st.markdown(response.get("hindi_explanation", "_No Hindi explanation._"))


def footer():
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; padding: 20px;">
            <p>Built with LangGraph, Groq, and Streamlit • Multi-Agent Code Auditor</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def main():
    configure_page()
    load_css()
    particle_background()

    if not render_auth_modal():
        return

    features = sidebar()
    hero_section()
    dashboard_cards()

    upload_and_language_panel()
    project_entry_selector()
    code = code_editor()
    
    if debug_button():
        if not code.strip():
            st.warning("Please enter some code to analyze.")
            return
        tracker_update, tracker_finish = make_execution_tracker()

        with st.spinner("Running Multi-Agent Workflow..."):
            response = run_pipeline_with_tracking(
                code=code,
                enabled_features=features,
                on_node_update=lambda node, state: tracker_update(node),
                language=st.session_state.get("selected_language", "python")
            )
            tracker_finish()

        xp_gained = award_run_xp(response, code, language=st.session_state.get("selected_language", "python"))
        st.success(f"🎉 Debugging Complete! +{xp_gained} XP Earned!")

        st.session_state["last_debug_response"] = response

    if "last_debug_response" in st.session_state:
        show_result(code, st.session_state["last_debug_response"])

    # Three Feature Cards — directly above the footer
    feature_cards()
    footer()


if __name__ == "__main__":
    main()
