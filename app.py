# app.py

import os
import sqlite3
import streamlit as st

# ============================================================
# OPTIONAL POSTGRESQL SUPPORT
# ============================================================
try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False


# ============================================================
# PROJECT MODULES
# ============================================================
import history_db

from CodeDebugger import (
    DEFAULT_ENABLED_FEATURES,
    run_pipeline_with_tracking,
    render_auth_modal,
)

from ui import (
    configure_page,
    load_css,
    particle_background,
    sidebar,
    hero_section,
    dashboard_cards,
    upload_and_language_panel,
    project_entry_selector,
    code_editor,
    debug_button,
    make_execution_tracker,
    award_run_xp,
    show_result,
    feature_cards,
    footer,
)


# ============================================================
# DATABASE CONNECTION
# PostgreSQL on Render/Supabase/Neon
# SQLite fallback for local development
# ============================================================
def get_db_connection():
    db_url = os.environ.get("DATABASE_URL")

    if db_url and PSYCOPG2_AVAILABLE:
        # Render/Supabase/Neon compatibility
        if db_url.startswith("postgres://"):
            db_url = db_url.replace("postgres://", "postgresql://", 1)

        return psycopg2.connect(
            db_url,
            sslmode="require"
        )

    # Local fallback
    db_path = os.environ.get(
        "USERS_DB_PATH",
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "users.db"
        )
    )

    return sqlite3.connect(
        db_path,
        check_same_thread=False
    )


# ============================================================
# USER DATABASE INITIALIZATION
# ============================================================
def init_user_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    db_url = os.environ.get("DATABASE_URL")

    try:
        if db_url and PSYCOPG2_AVAILABLE:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    identifier VARCHAR(255) PRIMARY KEY,
                    password TEXT NOT NULL
                );
                """
            )
        else:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    identifier TEXT PRIMARY KEY,
                    password TEXT NOT NULL
                );
                """
            )

        conn.commit()

    finally:
        conn.close()


init_user_db()


# ============================================================
# AUTHENTICATION HELPERS
# ============================================================
def _get_user_password(identifier: str):
    if not identifier:
        return None

    conn = get_db_connection()
    cursor = conn.cursor()

    db_url = os.environ.get("DATABASE_URL")

    try:
        clean_identifier = identifier.strip().lower()

        if db_url and PSYCOPG2_AVAILABLE:
            cursor.execute(
                """
                SELECT password
                FROM users
                WHERE LOWER(identifier) = %s;
                """,
                (clean_identifier,)
            )
        else:
            cursor.execute(
                """
                SELECT password
                FROM users
                WHERE LOWER(identifier) = ?;
                """,
                (clean_identifier,)
            )

        row = cursor.fetchone()

        return row[0] if row else None

    finally:
        conn.close()


def _save_user_credentials(identifier: str, password: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    db_url = os.environ.get("DATABASE_URL")

    clean_identifier = identifier.strip().lower()
    clean_password = password.strip()

    try:
        if db_url and PSYCOPG2_AVAILABLE:
            cursor.execute(
                """
                INSERT INTO users (identifier, password)
                VALUES (%s, %s)
                ON CONFLICT (identifier)
                DO UPDATE SET password = EXCLUDED.password;
                """,
                (clean_identifier, clean_password)
            )
        else:
            cursor.execute(
                """
                INSERT OR REPLACE INTO users
                (identifier, password)
                VALUES (?, ?);
                """,
                (clean_identifier, clean_password)
            )

        conn.commit()

    finally:
        conn.close()


# ============================================================
# SAVE DEBUGGING SESSION
# ============================================================
def on_analysis_complete(code_input, final_response, language):
    """
    Save the completed debugging session into history_db.
    """

    try:
        run_id = history_db.save_run(
            code=code_input,
            response=final_response,
            language=language
        )

        st.success(
            f"Session saved successfully! (Run ID: #{run_id})"
        )

    except Exception as exc:
        # Saving history should not crash the entire debugger.
        st.warning(
            f"Debugging completed, but session history could not be saved: {exc}"
        )


# ============================================================
# MAIN APPLICATION
# ============================================================
def main():

    # --------------------------------------------------------
    # 1. PAGE CONFIGURATION
    # --------------------------------------------------------
    configure_page()
    load_css()
    particle_background()

    # --------------------------------------------------------
    # 2. AUTHENTICATION
    # --------------------------------------------------------
    if not render_auth_modal():
        return

    # --------------------------------------------------------
    # 3. SIDEBAR / DASHBOARD
    # --------------------------------------------------------
    enabled_features = sidebar()

    hero_section()
    dashboard_cards()

    # --------------------------------------------------------
    # 4. FILE UPLOAD + LANGUAGE
    # --------------------------------------------------------
    upload_and_language_panel()

    # --------------------------------------------------------
    # 5. PROJECT SELECTOR
    # --------------------------------------------------------
    project_entry_selector()

    # --------------------------------------------------------
    # 6. CODE EDITOR
    # --------------------------------------------------------
    code = code_editor()

    # --------------------------------------------------------
    # 7. DEBUG BUTTON
    # --------------------------------------------------------
    if debug_button():

        if not code or not code.strip():
            st.warning("Please enter some code to analyze.")
            return

        # Selected language from UI
        selected_language = st.session_state.get(
            "selected_language",
            "python"
        )

        # ----------------------------------------------------
        # Execution tracker
        # ----------------------------------------------------
        update_tracker, finish_tracker = make_execution_tracker()

        def on_node_update(node_name, node_output):
            """
            Update the Streamlit execution tracker
            whenever a LangGraph node completes.
            """
            try:
                update_tracker(node_name)
            except Exception:
                pass

        # ----------------------------------------------------
        # Run actual CodeDebugger pipeline
        # ----------------------------------------------------
        try:

            with st.spinner(
                "Running Multi-Agent Code Analysis..."
            ):

                response = run_pipeline_with_tracking(
                    code=code,
                    enabled_features=enabled_features,
                    on_node_update=on_node_update,
                    language=selected_language,
                )

        except Exception as exc:

            finish_tracker()

            st.error(
                f"❌ Debugging pipeline failed: {exc}"
            )

            return

        finally:
            try:
                finish_tracker()
            except Exception:
                pass

        # ----------------------------------------------------
        # Make sure response is a dictionary
        # ----------------------------------------------------
        if not isinstance(response, dict):
            response = {
                "status": "completed",
                "result": str(response)
            }

        # ----------------------------------------------------
        # Save debugging history
        # ----------------------------------------------------
        on_analysis_complete(
            code,
            response,
            selected_language
        )

        # ----------------------------------------------------
        # XP / Gamification
        # ----------------------------------------------------
        try:

            xp_gained = award_run_xp(
                response,
                code,
                language=selected_language
            )

            st.toast(
                f"+{xp_gained} XP earned!",
                icon="🏆"
            )

        except Exception as exc:
            st.warning(
                f"XP could not be updated: {exc}"
            )

        # ----------------------------------------------------
        # Persist response across Streamlit reruns
        # ----------------------------------------------------
        st.session_state["last_debug_response"] = response

    # ========================================================
    # 8. DISPLAY LAST RESULT
    # ========================================================
    if "last_debug_response" in st.session_state:

        show_result(
            code,
            st.session_state["last_debug_response"]
        )

    # ========================================================
    # 9. FOOTER / FEATURE CARDS
    # ========================================================
    feature_cards()
    footer()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
