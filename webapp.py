from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from detector_core import DEFAULT_CONFIDENCE, analyze_image_file


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "web_storage" / "rice_lab.sqlite"
UPLOADS_DIR = BASE_DIR / "web_storage" / "uploads"
RESULTS_DIR = BASE_DIR / "web_storage" / "results"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "rice-lab-" + secrets.token_hex(16)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def get_db():
    if "db" not in g:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(_error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    admin_hash = generate_password_hash("admin")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS growers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            code TEXT,
            phone TEXT,
            location TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            grower_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            confidence_threshold REAL NOT NULL,
            original_image TEXT NOT NULL,
            annotated_image TEXT NOT NULL,
            sano_count INTEGER NOT NULL,
            quebrado_count INTEGER NOT NULL,
            tiza_count INTEGER NOT NULL,
            total_count INTEGER NOT NULL,
            average_confidence REAL NOT NULL,
            FOREIGN KEY (grower_id) REFERENCES growers(id) ON DELETE CASCADE
        );
        """
    )
    exists = db.execute("SELECT id FROM users WHERE username = ?", ("admin",)).fetchone()
    if not exists:
        db.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            ("admin", admin_hash, datetime.now().isoformat()),
        )
    else:
        db.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (admin_hash, "admin"),
        )
    db.commit()


def login_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if session.get("user_id") is None:
            return redirect(url_for("login"))
        return view(**kwargs)

    return wrapped_view


@app.before_request
def before_request():
    init_db()


@app.context_processor
def inject_now():
    return {"now": datetime.now()}


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def parse_confidence(raw_value: str | None) -> float:
    try:
        value = float(raw_value if raw_value is not None else DEFAULT_CONFIDENCE)
    except (TypeError, ValueError):
        value = DEFAULT_CONFIDENCE
    return max(0.20, min(0.95, value))


def get_grower_or_404(grower_id: int):
    grower = get_db().execute("SELECT * FROM growers WHERE id = ?", (grower_id,)).fetchone()
    if grower is None:
        abort(404)
    return grower


@app.route("/")
def home():
    if session.get("user_id"):
        return redirect(url_for("growers_index"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("growers_index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = get_db().execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("growers_index"))
        flash("Usuario o clave incorrectos.", "error")

    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/growers")
@login_required
def growers_index():
    growers = get_db().execute(
        """
        SELECT g.*,
               COUNT(t.id) AS tests_count,
               MAX(t.created_at) AS last_test_at
        FROM growers g
        LEFT JOIN tests t ON t.grower_id = g.id
        GROUP BY g.id
        ORDER BY g.name COLLATE NOCASE
        """
    ).fetchall()
    return render_template("growers/index.html", growers=growers)


@app.route("/growers/new", methods=["GET", "POST"])
@login_required
def growers_new():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if not name:
            flash("El nombre del arrocero es obligatorio.", "error")
            return render_template("growers/form.html", grower=None)

        now = datetime.now().isoformat()
        get_db().execute(
            """
            INSERT INTO growers (name, code, phone, location, notes, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                request.form.get("code", "").strip(),
                request.form.get("phone", "").strip(),
                request.form.get("location", "").strip(),
                request.form.get("notes", "").strip(),
                now,
                now,
            ),
        )
        get_db().commit()
        flash("Arrocero registrado.", "success")
        return redirect(url_for("growers_index"))

    return render_template("growers/form.html", grower=None)


@app.route("/growers/<int:grower_id>")
@login_required
def growers_show(grower_id: int):
    grower = get_grower_or_404(grower_id)
    tests = get_db().execute(
        "SELECT * FROM tests WHERE grower_id = ? ORDER BY created_at DESC",
        (grower_id,),
    ).fetchall()
    return render_template("growers/show.html", grower=grower, tests=tests)


@app.route("/growers/<int:grower_id>/edit", methods=["GET", "POST"])
@login_required
def growers_edit(grower_id: int):
    grower = get_grower_or_404(grower_id)
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if not name:
            flash("El nombre del arrocero es obligatorio.", "error")
            return render_template("growers/form.html", grower=grower)

        get_db().execute(
            """
            UPDATE growers
            SET name = ?, code = ?, phone = ?, location = ?, notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                name,
                request.form.get("code", "").strip(),
                request.form.get("phone", "").strip(),
                request.form.get("location", "").strip(),
                request.form.get("notes", "").strip(),
                datetime.now().isoformat(),
                grower_id,
            ),
        )
        get_db().commit()
        flash("Arrocero actualizado.", "success")
        return redirect(url_for("growers_show", grower_id=grower_id))

    return render_template("growers/form.html", grower=grower)


@app.post("/growers/<int:grower_id>/delete")
@login_required
def growers_delete(grower_id: int):
    get_grower_or_404(grower_id)
    get_db().execute("DELETE FROM growers WHERE id = ?", (grower_id,))
    get_db().commit()
    flash("Arrocero eliminado.", "success")
    return redirect(url_for("growers_index"))


@app.route("/growers/<int:grower_id>/tests/new", methods=["GET", "POST"])
@login_required
def tests_new(grower_id: int):
    grower = get_grower_or_404(grower_id)

    if request.method == "POST":
        file = request.files.get("image")
        confidence = parse_confidence(request.form.get("confidence"))

        if file is None or file.filename == "":
            flash("Selecciona una imagen.", "error")
            return render_template("tests/new.html", grower=grower, default_confidence=DEFAULT_CONFIDENCE)
        if not allowed_file(file.filename):
            flash("Formato no permitido.", "error")
            return render_template("tests/new.html", grower=grower, default_confidence=DEFAULT_CONFIDENCE)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = secure_filename(file.filename)
        original_name = f"{grower_id}_{timestamp}_{safe_name}"
        result_name = f"{grower_id}_{timestamp}_resultado.jpg"

        original_path = UPLOADS_DIR / original_name
        annotated_path = RESULTS_DIR / result_name
        original_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        file.save(original_path)

        try:
            analysis = analyze_image_file(original_path, annotated_path, confidence)
        except Exception as exc:
            flash(f"No se pudo procesar la imagen: {exc}", "error")
            if original_path.exists():
                original_path.unlink()
            return render_template("tests/new.html", grower=grower, default_confidence=confidence)

        counts = analysis["counts"]
        now = datetime.now().isoformat()
        get_db().execute(
            """
            INSERT INTO tests (
                grower_id, created_at, confidence_threshold, original_image, annotated_image,
                sano_count, quebrado_count, tiza_count, total_count, average_confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                grower_id,
                now,
                confidence,
                original_name,
                result_name,
                counts["sano"],
                counts["quebrado"],
                counts["tiza"],
                analysis["total_detected"],
                analysis["average_confidence"],
            ),
        )
        get_db().commit()
        flash("Prueba registrada y procesada.", "success")
        return redirect(url_for("growers_show", grower_id=grower_id))

    return render_template("tests/new.html", grower=grower, default_confidence=DEFAULT_CONFIDENCE)


@app.route("/tests/<int:test_id>")
@login_required
def tests_show(test_id: int):
    test = get_db().execute(
        """
        SELECT t.*, g.name AS grower_name
        FROM tests t
        JOIN growers g ON g.id = t.grower_id
        WHERE t.id = ?
        """,
        (test_id,),
    ).fetchone()
    if test is None:
        abort(404)
    return render_template("tests/show.html", test=test)


@app.route("/media/uploads/<path:filename>")
@login_required
def media_uploads(filename: str):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/media/results/<path:filename>")
@login_required
def media_results(filename: str):
    return send_from_directory(RESULTS_DIR, filename)


if __name__ == "__main__":
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    app.run(debug=True, use_reloader=False, port=5000)
