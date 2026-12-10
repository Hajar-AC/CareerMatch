"""API REST CareerMatch (Flask) + interface web.

    python backend/app.py          ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402
from flask_cors import CORS  # noqa: E402

from careermatch.cv import ALLOWED_EXTENSIONS, parse_cv  # noqa: E402
from careermatch.service import DEFAULT_MODEL, CareerService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("careermatch")

STATIC = ROOT / "frontend"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.json.ensure_ascii = False
CORS(app)

log.info("Chargement des modèles (entraînés sur O*NET)...")
service = CareerService()
log.info("Prêt : %d métiers O*NET, %d modèles", service.cat.n, len(service.models))


def _k():
    return max(1, min(int(request.values.get("k", 10)), 50))


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify({"erreur": str(e)}), 400


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/api/health")
def health():
    return jsonify({"statut": "ok", "metiers": service.cat.n, "modeles": list(service.models)})


@app.get("/api/models")
def models():
    return jsonify({"defaut": DEFAULT_MODEL, "modeles": service.available_models()})


@app.post("/api/recommend")
def recommend():
    data = request.get_json(force=True, silent=True) or {}
    skills = data.get("skills") or []
    if isinstance(skills, str):
        skills = [s for s in skills.replace("\n", ",").replace(";", ",").split(",")]
    skills = [s.strip() for s in skills if s and s.strip()]
    if not skills:
        raise ValueError("Donnez au moins une compétence (champ 'skills').")
    return jsonify(service.recommend(skills, data.get("model", DEFAULT_MODEL), int(data.get("k", 10))))


@app.post("/api/recommend/cv")
def recommend_cv():
    f = request.files.get("cv")
    if f is None or not f.filename:
        raise ValueError("Envoyez un fichier dans le champ 'cv'.")
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Formats acceptés : PDF, DOCX ou TXT.")
    fd, tmp = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        f.save(tmp)
        cv = parse_cv(tmp, service.cat)
    finally:
        os.remove(tmp)
    if not cv["skills"]:
        raise ValueError("Aucune compétence reconnue dans le CV.")
    res = service.recommend(cv["skills"], request.form.get("model", DEFAULT_MODEL), _k())
    res["cv"] = cv
    return jsonify(res)


@app.get("/api/jth/sample")
def jth_sample():
    return jsonify(service.jth_sample(int(request.args.get("n", 12))))


@app.get("/api/jth/candidates/<int:cid>")
def jth_candidate(cid):
    if cid not in service.jth_candidates.index:
        return jsonify({"erreur": "Candidat introuvable ou sans métier évaluable."}), 404
    return jsonify(service.jth_candidate(cid, request.args.get("model", DEFAULT_MODEL), _k()))


@app.get("/api/evaluation")
def evaluation():
    return jsonify(service.evaluation())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
