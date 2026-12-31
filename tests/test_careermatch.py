"""Tests : python -m pytest -q"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careermatch.metrics import per_query  # noqa: E402
from careermatch.onet import OnetCatalog  # noqa: E402
from careermatch.profile import build_profile  # noqa: E402
from careermatch.text import norm_skill, split_skills  # noqa: E402


@pytest.fixture(scope="session")
def cat():
    return OnetCatalog()


def test_onet_catalog(cat):
    assert cat.n == 910
    assert cat.comp.shape == (910, 35)
    assert cat.R.shape[0] == 910 and cat.n_items > 5000


def test_normalisation():
    assert norm_skill("React.js") == norm_skill("reactjs") == "react"
    assert norm_skill("AWS") == norm_skill("amazon web services")
    assert split_skills("python;_rare_skill_;html/css") == ["python", "html", "css"]


def test_profile_maps_skills(cat):
    p = build_profile(["Python", "Docker", "communication"], cat)
    assert "python" in p.matched and "docker" in p.matched
    assert "communication" not in p.matched          # soft skill -> compétences O*NET
    assert p.generic.sum() >= 1


def test_metrics_perfect_and_worst():
    S = np.array([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    pq = per_query(S, [{0: 1}, {0: 1}], ks=(1, 3))
    assert pq.loc[0, "MRR"] == 1.0 and pq.loc[0, "NDCG@1"] == 1.0
    assert pq.loc[1, "rank"] == 3 and pq.loc[1, "HR@1"] == 0.0


def test_training_never_reads_jth():
    """Contrainte du projet : l'entraînement n'utilise que O*NET."""
    src = (ROOT / "scripts" / "train.py").read_text(encoding="utf-8")
    imported = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert "careermatch.jth" not in imported
    assert "JTH_" not in src                          # aucun chemin vers les fichiers JTH
    for f in [*(ROOT / "src" / "careermatch" / "models").glob("*.py"), ROOT / "src" / "careermatch" / "pseudo.py"]:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any("jth" in m for m in mods), f.name


@pytest.mark.skipif(not (ROOT / "artifacts" / "models.joblib").exists(), reason="modèles non entraînés")
def test_api():
    sys.path.insert(0, str(ROOT / "backend"))
    from app import app
    c = app.test_client()
    assert c.get("/api/health").json["statut"] == "ok"
    r = c.post("/api/recommend", json={"skills": "python, docker, sql", "k": 5})
    assert r.status_code == 200 and len(r.json["recommandations"]) == 5
    assert c.post("/api/recommend", json={"skills": ""}).status_code == 400
    for m in c.get("/api/models").json["modeles"]:
        r = c.post("/api/recommend", json={"skills": "vhdl, fpga", "model": m["id"], "k": 3})
        assert r.status_code == 200, m["id"]
    cid = c.get("/api/jth/sample?n=1").json[0]["candidate_id"]
    assert "verite_terrain" in c.get(f"/api/jth/candidates/{cid}").json
    from io import BytesIO
    r = c.post("/api/recommend/cv", data={"cv": (BytesIO(b"Developpeur Python, Django, Docker, SQL"), "cv.txt")},
               content_type="multipart/form-data")
    assert r.status_code == 200 and "python" in r.json["cv"]["skills"]


def test_app_skills_equivalences_and_contact():
    """Nettoyage propre à l'application (n'intervient pas dans l'évaluation)."""
    from careermatch.app_skills import prepare_skills, strip_contact
    skills, equiv, methods = prepare_skills(["Laravel", "Next.js", "Express.js", "Agile", "python"])
    assert equiv["laravel"] == ["php"] and "react" in equiv["next"] and equiv["express"] == ["node"]
    assert methods == ["agile"] and "agile" not in skills and "python" in skills
    t = strip_contact("LinkedIn: linkedin.com/in/x | GitHub: github.com/x | a.b@gmail.com | +212 707 729 522 Skills: Git, GitHub")
    assert "linkedin" not in t.lower() and "@" not in t and "GitHub" in t
