"""Chemins et constantes du projet CareerMatch.

Règle centrale du projet :
  * O*NET 31.0  -> sert à construire les vecteurs métiers et à ENTRAÎNER tous les modèles.
  * JTH         -> sert UNIQUEMENT à ÉVALUER les recommandations (aucun apprentissage dessus).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ONET_DIR = DATA / "onet"
JTH_DIR = DATA / "jth"
CONFIGS = ROOT / "configs"
ARTIFACTS = ROOT / "artifacts"      # modèles entraînés (sur O*NET)
REPORTS = ROOT / "reports"          # résultats d'évaluation (sur JTH)

ONET_OCCUPATIONS = ONET_DIR / "onet_occupations.parquet"
ONET_SKILLS = ONET_DIR / "onet_occupation_skills_detailed.parquet"
ONET_VECTORS = ONET_DIR / "onet_occupation_vectors.parquet"

JTH_CANDIDATES = JTH_DIR / "candidates.csv"
JTH_JOBS = JTH_DIR / "jobs.csv"
JTH_HISTORY = JTH_DIR / "history.csv"

ROLE_TO_ONET = CONFIGS / "role_to_onet.csv"
SKILL_ALIASES = CONFIGS / "skill_aliases.csv"

SEED = 42

# Colonnes JTH utilisées comme ENTRÉE du recommandeur (le profil du candidat).
# job_category / expertise_area ne sont PAS utilisées en entrée : elles servent
# à construire la vérité terrain, les utiliser serait une fuite d'information.
CANDIDATE_SKILL_COLUMNS = [
    "skills",
    "llm_hard_skills",
    "llm_programming_languages",
    "llm_tools_technologies",
    "llm_soft_skills",
]

# Étapes du processus de recrutement JTH -> pertinence graduée (scénario « candidatures »)
STAGE_GRADE = {
    "Application Made": 0,
    "Shortlist": 0,
    "Qualification": 0,
    "Resume Sent": 1,
    "1st Interview": 2,
    "2nd Interview": 2,
    "3rd Interview": 2,
    "4th Interview": 2,
    "Offer Received": 3,
    "Offer Accepted": 3,
}

K_VALUES = (1, 3, 5, 10, 20)
