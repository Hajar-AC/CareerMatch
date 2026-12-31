const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const FAM_COLOR = { "Référence": "var(--ref)", "Popularité": "var(--ref)", "Content-based": "var(--cb)",
  "Collaborative filtering": "var(--cf)", "Deep learning": "var(--dl)", "Hybride": "var(--hy)", "Machine learning (LTR)": "var(--ml)", "Graph neural network": "#0e9aa7" };
const SIG_LABEL = { cb_tfidf: "Contenu TF-IDF", cb_competences: "Contenu compétences", cf_itemknn: "CF item-kNN",
  cf_als: "CF ALS", dl_two_tower: "Deep learning", popularity: "Popularité" };
const SIG_COLOR = { cb_tfidf: "var(--cb)", cb_competences: "var(--cb)", cf_itemknn: "var(--cf)", cf_als: "var(--cf)",
  dl_two_tower: "var(--dl)", popularity: "var(--ref)" };
let MODELS = [];

async function api(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.erreur || `Erreur ${r.status}`);
  return j;
}

// ---------------------------------------------------------------- onglets
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === b.dataset.tab));
  if (b.dataset.tab === "jth" && !$("#jthList").children.length) loadJth();
  if (b.dataset.tab === "eval" && !$("#bars").children.length) loadEval();
}));

// ---------------------------------------------------------------- modèles
async function init() {
  const m = await api("/api/models");
  MODELS = m.modeles;
  for (const sel of [$("#model"), $("#jthModel")]) {
    sel.innerHTML = MODELS.map((x) => `<option value="${x.id}" ${x.id === m.defaut ? "selected" : ""}>${esc(x.label)}</option>`).join("");
  }
  const showDesc = () => { const x = MODELS.find((y) => y.id === $("#model").value); $("#modelDesc").textContent = x ? `${x.famille} — ${x.description}` : ""; };
  $("#model").addEventListener("change", showDesc); showDesc();
}
$("#k").addEventListener("input", () => ($("#kVal").textContent = $("#k").value));
$("#cv").addEventListener("change", () => ($("#cvName").textContent = $("#cv").files[0]?.name || "Importer un CV (PDF, DOCX, TXT)"));

// ---------------------------------------------------------------- rendu d'une recommandation
function renderReco(r) {
  const sig = Object.entries(r.signaux || {}).map(([k, v]) => {
    const w = Math.min(100, Math.max(0, (v + 1) / 5 * 100));
    return `<div class="sig"><span>${SIG_LABEL[k] || k}</span><div class="track"><div class="fill" style="width:${w}%;background:${SIG_COLOR[k]}"></div></div><span>${v.toFixed(2)}</span></div>`;
  }).join("");
  return `<article class="reco ${r.correct ? "correct" : ""}">
    <div class="rank">${r.rang}</div>
    <div>
      <h3>${esc(r.titre)} ${r.correct ? '<span class="badge ok">métier réel ✓</span>' : ""}</h3>
      <div class="meta">${esc(r.code)} · ${esc(r.groupe)}</div>
      <p class="desc">${esc(r.description)}</p>
      ${r.technologies_communes.length ? `<div class="sec">Vos technologies utilisées dans ce métier</div>${r.technologies_communes.map((t) => `<span class="chip ok">${esc(t)}</span>`).join("")}` : ""}
      <div class="sec">Compétences clés O*NET</div>
      ${r.competences_cles.map((c) => `<span class="chip ${c.possedee ? "ok" : ""}">${esc(c.nom)}</span>`).join("")}
      ${r.technologies_a_acquerir.length ? `<div class="sec">Technologies à acquérir</div>${r.technologies_a_acquerir.map((t) => `<span class="chip miss">${esc(t)}</span>`).join("")}` : ""}
      <details><summary>Pourquoi ce métier ? (signal de chaque méthode, z-score)</summary>${sig}</details>
    </div></article>`;
}

function renderProfile(p, el) {
  const rec = Object.keys(p.technologies_reconnues || {});
  el.innerHTML = `
    <div class="sec hint">Technologies reconnues dans O*NET (${rec.length})</div>${rec.map((s) => `<span class="chip blue">${esc(s)}</span>`).join("") || "—"}
    ${Object.keys(p.equivalences || {}).length ? `<div class="sec hint" style="margin-top:8px">Absents d'O*NET, reliés à leur technologie de base</div>${Object.entries(p.equivalences).map(([s, t]) => `<span class="chip blue">${esc(s)} → ${esc(t.join(", "))}</span>`).join("")}` : ""}
    ${p.methodes?.length ? `<div class="sec hint" style="margin-top:8px">Méthodes de travail (pas de technologie O*NET)</div>${p.methodes.map((s) => `<span class="chip">${esc(s)}</span>`).join("")}` : ""}
    <div class="sec hint" style="margin-top:8px">Compétences O*NET déduites</div>${(p.competences_onet || []).map((s) => `<span class="chip ok">${esc(s)}</span>`).join("") || "—"}
    ${p.non_reconnues?.length ? `<div class="sec hint" style="margin-top:8px">Non reconnues</div>${p.non_reconnues.map((s) => `<span class="chip">${esc(s)}</span>`).join("")}` : ""}`;
}

// ---------------------------------------------------------------- recommandation
$("#go").addEventListener("click", async () => {
  const out = $("#results");
  out.innerHTML = '<div class="loading">Calcul des recommandations…</div>';
  try {
    let res;
    const model = $("#model").value, k = $("#k").value;
    if ($("#cv").files[0]) {
      const fd = new FormData(); fd.append("cv", $("#cv").files[0]); fd.append("model", model); fd.append("k", k);
      res = await api("/api/recommend/cv", { method: "POST", body: fd });
      $("#skills").value = res.cv.skills.join(", ");
      $("#cv").value = ""; $("#cvName").textContent = "Importer un CV (PDF, DOCX, TXT)";
    } else {
      res = await api("/api/recommend", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ skills: $("#skills").value, model, k: +k }) });
    }
    renderProfile(res.profil, $("#profile"));
    out.innerHTML = res.recommandations.length ? res.recommandations.map(renderReco).join("") : `<div class="empty">${esc(res.message)}</div>`;
  } catch (e) { out.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
});

// ---------------------------------------------------------------- démo JTH
async function loadJth() {
  $("#jthList").innerHTML = '<div class="loading">Chargement…</div>';
  const list = await api("/api/jth/sample?n=12");
  $("#jthList").innerHTML = list.map((c) => `<button class="cand" data-id="${c.candidate_id}">
      <b>Candidat #${c.candidate_id}</b><small>${esc(c.competences.slice(0, 8).join(", "))}</small></button>`).join("");
  document.querySelectorAll(".cand").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".cand").forEach((x) => x.classList.toggle("sel", x === b));
    showJth(b.dataset.id);
  }));
}
async function showJth(id) {
  const out = $("#jthResult");
  out.innerHTML = '<div class="loading">Calcul…</div>';
  try {
    const r = await api(`/api/jth/candidates/${id}?model=${$("#jthModel").value}&k=10`);
    const hit = r.recommandations.find((x) => x.correct);
    out.innerHTML = `<div class="truth"><b>Vérité terrain JTH</b> : « ${esc(r.verite_terrain.job_category)} » → ${r.verite_terrain.metiers_onet.map((m) => esc(m.titre)).join(", ")}
      <br>${hit ? `Trouvé au rang <b>${hit.rang}</b> sur 10.` : "Pas dans le top 10."}
      <div style="margin-top:6px">${r.profil.competences.map((s) => `<span class="chip">${esc(s)}</span>`).join("")}</div></div>
      ${r.recommandations.map(renderReco).join("")}`;
  } catch (e) { out.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
$("#reload").addEventListener("click", loadJth);
$("#jthModel").addEventListener("change", () => { const s = document.querySelector(".cand.sel"); if (s) showJth(s.dataset.id); });

// ---------------------------------------------------------------- évaluation
let EVAL = null;
const NAMES = { random: "Hasard", popularity: "Popularité O*NET", cb_tfidf: "CB TF-IDF", cb_competences: "CB compétences",
  cf_itemknn: "CF item-kNN", cf_als: "CF ALS", dl_two_tower: "DL two-tower", hybrid_weighted: "Hybride", ml_lambdamart: "ML LambdaMART", gnn_lightgcn: "GNN LightGCN" };
async function loadEval() {
  EVAL = await api("/api/evaluation");
  if (!EVAL.jth) { $("#bars").innerHTML = '<div class="err">Lancez d\'abord : python scripts/evaluate.py</div>'; return; }
  const sc = [...new Set(EVAL.jth.map((r) => r.scenario))];
  $("#scenario").innerHTML = sc.map((s) => `<option>${s}</option>`).join("");
  $("#metric").innerHTML = ["NDCG@10", "MRR", "HR@1", "HR@5", "HR@10", "MAP@10", "Recall@10", "Couverture@10"].map((m) => `<option>${m}</option>`).join("");
  $("#scenario").onchange = $("#metric").onchange = drawEval;
  drawEval();
  const o = EVAL.onet || [];
  $("#onetTable").innerHTML = table(o, ["modele", "famille", "HR@1", "HR@10", "NDCG@10", "MRR", "Couverture@10"]);
  const w = EVAL.entrainement?.poids_hybride;
  if (w) $("#weights").innerHTML = `<div class="sec hint" style="margin-top:12px">Poids appris par l'hybride (sur O*NET)</div>` +
    Object.entries(w).map(([k, v]) => `<span class="chip">${SIG_LABEL[k] || k} : ${v}</span>`).join("");
}
function table(rows, cols) {
  const best = {};
  cols.slice(2).forEach((c) => (best[c] = Math.max(...rows.filter((r) => r.modele !== "random").map((r) => r[c]))));
  return `<table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) =>
    `<tr>${cols.map((c) => `<td>${typeof r[c] === "number" ? (r[c] === best[c] ? `<b>${r[c].toFixed(3)}</b>` : r[c].toFixed(3)) : esc(c === "modele" ? NAMES[r[c]] || r[c] : r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function drawEval() {
  const sc = $("#scenario").value, m = $("#metric").value;
  const rows = EVAL.jth.filter((r) => r.scenario === sc);
  const max = Math.max(...rows.map((r) => r[m]));
  $("#bars").innerHTML = rows.map((r) => `<div class="bar"><span>${NAMES[r.modele] || r.modele}</span>
    <div class="track"><div class="fill" style="width:${(r[m] / max) * 100}%;background:${FAM_COLOR[r.famille]}"></div></div><b>${r[m].toFixed(3)}</b></div>`).join("");
  $("#evalTable").innerHTML = table(rows, ["modele", "famille", "HR@1", "HR@5", "HR@10", "NDCG@10", "MRR", "MAP@10", "Recall@10", "Couverture@10", "NDCG@10_IC95"]);
}

init().catch((e) => ($("#results").innerHTML = `<div class="err">API indisponible : ${esc(e.message)}</div>`));
