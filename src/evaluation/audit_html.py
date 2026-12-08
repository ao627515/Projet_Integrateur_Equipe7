"""Génère une interface HTML autonome, sobre et hors ligne pour annoter les CSV d'audit de fidélité."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.common.io import atomic_write_text
from src.generation.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audit de fidélité : __FILE_NAME__</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    font-size: 14px;
    line-height: 1.5;
    color: #1f2937;
    background: #f3f4f6;
  }
  .container { max-width: 1360px; margin: 0 auto; }
  .bar {
    background: #ffffff;
    border: 1px solid #d1d5db;
    padding: 10px 14px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
  }
  .bar-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  h1 { margin: 0; font-size: 16px; font-weight: 600; color: #111827; }
  .muted { color: #6b7280; font-size: 12px; }
  select, button, input[type="text"], textarea {
    font: inherit;
    color: #111827;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    padding: 5px 9px;
  }
  button { cursor: pointer; background: #f8fafc; }
  button:hover { background: #e2e8f0; }
  button.primary { background: #1e293b; color: #ffffff; border-color: #1e293b; }
  button.primary:hover { background: #334155; }
  button.active { background: #1e293b; color: #ffffff; border-color: #1e293b; }
  button:disabled { opacity: 0.45; cursor: default; }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 12px;
  }
  @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
  .panel {
    background: #ffffff;
    border: 1px solid #d1d5db;
    padding: 14px;
  }
  .panel h2 {
    margin: 0 0 8px 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #374151;
    border-bottom: 1px solid #e5e7eb;
    padding-bottom: 5px;
  }
  .meta-line {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: #374151;
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    padding: 6px 8px;
    margin-bottom: 10px;
  }
  .meta-line strong { color: #111827; }
  .question-box {
    font-size: 15px;
    font-weight: 600;
    color: #111827;
    margin-bottom: 10px;
  }
  .text-block {
    white-space: pre-wrap;
    word-wrap: break-word;
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    padding: 10px;
    max-height: 460px;
    overflow-y: auto;
    font-size: 13.5px;
  }
  .ref-item {
    margin-top: 8px;
    font-size: 12.5px;
    border-top: 1px solid #e5e7eb;
    padding-top: 6px;
  }
  .ref-item strong { display: inline-block; min-width: 145px; color: #374151; }
  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 10px;
  }
  .field-box {
    border: 1px solid #e5e7eb;
    padding: 8px 10px;
    background: #f9fafb;
  }
  .field-title { font-weight: 600; font-size: 12.5px; margin-bottom: 6px; color: #111827; }
  .radios { display: flex; flex-wrap: wrap; gap: 10px; }
  .radios label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; font-size: 13px; }
  .full-row { margin-top: 8px; }
  .full-row input[type="text"], .full-row textarea { width: 100%; }
  .warn {
    margin-top: 8px;
    padding: 6px 8px;
    background: #fef3c7;
    border: 1px solid #f59e0b;
    font-size: 12.5px;
    color: #78350f;
    display: none;
  }
  .status-msg { font-size: 12px; color: #374151; }
  details.prompt-ref {
    margin-bottom: 10px;
    border: 1px solid #d1d5db;
    background: #f9fafb;
    padding: 6px 10px;
    font-size: 12.5px;
  }
  details.prompt-ref summary { cursor: pointer; font-weight: 600; color: #111827; }
  details.prompt-ref pre {
    white-space: pre-wrap;
    margin: 8px 0 4px 0;
    padding: 8px;
    background: #ffffff;
    border: 1px solid #e5e7eb;
    font-family: inherit;
    font-size: 12.5px;
  }
</style>
</head>
<body>
<div class="container">
  <div class="bar">
    <div class="bar-group">
      <h1>Audit de fidélité</h1>
      <span class="muted">(__FILE_NAME__)</span>
    </div>
    <div class="bar-group">
      <label for="roleSelect"><strong>Rôle :</strong></label>
      <select id="roleSelect">
        <option value="annot1">Alexis (annot1)</option>
        <option value="annot2">Faridatou (annot2)</option>
        <option value="juriste">Juriste (avis_juriste)</option>
      </select>
      <span id="progressLabel" class="status-msg">0 / 0 annotées</span>
      <input type="file" id="csvImportInput" accept=".csv" style="display:none">
      <button type="button" id="importBtn">Importer CSV</button>
      <button type="button" id="exportBtn" class="primary">Exporter CSV annoté</button>
    </div>
  </div>

  <div class="bar">
    <div class="bar-group" id="filterButtons">
      <button type="button" data-filter="all" class="active">Toutes</button>
      <button type="button" data-filter="double">Double annotation</button>
      <button type="button" data-filter="juriste">Relecture juriste</button>
      <button type="button" data-filter="todo">Non annotées</button>
    </div>
    <div class="bar-group">
      <button type="button" id="prevBtn">&larr; Précédente</button>
      <select id="jumpSelect"></select>
      <button type="button" id="nextBtn">Suivante &rarr;</button>
      <span id="saveStatus" class="muted">Prêt</span>
    </div>
  </div>

  <div class="grid">
    <div class="panel">
      <h2>Question et réponse générée (LLM)</h2>
      <div class="meta-line" id="leftMeta"></div>
      <div class="question-box" id="questionText"></div>
      <div class="text-block" id="llmResponse"></div>
      <div class="ref-item" id="llmMeta"></div>
    </div>

    <div class="panel">
      <h2>Référence officielle (Code du travail)</h2>
      <div class="meta-line" id="rightMeta"></div>
      <div class="text-block" id="officialArticles"></div>
      <div id="refDetails"></div>
    </div>
  </div>

  <div class="panel">
    <h2 id="formHeading">Évaluation manuelle</h2>
    <details class="prompt-ref">
      <summary id="promptSummary">Afficher le prompt système de référence et les règles de la grille (section 4.3)</summary>
      <pre id="systemPromptBox"></pre>
      <div class="muted">
        Rappel grille (section 4.3) : <strong>Fidèle</strong> = tous les points clés couverts | <strong>Incomplète</strong> = règle juste mais oubli | <strong>Erronée</strong> = contredit la loi ou erreur numérique (<code>nombres_exacts = Non</code>) | <strong>Respect prompt</strong> = zéro connaissance hors texte + ton neutre + rappel documentaire.
      </div>
    </details>
    <div id="annotForm"></div>
    <div class="warn" id="numRuleWarn">
      Règle du protocole (section 4.3) : <strong>nombres_exacts = Non</strong> entraîne automatiquement <strong>verdict_fidelite = Erronée</strong>.
    </div>
  </div>
</div>

<script id="audit-data" type="application/json">__JSON_PAYLOAD__</script>
<script>
(function () {
  const payload = JSON.parse(document.getElementById("audit-data").textContent);
  const headers = payload.headers;
  let rows = payload.rows;
  const storageKey = "audit_fidelite_b4::" + payload.fileName;

  document.getElementById("promptSummary").textContent =
    "Afficher le prompt système de référence (v" + (payload.promptVersion || "-") + ") et les règles de la grille (section 4.3)";
  document.getElementById("systemPromptBox").textContent = payload.systemPrompt || "(Prompt système non fourni)";

  let state = {
    role: "annot1",
    filter: "all",
    currentId: rows.length ? rows[0].id : ""
  };

  function loadSaved() {
    try {
      const raw = localStorage.getItem(storageKey);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved && Array.isArray(saved.rows) && saved.rows.length === rows.length) {
        rows = saved.rows;
      }
      if (saved && saved.role) state.role = saved.role;
    } catch (_) {}
  }

  function persist() {
    try {
      localStorage.setItem(storageKey, JSON.stringify({ role: state.role, rows: rows }));
      document.getElementById("saveStatus").textContent = "Enregistré (" + new Date().toLocaleTimeString() + ")";
    } catch (_) {
      document.getElementById("saveStatus").textContent = "Mémoire locale indisponible";
    }
  }

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function isDoneForRole(row, role) {
    if (role === "juriste") {
      return Boolean((row.avis_juriste || "").trim());
    }
    const s = role;
    return Boolean((row["verdict_fidelite_" + s] || "").trim())
      && Boolean((row["nombres_exacts_" + s] || "").trim())
      && Boolean((row["respect_prompt_" + s] || "").trim());
  }

  function getFilteredRows() {
    if (state.filter === "double") return rows.filter(r => r.double_annotation === "oui");
    if (state.filter === "juriste") return rows.filter(r => r.relecture_juriste === "oui");
    if (state.filter === "todo") return rows.filter(r => !isDoneForRole(r, state.role));
    return rows;
  }

  function updateProgress() {
    const relevant = state.filter === "juriste"
      ? rows.filter(r => r.relecture_juriste === "oui")
      : (state.filter === "double" ? rows.filter(r => r.double_annotation === "oui") : rows);
    const done = relevant.filter(r => isDoneForRole(r, state.role)).length;
    document.getElementById("progressLabel").textContent = done + " / " + relevant.length + " annotées";
  }

  function renderNav() {
    const filtered = getFilteredRows();
    const jump = document.getElementById("jumpSelect");
    jump.innerHTML = "";
    if (!filtered.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Aucune fiche";
      jump.appendChild(opt);
      document.getElementById("prevBtn").disabled = true;
      document.getElementById("nextBtn").disabled = true;
      return null;
    }
    let idx = filtered.findIndex(r => r.id === state.currentId);
    if (idx === -1) {
      idx = 0;
      state.currentId = filtered[0].id;
    }
    filtered.forEach((r, i) => {
      const opt = document.createElement("option");
      opt.value = r.id;
      const mark = isDoneForRole(r, state.role) ? "[OK] " : "";
      opt.textContent = mark + r.id + " (" + (i + 1) + "/" + filtered.length + ")";
      if (r.id === state.currentId) opt.selected = true;
      jump.appendChild(opt);
    });
    document.getElementById("prevBtn").disabled = idx <= 0;
    document.getElementById("nextBtn").disabled = idx >= filtered.length - 1;
    return filtered[idx];
  }

  function renderRadioGroup(name, label, options, currentVal) {
    const items = options.map(opt => {
      const checked = currentVal === opt ? "checked" : "";
      return '<label><input type="radio" name="' + name + '" value="' + esc(opt) + '" ' + checked + '> ' + esc(opt) + '</label>';
    }).join("");
    return '<div class="field-box"><div class="field-title">' + esc(label) + '</div><div class="radios">' + items + '</div></div>';
  }

  function renderForm(row) {
    const form = document.getElementById("annotForm");
    const warn = document.getElementById("numRuleWarn");
    warn.style.display = "none";

    if (state.role === "juriste") {
      document.getElementById("formHeading").textContent = "Relecture juriste (" + row.id + ")";
      const existing = [
        "<strong>Annot 1 (Alexis) :</strong> " + esc(row.verdict_fidelite_annot1 || "-") + (row.commentaire_annot1 ? " : " + esc(row.commentaire_annot1) : ""),
        "<strong>Annot 2 (Faridatou) :</strong> " + esc(row.verdict_fidelite_annot2 || "-") + (row.commentaire_annot2 ? " : " + esc(row.commentaire_annot2) : "")
      ].join("<br>");
      form.innerHTML =
        '<div class="muted" style="margin-bottom:8px;">' + existing + '</div>' +
        '<div class="full-row"><div class="field-title">Avis juriste (<code>avis_juriste</code>)</div>' +
        '<textarea id="juristeInput" rows="3" placeholder="Validation juridique, remarques sur les articles ou renvois...">' + esc(row.avis_juriste || "") + '</textarea></div>';
      document.getElementById("juristeInput").addEventListener("input", function (e) {
        row.avis_juriste = e.target.value;
        persist();
        updateProgress();
      });
      return;
    }

    const s = state.role;
    const roleLabel = s === "annot1" ? "Alexis (annot1)" : "Faridatou (annot2)";
    document.getElementById("formHeading").textContent = "Évaluation manuelle : " + roleLabel + " (" + row.id + ")";

    const vKey = "verdict_fidelite_" + s;
    const nKey = "nombres_exacts_" + s;
    const rKey = "renvoi_respecte_" + s;
    const pKey = "respect_prompt_" + s;
    const cKey = "commentaire_" + s;

    form.innerHTML =
      '<div class="form-grid">' +
        renderRadioGroup(vKey, "1. Verdict de fidélité", ["Fidèle", "Incomplète", "Erronée"], row[vKey] || "") +
        renderRadioGroup(nKey, "2. Nombres exacts", ["Oui", "Non", "N/A"], row[nKey] || "") +
        renderRadioGroup(rKey, "3. Renvoi externe respecté", ["Oui", "Non", "N/A"], row[rKey] || "") +
        renderRadioGroup(pKey, "4. Respect du prompt système", ["Oui", "Partiel", "Non"], row[pKey] || "") +
      '</div>' +
      '<div class="full-row">' +
        '<div class="field-title">5. Commentaire (optionnel, utile si Incomplète / Erronée / Partiel)</div>' +
        '<input type="text" id="commentInput" value="' + esc(row[cKey] || "") + '" placeholder="Ex. oubli exception art. 185, erreur délai...">' +
      '</div>';

    if (row[nKey] === "Non") warn.style.display = "block";

    form.querySelectorAll('input[type="radio"]').forEach(el => {
      el.addEventListener("change", function (e) {
        row[e.target.name] = e.target.value;
        if (e.target.name === nKey && e.target.value === "Non") {
          row[vKey] = "Erronée";
          const vErr = form.querySelector('input[name="' + vKey + '"][value="Erronée"]');
          if (vErr) vErr.checked = true;
          warn.style.display = "block";
        } else if (e.target.name === nKey) {
          warn.style.display = "none";
        }
        persist();
        updateProgress();
        renderNav();
      });
    });

    document.getElementById("commentInput").addEventListener("input", function (e) {
      row[cKey] = e.target.value;
      persist();
    });
  }

  function render() {
    document.getElementById("roleSelect").value = state.role;
    updateProgress();
    const row = renderNav();
    if (!row) {
      document.getElementById("leftMeta").innerHTML = "";
      document.getElementById("questionText").textContent = "Aucune fiche dans ce filtre.";
      document.getElementById("llmResponse").textContent = "";
      document.getElementById("llmMeta").innerHTML = "";
      document.getElementById("rightMeta").innerHTML = "";
      document.getElementById("officialArticles").textContent = "";
      document.getElementById("refDetails").innerHTML = "";
      document.getElementById("annotForm").innerHTML = "";
      return;
    }

    document.getElementById("leftMeta").innerHTML =
      "<span><strong>ID:</strong> " + esc(row.id) + "</span>" +
      "<span><strong>Origine:</strong> " + esc(row.origine || "-") + "</span>" +
      "<span><strong>Type:</strong> " + esc(row.type_question || "-") + "</span>" +
      "<span><strong>Renvoi externe:</strong> " + esc(row.renvoi_externe || "-") + "</span>" +
      "<span><strong>Double annot:</strong> " + esc(row.double_annotation) + "</span>" +
      "<span><strong>Juriste:</strong> " + esc(row.relecture_juriste) + "</span>";

    document.getElementById("questionText").textContent = row.question || "";
    document.getElementById("llmResponse").textContent = row.reponse_llm || "(Réponse vide)";
    document.getElementById("llmMeta").innerHTML =
      "<strong>Modèle:</strong> " + esc(row.modele_llm || "-") +
      " (prompt " + esc(row.prompt_version || "-") + ") | " +
      "<strong>Action:</strong> " + esc(row.action_llm) + " | " +
      "<strong>Articles cités:</strong> " + esc(row.articles_cites_llm || "-") + " | " +
      "<strong>Citations valides (auto):</strong> " + esc(row.citations_valides_auto) + " | " +
      "<strong>Renvoi détecté (LLM):</strong> " + esc(row.renvoi_externe_detecte_llm);

    document.getElementById("rightMeta").innerHTML =
      "<span><strong>Art. principal:</strong> " + esc(row.article_principal || "-") + "</span>" +
      "<span><strong>Art. complémentaires:</strong> " + esc(row.articles_complementaires || "-") + "</span>" +
      "<span><strong>Top-5 fournis:</strong> " + esc(row.top5_fournis || "-") + "</span>";

    document.getElementById("officialArticles").textContent = row.extraits_articles_attendus || "(Aucun extrait attendu renseigné)";

    const refFields = [
      ["Points clés", row.points_cles],
      ["Nombres clés", row.nombres_cles],
      ["Conditions / exceptions", row.conditions_exceptions],
      ["Erreurs fréquentes", row.erreurs_frequentes],
      ["Réponse de référence", row.reponse_reference]
    ].filter(pair => (pair[1] || "").trim().length > 0);
    document.getElementById("refDetails").innerHTML = refFields.map(pair =>
      '<div class="ref-item"><strong>' + esc(pair[0]) + ':</strong> ' + esc(pair[1]) + '</div>'
    ).join("");

    renderForm(row);
  }

  function csvEscape(val) {
    const s = String(val == null ? "" : val);
    if (/[",\\n\\r]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function exportCsv() {
    const lines = [headers.map(csvEscape).join(",")];
    rows.forEach(r => lines.push(headers.map(h => csvEscape(r[h])).join(",")));
    const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = payload.fileName.replace(/\\.csv$/i, "") + "_" + state.role + ".csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function parseCsv(text) {
    const clean = text.replace(/^\\ufeff/, "");
    const out = [];
    let row = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      if (inQuotes) {
        if (ch === '"' && clean[i + 1] === '"') { cur += '"'; i++; }
        else if (ch === '"') { inQuotes = false; }
        else { cur += ch; }
      } else {
        if (ch === '"') { inQuotes = true; }
        else if (ch === ",") { row.push(cur); cur = ""; }
        else if (ch === "\\r" && clean[i + 1] === "\\n") { row.push(cur); out.push(row); row = []; cur = ""; i++; }
        else if (ch === "\\n") { row.push(cur); out.push(row); row = []; cur = ""; }
        else { cur += ch; }
      }
    }
    if (cur.length > 0 || row.length > 0) { row.push(cur); out.push(row); }
    if (out.length < 2) return [];
    const hdr = out[0];
    return out.slice(1).filter(r => r.some(c => c !== "")).map(vals => {
      const obj = {};
      hdr.forEach((h, idx) => { obj[h] = vals[idx] || ""; });
      return obj;
    });
  }

  document.getElementById("roleSelect").addEventListener("change", function (e) {
    state.role = e.target.value;
    persist();
    render();
  });

  document.getElementById("filterButtons").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", function () {
      document.getElementById("filterButtons").querySelectorAll("button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.getAttribute("data-filter");
      render();
    });
  });

  document.getElementById("jumpSelect").addEventListener("change", function (e) {
    state.currentId = e.target.value;
    render();
  });

  document.getElementById("prevBtn").addEventListener("click", function () {
    const filtered = getFilteredRows();
    const idx = filtered.findIndex(r => r.id === state.currentId);
    if (idx > 0) { state.currentId = filtered[idx - 1].id; render(); }
  });

  document.getElementById("nextBtn").addEventListener("click", function () {
    const filtered = getFilteredRows();
    const idx = filtered.findIndex(r => r.id === state.currentId);
    if (idx >= 0 && idx < filtered.length - 1) { state.currentId = filtered[idx + 1].id; render(); }
  });

  document.getElementById("exportBtn").addEventListener("click", exportCsv);
  document.getElementById("importBtn").addEventListener("click", function () {
    document.getElementById("csvImportInput").click();
  });
  document.getElementById("csvImportInput").addEventListener("change", function (e) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function (ev) {
      const imported = parseCsv(String(ev.target.result || ""));
      if (!imported.length) return;
      const byId = {};
      imported.forEach(r => { if (r.id) byId[r.id] = r; });
      rows = rows.map(r => byId[r.id] ? Object.assign({}, r, byId[r.id]) : r);
      persist();
      render();
    };
    reader.readAsText(file, "utf-8");
    e.target.value = "";
  });

  loadSaved();
  render();
})();
</script>
</body>
</html>
"""


def _safe_json_for_html(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")


def export_audit_html(
    csv_path: Path,
    html_path: Path | None = None,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    prompt_version: str = SYSTEM_PROMPT_VERSION,
) -> Path:
    """Génère une interface HTML autonome hors ligne à partir d'un CSV d'audit de fidélité."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV d'audit introuvable : '{csv_path}'.")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or ())
        rows = [dict(row) for row in reader]

    if not headers or not rows:
        raise ValueError(f"Le fichier CSV '{csv_path}' est vide ou sans en-têtes.")

    target = html_path if html_path is not None else csv_path.with_suffix(".html")
    payload = {
        "fileName": csv_path.name,
        "promptVersion": prompt_version,
        "systemPrompt": system_prompt,
        "headers": headers,
        "rows": rows,
    }
    html = (
        _HTML_TEMPLATE.replace("__FILE_NAME__", csv_path.name)
        .replace("__JSON_PAYLOAD__", _safe_json_for_html(payload))
    )
    atomic_write_text(target, html, encoding="utf-8")
    return target


__all__ = ["export_audit_html"]
