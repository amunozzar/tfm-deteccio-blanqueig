# ruff: noqa: E501
"""Bloc 10b (D27): pàgina del quadre de comandament (HTML, CSS i JavaScript en un sol fitxer).

En directe, la pàgina pregunta /api/estat cada segon i es redibuixa. En una còpia estàtica, les
dades són a dins (constant DADES) i no fa cap petició. Colors: paleta de referència validada
(blau, taronja, aqua i groc per als quatre sistemes; parella divergent blau i vermell per a les
contribucions), amb valors propis per al mode fosc.
"""

HTML = r"""<!doctype html>
<html lang="ca">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plataforma AML en flux</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f6f8;--line:#e3e5e8;
--text-primary:#191919;--text-secondary:#666666;--s1:#257de0;--s2:#f47230;--s3:#00b894;
--s4:#f2a600;--up:#ec4647;--down:#257de0;--ok:#0aac23;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;
--surface-2:#222428;--line:#34373c;--text-primary:#efefef;--text-secondary:#9c9c9c;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--up:#eb6263;--down:#338ced;--ok:#0aac23;
--crit:#dc3c3d}}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-1)}
.viz-root{background:var(--surface-1);color:var(--text-primary);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1240px;
margin:0 auto;padding:20px 16px 48px}
h1{font-size:22px;margin:0 0 2px}h2{font-size:15px;margin:0 0 8px}
.sub,.nota{color:var(--text-secondary);font-size:12px;margin:0 0 10px}
.barra{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}
.pill{padding:3px 10px;border-radius:12px;background:var(--surface-2);font-weight:600}
.pill.viu::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;
background:var(--ok);margin-right:6px;animation:batec 1.2s infinite}
@keyframes batec{50%{opacity:.25}}
.rellotge{font-variant-numeric:tabular-nums;font-size:18px;font-weight:600}
button{font:inherit;border:1px solid var(--line);background:var(--surface-2);
color:var(--text-primary);border-radius:6px;padding:3px 10px;cursor:pointer}
button.actiu{border-color:var(--s1);box-shadow:inset 0 0 0 1px var(--s1)}
.progres{height:6px;background:var(--surface-2);border-radius:3px;overflow:hidden;margin:4px 0 12px}
.progres div{height:100%;width:0;background:var(--s1);transition:width .4s}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.kpi{background:var(--surface-2);border-radius:8px;padding:10px 12px}
.kpi b{display:block;font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi span{color:var(--text-secondary);font-size:12px}
.graella2{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:14px;margin-bottom:14px}
.panell{background:var(--surface-1);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}
th.n{text-align:right}td.h{white-space:nowrap}
td.n{text-align:right;font-variant-numeric:tabular-nums}
#cua tr.fila{cursor:pointer}#cua tr.fila:hover,#cua tr.sel{background:var(--surface-2)}
.cua{max-height:430px;overflow-y:auto}
td.comptes small{display:block;color:var(--text-secondary);font-size:11.5px;margin-top:2px}
.tag{display:inline-block;padding:0 6px;border-radius:9px;font-size:11px;background:var(--surface-2)}
.tag.si{outline:1px solid var(--crit)}
.condicio{background:var(--surface-2);border-radius:6px;padding:6px 8px;margin:6px 0 10px;font-size:12.5px}
.rao{display:grid;grid-template-columns:minmax(0,1fr) 150px 52px;gap:8px;align-items:center;
padding:4px 0;border-bottom:1px solid var(--line);font-size:12.5px}
.rao small{display:block;color:var(--text-secondary)}
.eix{stroke:var(--text-secondary);stroke-width:1}
.grid{stroke:var(--line);stroke-width:1}
.tick{fill:var(--text-secondary);font-size:11px}
.etiq{fill:var(--text-primary);font-size:12px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
border:1px solid var(--line);border-radius:6px;padding:5px 8px;font-size:12px;
box-shadow:0 2px 8px rgba(0,0,0,.15)}
details summary{cursor:pointer;color:var(--text-secondary);font-size:12px;margin-top:6px}
@media (max-width:860px){.graella2{grid-template-columns:1fr}}
</style>
</head>
<body>
<main class="viz-root">
<h1>Detecció de blanqueig en flux</h1>
<p class="sub">Model servit: comb_s6_e6 (e4_s6 i l'E6 combinats), lots d'un minut i llindar de
validació per a 240 alertes al dia. Dades sintètiques (IBM AML HI-Small, plec F3).</p>
<div class="barra">
<span id="fase" class="pill">Connectant</span>
<span class="rellotge" id="rellotge"></span>
<span id="controls"></span>
</div>
<div class="progres" id="progres"><div></div></div>
<section class="kpis" id="kpis"></section>
<section class="graella2">
<div class="panell"><h2>Alertes per hora de comb_s6_e6</h2>
<p class="nota">Les darreres 48 hores simulades. La línia marca la capacitat dels analistes
(240 alertes al dia, 10 per hora).</p>
<div id="grafic-hores"></div>
<details><summary>Taula de dades</summary><div id="taula-hores"></div></details></div>
<div class="panell"><h2>Alertes per sistema</h2>
<p class="nota">Les mateixes transaccions puntuades en paral·lel pels quatre sistemes.</p>
<div id="grafic-models"></div></div>
</section>
<section class="graella2">
<div class="panell"><h2>Cua d'alertes de comb_s6_e6</h2>
<p class="nota">Les més recents primer. Fes clic en una alerta per veure per què ha saltat.</p>
<div class="cua"><table id="cua"></table></div></div>
<div class="panell" id="detall"><h2>Per què salta l'alerta</h2>
<p class="nota">Tria una alerta de la cua.</p></div>
</section>
<section class="graella2">
<div class="panell"><h2>Comptes amb més alertes</h2><table id="comptes"></table></div>
<div class="panell"><h2>Latència per etapa</h2>
<p class="nota">Mil·lisegons per lot (darrers 200 lots).</p><table id="latencia"></table></div>
</section>
<section class="panell" id="retro" hidden></section>
<div class="tip" id="tip" hidden></div>
</main>
<script>
const DADES = /*DADES*/null;
const NS = "http://www.w3.org/2000/svg";
const FASES = {preparant: "Preparant", escalfant: "Preparant l'estat dels comptes",
  directe: "En directe", avaluant: "Avaluant", acabat: "Acabat", rapida: "Processant"};
const ETAPES = {variables: "variables", e4_puntuacio: "puntuació e4_s6",
  gnn_preparacio: "E6: atributs i ports", gnn_puntuacio: "E6: graf i puntuació",
  combinacio: "combinació", calibratge: "calibratge", regles: "regles E0",
  explicacio: "explicació", emmagatzematge: "base de dades", actualitzacio: "actualització"};
let seleccionada = null;

function nombre(x, d) {
  if (x === null ? true : Number.isNaN(Number(x))) { return ""; }
  return Number(x).toLocaleString("ca-ES", {minimumFractionDigits: d, maximumFractionDigits: d});
}
function prob(p) { return p === null ? "" : (p > 0.95 ? "> 0,95" : nombre(p, 3)); }
function esc(t) {
  return String(t === null ? "" : t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
}
function el(nom, atributs) {
  const e = document.createElementNS(NS, nom);
  for (const k in atributs) { e.setAttribute(k, atributs[k]); }
  return e;
}
function tip(ev, text) {
  const t = document.getElementById("tip");
  t.hidden = false; t.textContent = text;
  t.style.left = (ev.clientX + 12) + "px"; t.style.top = (ev.clientY + 12) + "px";
}
function amaga() { document.getElementById("tip").hidden = true; }
function barra(x, y, w, h, r) {
  r = Math.min(r, w / 2, h);
  const b = y + h;
  return "M" + x + "," + b + " V" + (y + r) + " Q" + x + "," + y + " " + (x + r) + "," + y +
    " H" + (x + w - r) + " Q" + (x + w) + "," + y + " " + (x + w) + "," + (y + r) + " V" + b + " Z";
}

function graficHores(hores, enCurs) {
  const caixa = document.getElementById("grafic-hores");
  caixa.textContent = "";
  const W = 720, H = 220, E = 34, B = 26, T = 10;
  const svg = el("svg", {viewBox: "0 0 " + W + " " + H, width: "100%", role: "img",
    "aria-label": "Alertes per hora"});
  const maxim = Math.max(12, ...hores.map(h => h.alertes));
  const y = v => T + (H - T - B) * (1 - v / maxim);
  for (const v of [0, Math.round(maxim / 2), maxim]) {
    svg.append(el("line", {x1: E, x2: W, y1: y(v), y2: y(v), class: "grid"}));
    const t = el("text", {x: E - 6, y: y(v) + 4, "text-anchor": "end", class: "tick"});
    t.textContent = v; svg.append(t);
  }
  // Sempre 48 posicions: el gràfic s'omple d'esquerra a dreta a mesura que avança el rellotge.
  const n = Math.max(hores.length, 48), pas = (W - E) / n, ample = Math.max(pas - 2, 1);
  hores.forEach((h, i) => {
    const x = E + i * pas + 1, alt = (H - T - B) * h.alertes / maxim;
    if (alt > 0) {
      const obert = enCurs && i === hores.length - 1;
      svg.append(el("path", {d: barra(x, y(h.alertes), ample, alt, 4), fill: "var(--s1)",
        "fill-opacity": obert ? 0.45 : 1}));
    }
    const zona = el("rect", {x: E + i * pas, y: T, width: pas, height: H - T - B,
      fill: "transparent"});
    zona.addEventListener("mousemove", ev => tip(ev, h.hora + ": " + h.alertes + " alertes" +
      (enCurs && i === hores.length - 1 ? " (hora en curs)" : "")));
    zona.addEventListener("mouseleave", amaga);
    svg.append(zona);
    if (i % 6 === 0) {
      const t = el("text", {x: x, y: H - 8, class: "tick"});
      t.textContent = h.hora.slice(8, 13) + "h"; svg.append(t);
    }
  });
  svg.append(el("line", {x1: E, x2: W, y1: y(10), y2: y(10), stroke: "var(--text-secondary)",
    "stroke-dasharray": "4 4", "pointer-events": "none"}));
  svg.append(el("line", {x1: E, x2: W, y1: H - B, y2: H - B, class: "eix"}));
  caixa.append(svg);
  document.getElementById("taula-hores").innerHTML = "<table><tr><th>hora</th><th>alertes</th></tr>" +
    hores.map(h => "<tr><td>" + h.hora + "</td><td class='n'>" + h.alertes + "</td></tr>").join("") +
    "</table>";
}

function graficModels(models) {
  const caixa = document.getElementById("grafic-models");
  caixa.textContent = "";
  const W = 420, fila = 34, H = models.length * fila + 6, E = 150;
  const svg = el("svg", {viewBox: "0 0 " + W + " " + H, width: "100%", role: "img",
    "aria-label": "Alertes per sistema"});
  const maxim = Math.max(1, ...models.map(m => m.alertes));
  models.forEach((m, i) => {
    const y = i * fila + 6, w = (W - E - 60) * m.alertes / maxim;
    const nom = el("text", {x: 0, y: y + 17, class: "etiq"});
    nom.textContent = m.nom; svg.append(nom);
    if (w > 0) {
      const r = Math.min(4, w);
      svg.append(el("path", {fill: "var(--s" + (i + 1) + ")", d: "M" + E + "," + y + " H" +
        (E + w - r) + " Q" + (E + w) + "," + y + " " + (E + w) + "," + (y + r) + " V" +
        (y + 22 - r) + " Q" + (E + w) + "," + (y + 22) + " " + (E + w - r) + "," + (y + 22) +
        " H" + E + " Z"}));
    }
    const v = el("text", {x: E + w + 6, y: y + 16, class: "etiq"});
    v.textContent = nombre(m.alertes, 0); svg.append(v);
  });
  caixa.append(svg);
}

function kpis(e) {
  const l = e.latencia ? e.latencia : {};
  const retard = (e.lot_produit !== null) && (e.lot_processat !== null) ?
    Math.max(0, (Number(e.lot_produit) - Number(e.lot_processat)) / 60) : null;
  const k = [
    ["transaccions analitzades", nombre(e.transaccions, 0)],
    ["alertes de comb_s6_e6", nombre(e.alertes, 0)],
    ["alertes per dia", nombre(e.alertes_dia, 0)],
    ["ús de la capacitat (240 al dia)", nombre(100 * e.us_capacitat, 0) + " %"],
    ["càlcul d'un lot (p95)", nombre(l.lot_p95_ms, 0) + " ms"],
    ["espera mitjana fins a la decisió", nombre(l.espera_mitjana_s, 0) + " s"]];
  if (retard !== null) { k.push(["lots pendents de processar", nombre(retard, 0)]); }
  document.getElementById("kpis").innerHTML = k.map(([t, v]) =>
    "<div class='kpi'><b>" + v + "</b><span>" + t + "</span></div>").join("");
}

function cua(e) {
  const acabat = e.fase === "acabat";
  let h = "<tr><th>hora</th><th>comptes i motiu principal</th><th class='n'>import (USD)</th>" +
    "<th>format</th><th class='n'>probabilitat</th>" +
    (acabat ? "<th>etiqueta</th>" : "") + "</tr>";
  for (const a of e.cua) {
    let etiq = "";
    if (acabat) {
      etiq = a.patro ? "<span class='tag si'>injectat</span>" : (a.etiqueta ?
        "<span class='tag si'>blanqueig</span> <small>" + esc(a.tipologia) + "</small>" :
        "<span class='tag'>lícita</span>");
    }
    h += "<tr class='fila" + (a.id === seleccionada ? " sel" : "") + "' data-id='" + a.id + "'><td class='h'>" +
      esc(String(a.hora).slice(5)) + "</td><td class='comptes'>" + esc(a.origen) + " a " + esc(a.desti) +
      "<small>" + esc(a.motiu) + "</small></td><td class='n'>" +
      nombre(a.import_usd, 2) + "</td><td>" + esc(a.format) + "</td><td class='n'>" +
      prob(a.probabilitat) + "</td>" +
      (acabat ? "<td>" + etiq + "</td>" : "") + "</tr>";
  }
  const t = document.getElementById("cua");
  t.innerHTML = h;
  t.querySelectorAll("tr.fila").forEach(f => f.addEventListener("click", () => {
    seleccionada = Number(f.dataset.id); detall(seleccionada);
    t.querySelectorAll("tr.fila").forEach(g => g.classList.toggle("sel", g === f));
  }));
  if (seleccionada === null && e.cua.length > 0) {
    seleccionada = e.cua[0].id; detall(seleccionada);
    const primera = t.querySelector("tr.fila");
    if (primera) { primera.classList.add("sel"); }
  }
}

async function detall(id) {
  const d = DADES ? DADES.detalls[String(id)] : await (await fetch("/api/alerta?id=" + id)).json();
  const caixa = document.getElementById("detall");
  if (!d) { return; }
  const cond = d.raons.find(r => r.tipus === "condicio");
  const resta = d.raons.filter(r => r.tipus !== "condicio");
  const maxim = Math.max(1e-9, ...resta.map(r => Math.abs(r.contribucio)));
  let h = "<h2>Per què salta l'alerta</h2><p class='nota'>" + esc(d.hora) + ", " + esc(d.origen) +
    " a " + esc(d.desti) + ", " + nombre(d.import_usd, 2) + " USD. Probabilitat calibrada " +
    prob(d.probabilitat) + " (z = " + nombre(d.z_comb, 2) + ").</p>";
  if (cond) {
    const ach = String(cond.descripcio).endsWith("ACH");
    h += "<div class='condicio'><b>" + (ach ? "Condició comuna:" : "Format:") + "</b> " +
      esc(cond.descripcio) + (ach ? ". Gairebé totes les alertes la compleixen (D24 i D25), de " +
      "manera que no distingeix aquesta alerta de les altres." : ".") + "</div>";
  }
  h += "<p class='nota'>Elements que més l'empenyen (vermell, cap a l'alerta; blau, en contra), " +
    "a l'escala de la combinació.</p>";
  for (const r of resta) {
    const w = Math.round(140 * Math.abs(r.contribucio) / maxim);
    const color = r.contribucio >= 0 ? "var(--up)" : "var(--down)";
    const tipus = r.tipus === "aresta" ? "transacció de context (E6)" : "variable (e4_s6)";
    h += "<div class='rao'><div>" + esc(r.descripcio) + "<small>" + tipus + "</small></div>" +
      "<svg width='150' height='14'><rect x='" + (r.contribucio >= 0 ? 0 : 150 - w) +
      "' y='2' width='" + Math.max(w, 1) + "' height='10' rx='2' fill='" + color + "'/></svg>" +
      "<div class='n'>" + (r.contribucio >= 0 ? "+" : "") + nombre(r.contribucio, 2) + "</div></div>";
  }
  if (d.etiqueta !== null) {
    h += "<p class='nota'>Etiqueta retrospectiva: " + (d.patro ? "patró injectat " + esc(d.patro) :
      (d.etiqueta ? "blanqueig (" + esc(d.tipologia) + ")" : "lícita")) + ".</p>";
  }
  caixa.innerHTML = h;
}

function taules(e) {
  document.getElementById("comptes").innerHTML = "<tr><th>compte</th><th class='n'>alertes</th>" +
    "<th class='n'>probabilitat màxima</th><th class='n'>import (USD)</th></tr>" + e.comptes.map(c => "<tr><td>" +
    esc(c.compte) + "</td><td class='n'>" + c.alertes + "</td><td class='n'>" +
    prob(c.probabilitat_maxima) + "</td><td class='n'>" + nombre(c.import_usd, 2) +
    "</td></tr>").join("");
  const l = e.latencia && e.latencia.etapes_ms ? e.latencia.etapes_ms : {};
  document.getElementById("latencia").innerHTML = "<tr><th>etapa</th><th class='n'>p50</th><th class='n'>p95</th></tr>" +
    Object.keys(ETAPES).filter(k => l[k]).map(k => "<tr><td>" + ETAPES[k] + "</td><td class='n'>" +
    nombre(l[k].p50, 1) + "</td><td class='n'>" + nombre(l[k].p95, 1) + "</td></tr>").join("") +
    (e.latencia && e.latencia.lot_p95_ms ? "<tr><td><b>lot sencer</b></td><td class='n'>" +
    nombre(e.latencia.lot_p50_ms, 1) + "</td><td class='n'>" + nombre(e.latencia.lot_p95_ms, 1) +
    "</td></tr>" : "");
}

function retro(e) {
  const caixa = document.getElementById("retro");
  if (e.fase !== "acabat" ? true : !e.avaluacio) { caixa.hidden = true; return; }
  const a = e.avaluacio;
  let h = "<h2>Avaluació retrospectiva (amb etiquetes, només després de la simulació)</h2>" +
    "<table><tr><th>sistema</th><th class='n'>alertes al dia</th><th class='n'>precisió</th>" +
    "<th class='n'>recall</th><th class='n'>capacitat</th><th class='n'>cost relatiu (r = 10)</th>" +
    "<th class='n'>cost relatiu (r = 100)</th></tr>";
  for (const [m, v] of Object.entries(a.models)) {
    h += "<tr><td>" + esc(m) + "</td><td class='n'>" + nombre(v.alertes_dia, 0) + "</td><td class='n'>" +
      nombre(v.precisio, 3) + "</td><td class='n'>" + nombre(v.recall, 3) + "</td><td class='n'>" +
      nombre(100 * v.us_capacitat, 0) + " %</td><td class='n'>" + nombre(v.costos.r10.cost_relatiu, 3) +
      "</td><td class='n'>" + nombre(v.costos.r100.cost_relatiu, 3) + "</td></tr>";
  }
  h += "</table>";
  if (a.injeccio && a.injeccio.per_model) {
    h += "<h2 style='margin-top:14px'>Patrons injectats</h2><p class='nota'>" +
      Object.entries(a.injeccio.per_model).map(([m, v]) => esc(m) + ": " + v.detectats + " de " +
      a.injeccio.patrons + " (" + Object.entries(v.per_format).map(([f, n]) => f + " " + n).join(", ") +
      ")").join("; ") + ".</p>";
  }
  if (e.patrons) {
    h += "<table><tr><th>patró</th><th>tipologia</th><th>format</th><th class='n'>potes</th>" +
      "<th class='n'>alertes e4_s6</th><th class='n'>alertes E6</th><th class='n'>alertes comb</th>" +
      "<th>primera raó de comb_s6_e6</th></tr>" +
      e.patrons.map(p => "<tr><td>" + p.patro + "</td><td>" + esc(p.tipologia) + "</td><td>" +
      esc(p.format) + "</td><td class='n'>" + p.potes + "</td><td class='n'>" + p.alertes_e4 +
      "</td><td class='n'>" + p.alertes_e6 + "</td><td class='n'>" + p.alertes_comb + "</td><td>" +
      esc(p.primera_rao) + "</td></tr>").join("") + "</table>";
  }
  if (a.veredictes) {
    h += "<p class='nota'>" + Object.entries(a.veredictes).map(([k, v]) => esc(k) + ": " + esc(v))
      .join("; ") + ".</p>";
  }
  caixa.innerHTML = h; caixa.hidden = false;
}

function controls(e) {
  const c = document.getElementById("controls");
  if (DADES ? true : (!e.control ? true : e.fase === "acabat")) { c.textContent = ""; return; }
  const v = e.control.velocitat, p = e.control.pausa;
  c.innerHTML = "<button id='pausa'>" + (p ? "Continua" : "Pausa") + "</button> " +
    [1, 10, 60, 600].map(x => "<button data-v='" + x + "' class='" + (x === v ? "actiu" : "") +
    "'>" + x + "×</button>").join(" ") + " <span class='nota'>minuts simulats per minut real</span>";
  c.querySelector("#pausa").onclick = () => ordre({accio: p ? "continua" : "pausa"});
  c.querySelectorAll("button[data-v]").forEach(b => b.onclick = () =>
    ordre({accio: "velocitat", valor: Number(b.dataset.v)}));
}
async function ordre(o) {
  await fetch("/api/control", {method: "POST", body: JSON.stringify(o)});
  refresca();
}

function pinta(e) {
  const f = document.getElementById("fase");
  const pausa = e.control ? e.control.pausa : false;
  f.textContent = pausa ? "En pausa" : (FASES[e.fase] ? FASES[e.fase] : e.fase);
  f.classList.toggle("viu", e.fase === "directe" && !pausa);
  document.getElementById("rellotge").textContent = e.rellotge ? "Hora simulada: " + e.rellotge : "";
  const pr = document.getElementById("progres");
  pr.style.display = e.fase === "escalfant" ? "block" : "none";
  pr.firstElementChild.style.width = Math.round(100 * e.progres) + "%";
  kpis(e); graficHores(e.per_hora, e.fase === "directe"); graficModels(e.models); cua(e); taules(e); retro(e);
  controls(e);
}

async function refresca() {
  try {
    const e = DADES ? DADES.estat : await (await fetch("/api/estat", {cache: "no-store"})).json();
    pinta(e);
  } catch (err) {
    document.getElementById("fase").textContent = "Sense connexió amb la plataforma";
  }
}
refresca();
if (!DADES) { setInterval(refresca, 1000); }
</script>
</body>
</html>
"""
