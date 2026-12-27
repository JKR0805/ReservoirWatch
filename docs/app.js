"use strict";

const DAY = 864e5;
const METHODS = {
  linear: "Straight line",
  M2: "Gauge + weather",
  M4: "Gauge + weather + satellite",
};
const RANGE = "Likely range with satellite data";
const START = { id: 257, length: "90", outage: 5 }; // Pine Flat Dam, a clear example.
const el = (id) => document.getElementById(id);
const css = (name) => `var(--${name})`;
const state = { id: START.id, length: START.length, outage: START.outage, revealed: false };
let index = [], data = null, animate = false, request = 0;

const toTime = (text) => Date.parse(text + "T00:00:00Z");
const format = (options) => {
  const formatter = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...options });
  return (time) => formatter.format(time);
};
const longDate = format({ day: "numeric", month: "long", year: "numeric" });
const shortDate = format({ day: "numeric", month: "short", year: "numeric" });
const month = format({ month: "short" });
const percent = (x) => `${Math.round(Math.abs(x) * 100)}%`;
const metres = (x) => (x < 0.1 ? `${(x * 100).toFixed(1)} cm` : x < 1 ? `${Math.round(x * 100)} cm` : `${x.toFixed(2)} m`);

function make(tag, attributes = {}, parent, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

function html(tag, parent, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  if (parent) parent.append(node);
  return node;
}

function niceStep(span, count) {
  const rough = span / count, power = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 5, 10].map((n) => n * power).find((n) => n >= rough);
}

/** SVG path that breaks at missing values. */
function linePath(points) {
  let path = "", pen = false;
  for (const [x, y] of points) {
    if (y === null) { pen = false; continue; }
    path += `${pen ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    pen = true;
  }
  return path;
}

/** Closed SVG shapes between two lines, one for each run of days without missing values. */
function bandPath(points) {
  const runs = [[]];
  for (const point of points) {
    if (point[1] === null) runs.push([]);
    else runs[runs.length - 1].push(point);
  }
  const place = (x, y) => `${x.toFixed(1)},${y.toFixed(1)}`;
  return runs.filter((run) => run.length > 1).map((run) =>
    `M${[...run.map(([x, low]) => place(x, low)), ...run.reverse().map(([x, , high]) => place(x, high))].join("L")}Z`).join("");
}

/** The outage on screen, its surroundings and every series by day. */
function view() {
  const outage = data.outages[state.length][state.outage];
  const first = toTime(data.first), last = first + (data.level.length - 1) * DAY;
  const start = toTime(outage.start), end = start + (Number(state.length) - 1) * DAY;
  const margin = Math.max(30, Number(state.length) / 3) * DAY;
  const from = Math.max(first, start - margin), to = Math.min(last, end + margin);
  const days = [];
  for (let time = from; time <= to; time += DAY) {
    const inside = time >= start && time <= end, spot = Math.round((time - start) / DAY);
    const row = { time, inside, level: data.level[Math.round((time - first) / DAY)] };
    for (const name of [...Object.keys(METHODS), "low", "high"]) row[name] = inside ? outage[name][spot] : null;
    days.push(row);
  }
  return { outage, start, end, from, to, days };
}

const layout = (width) => ({ width, left: width < 560 ? 62 : 78, right: 12 });
const scaleX = (v, box) => (time) =>
  box.left + ((time - v.from) / (v.to - v.from)) * (box.width - box.left - box.right);

function drawMonths(svg, v, box, y, bottom) {
  const x = scaleX(v, box), date = new Date(v.from);
  let place = Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 1), lastX = -1e3;
  const months = (v.to - v.from) / DAY / 30, room = (box.width - box.left) / months;
  while (place < v.to) {
    const spot = x(place), now = new Date(place);
    make("line", { x1: spot, x2: spot, y1: y, y2: y + 5, stroke: css("axis") }, svg);
    if (spot - lastX > 34 && spot < box.width - 16) {
      const january = now.getUTCMonth() === 0 && room > 70;
      make("text", { x: spot, y: bottom, "text-anchor": "middle" }, svg,
        january ? `${month(place)} ${now.getUTCFullYear()}` : month(place));
      lastX = spot;
    }
    place = Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1);
  }
}

/** The vertical scale, painted like the staff gauges bolted to dams. */
function drawBoard(svg, box, low, high, y, top, bottom) {
  const step = niceStep(high - low, (bottom - top) / 62), part = step / 10;
  const board = make("g", { class: "board" }, svg), wide = 22, x = box.left - wide - 6;
  const clip = make("clipPath", { id: "board-clip" }, svg);
  make("rect", { x, y: top, width: wide, height: bottom - top }, clip);
  const paint = make("g", { "clip-path": "url(#board-clip)", fill: css("gauge") }, board);
  make("rect", { x, y: top, width: wide, height: bottom - top, fill: css("board") }, paint);
  const unit = Math.abs(y(low) - y(low + part));
  for (let n = Math.floor(low / part); n * part < high; n++) {
    const place = ((n % 10) + 10) % 10;
    if (place % 2 === 0) {
      const long = place === 0;
      make("rect", { x, y: y((n + 1) * part), width: long ? wide : wide * 0.55, height: unit }, paint);
    }
  }
  make("rect", { x: x + 0.5, y: top, width: wide - 1, height: bottom - top, fill: "none", stroke: css("gauge") }, board);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  for (let n = Math.ceil(low / step); n * step <= high; n++) {
    const spot = y(n * step);
    make("line", { x1: box.left, x2: box.width - box.right, y1: spot, y2: spot, stroke: css("grid") }, svg);
    if (spot > top + 6) make("text", { x: x - 6, y: spot + 5, "text-anchor": "end" }, board, (n * step).toFixed(digits));
  }
}

function drawLevel(v) {
  const holder = el("level-plot"), box = layout(holder.clientWidth);
  const height = box.width < 560 ? 320 : 400, top = 8, bottom = height - 28;
  const svg = make("svg", { viewBox: `0 0 ${box.width} ${height}`, height, role: "img", tabindex: 0,
    "aria-label": "Water level before, during and after the outage. Use the left and right arrow keys to read values." });
  const all = v.days.flatMap((d) => [d.level, d.linear, d.M2, d.M4, d.low, d.high]).filter((n) => n !== null);
  const least = Math.min(...all), most = Math.max(...all), pad = Math.max((most - least) * 0.08, 0.02);
  const low = least - pad, high = most + pad;
  const x = scaleX(v, box), y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);

  make("rect", { x: x(v.start), y: top, width: x(v.end) - x(v.start), height: bottom - top, fill: css("outage") }, svg);
  drawBoard(svg, box, low, high, y, top, bottom);
  make("line", { x1: box.left, x2: box.width - box.right, y1: bottom, y2: bottom, stroke: css("axis") }, svg);
  drawMonths(svg, v, box, bottom, height - 6);
  const line = (points, color, extra = {}) =>
    make("path", { d: linePath(points), fill: "none", stroke: css(color), "stroke-width": 2,
      "stroke-linejoin": "round", "stroke-linecap": "round", ...extra }, svg);
  const inside = v.days.filter((d) => d.inside);
  make("path", { d: bandPath(inside.map((d) => [x(d.time), d.low === null ? null : y(d.low), d.high === null ? null : y(d.high)])),
    fill: css("M4"), "fill-opacity": 0.2 }, svg);
  for (const name of Object.keys(METHODS)) line(inside.map((d) => [x(d.time), d[name] === null ? null : y(d[name])]), name);
  const level = (keep) => v.days.map((d) => [x(d.time), d.level === null || !keep(d) ? null : y(d.level)]);
  line(level((d) => !d.inside), "ink", { "stroke-width": 2.5 });
  if (state.revealed) {
    const extra = { "stroke-width": 2.5 };
    // The animation needs one unbroken path, so it is skipped where readings are missing.
    if (animate && inside.every((d) => d.level !== null)) Object.assign(extra, { pathLength: 1, class: "draw" });
    line(level((d) => d.time >= v.start - DAY && d.time <= v.end + DAY), "ink", extra);
  }
  holder.replaceChildren(svg);
  return { svg, x, top, bottom, box };
}

function drawArea(v) {
  const holder = el("area-plot"), box = layout(holder.clientWidth), height = 150, top = 8, bottom = height - 28;
  const svg = make("svg", { viewBox: `0 0 ${box.width} ${height}`, height, role: "img",
    "aria-label": "Water area in square kilometres from optical and radar passes" });
  const points = ["optical", "radar"].flatMap((sensor) => data.water[sensor]
    .map(([day, area]) => ({ sensor, time: toTime(day), area })).filter((p) => p.time >= v.from && p.time <= v.to));
  const x = scaleX(v, box);
  make("rect", { x: x(v.start), y: top, width: x(v.end) - x(v.start), height: bottom - top, fill: css("outage") }, svg);
  if (points.length) {
    const areas = points.map((p) => p.area), least = Math.min(...areas), most = Math.max(...areas);
    const pad = Math.max((most - least) * 0.12, most * 0.005);
    const low = least - pad, high = most + pad, step = niceStep(high - low, 2.5);
    const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);
    const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    for (let n = Math.ceil(low / step); n * step <= high; n++) {
      make("line", { x1: box.left, x2: box.width - box.right, y1: y(n * step), y2: y(n * step), stroke: css("grid") }, svg);
      make("text", { x: box.left - 8, y: y(n * step) + 5, "text-anchor": "end" }, svg, `${(n * step).toFixed(digits)} km²`);
    }
    for (const p of points) {
      const mark = { stroke: css("surface"), "stroke-width": 1.5, fill: css(p.sensor) }, a = x(p.time), b = y(p.area);
      if (p.sensor === "optical") make("circle", { cx: a, cy: b, r: 4.5, ...mark }, svg);
      else make("path", { d: `M${a},${b - 5.5}l5.5,5.5l-5.5,5.5l-5.5,-5.5z`, ...mark }, svg);
    }
  } else {
    make("text", { x: x((v.from + v.to) / 2), y: 65, "text-anchor": "middle", class: "note" }, svg, "No usable satellite pass in this period");
  }
  make("line", { x1: box.left, x2: box.width - box.right, y1: bottom, y2: bottom, stroke: css("axis") }, svg);
  drawMonths(svg, v, box, bottom, height - 6);
  holder.replaceChildren(svg);
  return points;
}

function showTip(rows, title, clientX, clientY) {
  const tip = el("tip");
  tip.replaceChildren();
  html("div", tip, title);
  for (const [value, label, color] of rows) {
    const row = html("div", tip);
    if (color) html("i", row).style.background = css(color);
    html("b", row, value);
    html("span", row, label, "quiet");
  }
  tip.hidden = false;
  const size = tip.getBoundingClientRect();
  const left = clientX + 16 + size.width > innerWidth - 8 ? clientX - 16 - size.width : clientX + 16;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, Math.min(clientY - size.height / 2, innerHeight - size.height - 8))}px`;
}
const hideTip = () => { el("tip").hidden = true; };

function addCrosshair(v, chart, passes) {
  const { svg, x, top, bottom, box } = chart;
  const hair = make("line", { y1: top, y2: bottom, stroke: css("quiet"), visibility: "hidden" }, svg);
  let current = Math.floor(v.days.length / 2);
  const point = (spot, clientX, clientY) => {
    current = Math.max(0, Math.min(v.days.length - 1, spot));
    const day = v.days[current], show = (n) => (n === null ? "no reading" : `${n} m`);
    hair.setAttribute("x1", x(day.time)); hair.setAttribute("x2", x(day.time));
    hair.setAttribute("visibility", "visible");
    const rows = [[day.inside && !state.revealed ? "hidden" : show(day.level), "Gauge", "ink"]];
    if (day.inside) for (const [name, label] of Object.entries(METHODS)) if (day[name] !== null) rows.push([show(day[name]), label, name]);
    if (day.low !== null) rows.push([`${day.low} to ${day.high} m`, RANGE, "band"]);
    for (const p of passes) if (p.time === day.time) rows.push([`${p.area} km²`, p.sensor === "radar" ? "Radar water area" : "Optical water area", p.sensor]);
    const place = svg.getBoundingClientRect();
    showTip(rows, longDate(day.time), clientX ?? place.left + (x(day.time) / box.width) * place.width, clientY ?? place.top + 120);
  };
  const leave = () => { hair.setAttribute("visibility", "hidden"); hideTip(); };
  const move = (event) => {
    const place = svg.getBoundingClientRect(), spot = ((event.clientX - place.left) / place.width) * box.width;
    const time = v.from + ((spot - box.left) / (box.width - box.left - box.right)) * (v.to - v.from);
    point(Math.round((time - v.from) / DAY), event.clientX, event.clientY);
  };
  svg.addEventListener("pointermove", move);
  svg.addEventListener("pointerdown", move);
  svg.addEventListener("pointerleave", leave);
  svg.addEventListener("blur", leave);
  svg.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (event.key === "Escape") leave();
    if (step) { event.preventDefault(); point(current + step * (event.shiftKey ? 7 : 1)); }
  });
}

function drawResult(v) {
  const box = el("result");
  box.replaceChildren();
  if (!state.revealed) {
    html("p", box, "Which line do you trust? Reveal the gauge to see how far off each one was.");
    return;
  }
  const { M2, M4 } = v.outage.rmse, change = 1 - M4 / M2;
  const verdict = Math.abs(change) < 0.03
    ? "Satellite data made almost no difference in this outage."
    : change > 0
      ? `Satellite data cut the error by ${percent(change)} in this outage, from ${metres(M2)} to ${metres(M4)}.`
      : `Satellite data made this one worse: the error rose by ${percent(change)}, from ${metres(M2)} to ${metres(M4)}.`;
  const words = html("div", box, undefined, "words");
  html("p", words, verdict);
  const [held, days] = v.outage.inside;
  const inside = held === days ? `all ${days}` : held === 0 ? `none of the ${days}` : `${held} of ${days}`;
  html("p", words, `The gauge stayed inside the likely range on ${inside} days with a reading.`);
  const list = html("dl", box, undefined, "errors"), most = Math.max(...Object.values(v.outage.rmse));
  for (const [name, label] of Object.entries(METHODS)) {
    html("dt", list, label);
    const cell = html("dd", list), track = html("div", cell, undefined, "track"), bar = html("div", track, undefined, "bar");
    bar.style.background = css(name);
    bar.style.width = `${(v.outage.rmse[name] / most) * 68}%`;
    html("span", track, metres(v.outage.rmse[name]));
  }
  const note = html("p", box, "Typical size of the miss on each day (root mean square error).", "quiet");
  note.style.cssText = "grid-column: 1 / -1; font-size: 0.95rem; max-width: none";
}

function drawTable(v) {
  const table = el("values"), head = html("tr", html("thead"));
  for (const label of ["Date", "Gauge, m", ...Object.values(METHODS).map((m) => `${m}, m`), `${RANGE}, m`]) html("th", head, label).scope = "col";
  const body = html("tbody");
  for (const day of v.days.filter((d) => d.inside)) {
    const row = html("tr", body);
    html("td", row, shortDate(day.time));
    html("td", row, state.revealed ? day.level ?? "–" : "hidden");
    for (const name of Object.keys(METHODS)) html("td", row, day[name] ?? "–");
    html("td", row, day.low === null ? "–" : `${day.low} to ${day.high}`);
  }
  table.replaceChildren(head.parentNode, body);
}

function drawLegend() {
  const items = [["ink", state.revealed ? "Gauge" : "Gauge, hidden during the outage"], ...Object.entries(METHODS)];
  el("legend").replaceChildren(...items.map(([color, label]) => {
    const item = html("li"), key = make("svg", { width: 20, height: 4, "aria-hidden": "true" }, item);
    make("rect", { width: 20, height: 4, rx: 2, fill: css(color) }, key);
    item.append(label);
    return item;
  }));
  const range = html("li", el("legend")), key = make("svg", { width: 20, height: 12, "aria-hidden": "true" }, range);
  make("rect", { width: 20, height: 12, rx: 2, fill: css("M4"), "fill-opacity": 0.2 }, key);
  range.append(RANGE);
}

function drawGains() {
  const holder = el("gain-plot"), width = holder.clientWidth, height = 230, left = 48, top = 10, bottom = height - 10;
  const rows = [...index].sort((a, b) => b.gain[state.length] - a.gain[state.length]);
  const gains = rows.map((r) => r.gain[state.length]), step = 0.25;
  const low = Math.floor(Math.min(...gains, 0) / step) * step, high = Math.ceil(Math.max(...gains, 0) / step) * step;
  const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);
  const slot = (width - left) / rows.length, thick = Math.max(2, Math.min(24, slot - 2));
  const svg = make("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": "Error cut by satellite data at each reservoir" });
  const every = high - low > 1.6 ? 0.5 : step;
  for (let n = Math.ceil(low / every); n * every <= high; n++) {
    make("line", { x1: left, x2: width, y1: y(n * every), y2: y(n * every), stroke: css(n ? "axis" : "quiet"), "stroke-opacity": n ? 0.6 : 1 }, svg);
    make("text", { x: left - 8, y: y(n * every) + 4, "text-anchor": "end" }, svg, `${n * every < 0 ? "−" : ""}${percent(n * every)}`);
  }
  const describe = (r) => {
    const gain = r.gain[state.length];
    return Math.abs(gain) < 0.005 ? "no change in error" : `${percent(gain)} ${gain > 0 ? "less" : "more"} error with satellite data`;
  };
  const caption = (r) => { el("gain-name").textContent = `${r.name}, ${r.country}: ${describe(r)}`; };
  const chosen = rows.find((r) => r.id === state.id);
  rows.forEach((r, spot) => {
    const gain = r.gain[state.length], x = left + spot * slot, tall = Math.max(1.5, Math.abs(y(gain) - y(0)));
    const round = Math.min(4, thick / 2, tall), up = gain >= 0, sign = up ? -1 : 1, base = y(0), a = x + (slot - thick) / 2;
    const bar = make("g", { role: "button", tabindex: r === chosen ? 0 : -1, style: "cursor:pointer", "aria-label": `Show ${r.name}: ${describe(r)}`, "aria-pressed": r === chosen }, svg);
    make("rect", { x, y: top, width: slot, height: bottom - top, fill: "transparent" }, bar);
    make("path", { d: `M${a},${base}v${sign * (tall - round)}q0,${sign * round} ${round},${sign * round}h${thick - 2 * round}q${round},0 ${round},${-sign * round}v${-sign * (tall - round)}z`,
      fill: css(r === chosen ? "ink" : "M4") }, bar);
    const choose = () => { select(r.id); el("controls").scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); };
    bar.addEventListener("click", choose);
    bar.addEventListener("pointerenter", () => caption(r));
    bar.addEventListener("focus", () => caption(r));
    bar.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); }
      const next = { ArrowRight: bar.nextElementSibling, ArrowLeft: bar.previousElementSibling }[event.key];
      if (next?.getAttribute("role") === "button") { event.preventDefault(); next.focus(); }
    });
  });
  svg.addEventListener("pointerleave", () => caption(chosen));
  holder.replaceChildren(svg);
  caption(chosen);
  const better = gains.filter((g) => g > 0).length;
  el("all-title").textContent = better > 33 ? "It helps at most reservoirs, not all" : "For short outages, it's a coin toss";
  el("all-note").textContent = `For ${state.length}-day outages, satellite data lowered the error at ${better} of ${rows.length} reservoirs. Each bar is one reservoir, compared with the same model without satellite data. Choose a bar to open it above.`;
}

function draw() {
  if (!data) return;
  const v = view(), info = index.find((r) => r.id === state.id);
  el("chart-title").textContent = info.name;
  const uses = info.purpose === "Other or unknown" ? "" : `, ${info.purpose.toLowerCase()}`;
  el("chart-note").textContent = `${info.country}, ${info.area} km²${uses}. Water level in metres; the gauge is hidden from ${shortDate(v.start)} to ${shortDate(v.end)}.`;
  el("reveal").textContent = state.revealed ? "Hide the gauge" : "Reveal the gauge";
  el("reveal").setAttribute("aria-pressed", state.revealed);
  drawLegend();
  const chart = drawLevel(v);
  addCrosshair(v, chart, drawArea(v));
  drawResult(v);
  drawTable(v);
  animate = false;
}

function fillOutages() {
  const list = data.outages[state.length];
  state.outage = Math.min(state.outage, list.length - 1);
  el("outage").replaceChildren(...list.map((o, n) => new Option(longDate(toTime(o.start)), n, false, n === state.outage)));
}

async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

function fail() {
  el("chart-title").textContent = "The data didn't load";
  el("chart-note").textContent = "Check your connection and reload the page.";
}

async function select(id, outage = 0) {
  const mine = ++request;
  try {
    const loaded = await load(`data/${id}.json`);
    if (mine !== request) return; // A later choice has replaced this one.
    data = loaded;
  } catch { return fail(); }
  Object.assign(state, { id, outage, revealed: false });
  el("reservoir").value = id;
  fillOutages();
  draw();
  drawGains();
}

el("controls").addEventListener("submit", (event) => event.preventDefault());
el("reservoir").addEventListener("change", (event) => select(Number(event.target.value)));
el("outage").addEventListener("change", (event) => { state.outage = Number(event.target.value); state.revealed = false; draw(); });
el("lengths").addEventListener("change", (event) => {
  Object.assign(state, { length: event.target.value, outage: 0, revealed: false });
  if (!data) return;
  fillOutages(); draw(); drawGains();
});
el("reveal").addEventListener("click", () => { state.revealed = !state.revealed; animate = state.revealed; draw(); });
let lastWidth = innerWidth;
addEventListener("resize", () => { if (innerWidth !== lastWidth && data) { lastWidth = innerWidth; hideTip(); draw(); drawGains(); } });
addEventListener("scroll", hideTip, { passive: true });

(async () => {
  try { index = await load("data/index.json"); } catch { return fail(); }
  for (const country of [...new Set(index.map((r) => r.country))].sort()) {
    const group = document.createElement("optgroup");
    group.label = country;
    group.append(...index.filter((r) => r.country === country).map((r) => new Option(r.name, r.id)));
    el("reservoir").append(group);
  }
  document.querySelector(`#lengths [value="${state.length}"]`).checked = true;
  select(START.id, START.outage);
})();
