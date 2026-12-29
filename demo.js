const RESTART_SECONDS = 4;
const TRAIL_SECONDS = 1.2;
const RASTER_SECONDS = 6;

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const colors = { real: css("--real"), decoded: css("--decoded"), line: css("--line") };

const { bin, days } = window.DEMO ?? { bin: 1, days: [] };
const restartEvery = Math.round(RESTART_SECONDS / bin);

let day = days[0];
let time = 0;
let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let last = null;

function decodedPath(day, name) {
  const path = [];
  day.real.forEach((real, i) => {
    if (i % restartEvery === 0) {
      path.push(real);
    } else {
      const [vx, vy] = day[name].velocity[i];
      const [x, y] = path[i - 1];
      path.push([x + vx * bin, y + vy * bin]);
    }
  });
  return path;
}

for (const d of days) {
  d.paths = { frozen: decodedPath(d, "frozen"), averages: decodedPath(d, "averages") };
}

const all = days.flatMap((d) => d.real);
const range = (axis) => all.reduce(
  ([lo, hi], p) => [Math.min(lo, p[axis]), Math.max(hi, p[axis])], [Infinity, -Infinity]);
const [x0, x1] = range(0);
const [y0, y1] = range(1);
const span = Math.max(x1 - x0, y1 - y0) * 1.35;

function fit(canvas) {
  const ratio = devicePixelRatio || 1;
  const { clientWidth: w, clientHeight: h } = canvas;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function at(path, t, first = 0) {
  const i = Math.max(Math.floor(t), first);
  const j = Math.min(i + 1, path.length - 1);
  const f = Math.max(t - i, 0);
  return [path[i][0] + (path[j][0] - path[i][0]) * f, path[i][1] + (path[j][1] - path[i][1]) * f];
}

function drawCursor(view, path, t, first, color) {
  const { ctx, w, h } = view;
  const scale = Math.min(w, h) / span;
  const place = ([x, y]) => [
    Math.min(Math.max(w / 2 + (x - (x0 + x1) / 2) * scale, 8), w - 8),
    Math.min(Math.max(h / 2 - (y - (y0 + y1) / 2) * scale, 8), h - 8),
  ];
  const start = Math.max(t - TRAIL_SECONDS / bin, first);
  const steps = 40;
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = "butt";
  for (let s = 0; s < steps; s++) {
    ctx.globalAlpha = 0.6 * (s + 1) / steps;
    ctx.beginPath();
    ctx.moveTo(...place(at(path, start + (t - start) * s / steps, first)));
    ctx.lineTo(...place(at(path, start + (t - start) * (s + 1) / steps, first)));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.beginPath();
  ctx.arc(...place(at(path, t, first)), 9, 0, 2 * Math.PI);
  ctx.fill();
}

function drawRaster(t) {
  const { ctx, w, h } = fit($("raster"));
  const columns = Math.round(RASTER_SECONDS / bin);
  const rows = day.spikes[0].length;
  const now = Math.floor(t);
  ctx.fillStyle = colors.real;
  for (let c = 0; c < columns; c++) {
    const line = day.spikes[now - c];
    if (!line) break;
    for (let r = 0; r < rows; r++) {
      const count = parseInt(line[r], 36);
      if (!count) continue;
      ctx.globalAlpha = Math.min(count / 6, 1);
      ctx.fillRect(w - (c + 1) * w / columns, r * h / rows, w / columns, h / rows);
    }
  }
  ctx.globalAlpha = 1;
}

function draw() {
  const name = $("averages").checked ? "averages" : "frozen";
  const end = day.real.length - 1;
  const t = Math.min(time / bin, end);
  const segment = Math.floor(t / restartEvery) * restartEvery;
  const lastInSegment = Math.min(segment + restartEvery - 1, end);
  const td = Math.min(t, lastInSegment);

  const view = fit($("arena"));
  drawCursor(view, day.real, t, 0, colors.real);
  drawCursor(view, day.paths[name], td, segment, colors.decoded);
  drawRaster(t);

  const [ax, ay] = at(day.real, t);
  const [bx, by] = at(day.paths[name], td, segment);
  $("distance").textContent = `${Math.round(Math.hypot(ax - bx, ay - by))} mm`;
  $("score").textContent = day[name].score.toFixed(2);
  $("clock").textContent = `${Math.floor(time)} / ${Math.floor(end * bin)} s`;
  $("play").textContent = playing ? "Pause" : "Play";
}

function tick(now) {
  if (playing && last !== null) {
    time += Math.min((now - last) / 1000, 0.1);
    if (time >= (day.real.length - 1) * bin) time = 0;
  }
  last = now;
  draw();
  requestAnimationFrame(tick);
}

function label(gap) {
  if (gap === 0) return "Day of";
  return gap === 1 ? "1 day later" : `${gap} days later`;
}

if (days.length) {
  days.forEach((d, i) => {
    const row = document.createElement("label");
    row.className = "day";
    const input = Object.assign(document.createElement("input"),
      { type: "radio", name: "day", checked: i === 0 });
    input.addEventListener("change", () => { day = d; time = 0; });
    const date = document.createElement("time");
    date.dateTime = d.date;
    date.textContent = new Date(`${d.date}T12:00`).toLocaleDateString("en-US",
      { month: "short", day: "numeric", year: "numeric" });
    const text = document.createElement("span");
    text.textContent = label(d.gap);
    row.append(input, text, date);
    $("days").append(row);
  });
  $("reset").textContent = RESTART_SECONDS;
  $("play").addEventListener("click", () => { playing = !playing; });
  $("restart").addEventListener("click", () => { time = 0; });
  requestAnimationFrame(tick);
} else {
  document.querySelector(".stage").textContent = "No data yet. Run export_demo.py first.";
}