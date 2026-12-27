const $ = (s) => document.getElementById(s),
  D = JSON.parse($("data").textContent),
  F = D.frames,
  G = D.gpu,
  N = F.length,
  peak = G.reduce((v, r) => Math.max(v, r[1]), 0),
  total = G[G.length - 1][0],
  lim = Math.ceil(peak / 500) * 500;
const panda = D.profile === "panda_handover_1";
const { captured, live, mode } = D.origins;
if (captured.length || mode !== "serial") {
  $("captureInfo").textContent = tr("Kit 视口 · 在线相机 ") + captured.length;
  $("viewsTitle").textContent = tr("训练图像");
  $("viewsInfo").textContent = tr("在线 ") + live.length + tr(" · 补图 ") + (3 - live.length);
  for (const name of ["high", "left", "right"]) {
    const label = $(name).nextElementSibling;
    label.textContent += live.includes(name) ? tr(" · 在线") : tr(" · 补图");
  }
}
const phases = new Map();
for (const f of F) {
  const key = f.phase ?? 0;
  if (!phases.has(key)) {
    phases.set(key, { start: f.id, grasp: -1, handover: -1, release: -1 });
    if (panda) {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = key + 1 + " · " + (f.part ? tr("青色工件") : tr("橙色工件"));
      $("phase").append(option);
    }
  }
  const p = phases.get(key),
    e = f.touch ?? f.events;
  const offset = (f.giver ?? 0) * 2;
  if (p.grasp < 0 && e[offset] && e[offset + 1]) p.grasp = f.id;
  if (panda && p.handover < 0 && !e[4] && f.height > 110 && e.slice(0, 4).every(Boolean)) p.handover = f.id;
  if (p.grasp >= 0 && p.release < 0 && !e.slice(0, -1).some(Boolean) && e.at(-1)) p.release = f.id;
  p.end = f.id;
}
if (panda) {
  for (const key of ["phase", "handover", "pandaNote"]) $(key).hidden = false;
  $("heightLabel").textContent = tr("工件高度");
  $("phase").onchange = () => {
    const p = phases.get(Number($("phase").value));
    seek(Math.min(p.end, p.start + i - phases.get(F[i].phase).start));
  };
}
const focus = phases.values().next().value.handover;
let i = Math.min(N - 1, Number(fragment?.[2] ?? (focus >= 0 ? focus : Math.floor(N * 0.47)))),
  timer = null;
languageState = () => i;
$("slider").max = N - 1;
$("sha").textContent = D.sha;
$("ver").textContent = D.render;
$("summary").textContent =
  N + tr(" 个采样点 · ") + D.decoded + (live.length ? tr(" 张训练图像") : tr(" 张离线图像"));
$("peak").textContent = tr("峰值 ") + Math.round(peak) + " MiB";
const frames = Array.from(document.querySelectorAll("figure"));
const currentTitle = panda ? tr("双臂交接") : tr("方块转移");
document.title = currentTitle + " · Sim2Hand";
$("task").textContent = currentTitle;
$("pass").classList.toggle("miss", !D.passed);
$("outcome").textContent = tr(D.passed ? "转移通过" : "未通过转移判定");
$("grips").hidden = !panda;
const clock = (s) => {
  const t = Math.round(s * 100),
    digits = (n) => String(n).padStart(2, "0");
  return digits(Math.floor(t / 6000)) + ":" + digits(Math.floor(t / 100) % 60) + "." + digits(t % 100);
};
$("duration").textContent = "/ " + clock(F.at(-1).sim);
const fraction = (index) => (100 * index) / Math.max(N - 1, 1) + "%";
const partColor = (f) => (f.part ? "var(--cyan)" : "var(--amber)");
const jpeg = (s) => "data:image/jpeg;base64," + s;
let camera = 0,
  layout = "focus",
  oldLayout = "focus",
  looping = false;
function layoutView(mode) {
  if (mode === "solo") {
    if (layout === mode) mode = oldLayout;
    else oldLayout = layout;
  }
  layout = mode;
  $("visual").dataset.view = mode;
  for (const key of ["focus", "grid", "solo"]) $(key).setAttribute("aria-pressed", key === mode);
}
function promote(n) {
  camera = n;
  frames.forEach((el, k) => el.setAttribute("aria-pressed", k === camera));
  paintStrip();
}
for (const [j, el] of frames.entries()) {
  const img = el.querySelector("img");
  img.onload = () => {
    const origin = j === 0 ? tr("采集视口") : live.includes(img.id) ? tr("在线采集") : tr("离线渲染");
    el.querySelector(".src").textContent =
      origin + "   ·   " + img.naturalWidth + " × " + img.naturalHeight;
    img.onload = null;
  };
  el.onclick = () => {
    if (j === camera) layoutView("solo");
    else promote(j);
  };
  el.onkeydown = (e) => {
    if (["Enter", " "].includes(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      el.click();
    }
  };
}
for (const key of ["focus", "grid", "solo"]) $(key).onclick = () => layoutView(key);
$("togglePanel").onclick = () => {
  const wide = $("deck").classList.toggle("wide");
  $("togglePanel").setAttribute("aria-pressed", !wide);
  $("inspector").hidden = wide;
};

function chart(id, rows, maxX, lower, upper, color, timeUnit) {
  const svg = $(id),
    width = svg.clientWidth,
    height = svg.clientHeight;
  if (!width || !height) return () => {};
  const margin = timeUnit ? 17 : 5;
  const x = (t) => 4 + (t / Math.max(maxX, 0.001)) * (width - 8);
  const y = (v) => 5 + (1 - (v - lower) / Math.max(upper - lower, 0.001)) * (height - margin - 5);
  const line = rows.map((r) => x(r[0]).toFixed(1) + "," + y(r[1]).toFixed(1)).join(" ");
  const floor = height - margin;
  const guides = [5, (5 + floor) / 2, floor]
    .map((v) => '<path stroke="#343842" stroke-dasharray="3 3" d="M3 ' + v + " H" + (width - 3) + '"/>')
    .join("");
  const labels = timeUnit
    ? '<g fill="#9da5b2" font-family="var(--mono)" font-size="10"><text y="' +
      (height - 1) +
      '" x="2">0 s</text><text y="' +
      (height - 1) +
      '" x="' +
      (width - 2) +
      '" text-anchor="end">' +
      maxX.toFixed(1) +
      " s</text></g>"
    : "";
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  svg.innerHTML =
    '<defs><linearGradient id="' +
    id +
    'Fill" x1="0" x2="0" y1="0" y2="1"><stop stop-color="' +
    color +
    '" stop-opacity=".21"/><stop offset="1" stop-color="' +
    color +
    '" stop-opacity=".02"/></linearGradient></defs>' +
    guides +
    labels +
    '<polygon points="4,' +
    floor +
    " " +
    line +
    " " +
    (width - 4) +
    "," +
    floor +
    '" fill="url(#' +
    id +
    'Fill)"/>' +
    '<polyline points="' +
    line +
    '" stroke="' +
    color +
    '" stroke-width="1.65" fill="none" stroke-linejoin="round"/>' +
    '<line y1="1" y2="' +
    floor +
    '" stroke="#b3bdcc" stroke-dasharray="2 2"/><circle r="4" stroke="#161820" stroke-width="1.5" fill="' +
    color +
    '"/>';
  const cursor = svg.querySelector("line"),
    dot = svg.querySelector("circle");
  return (k) => {
    const row = rows[k];
    cursor.setAttribute("x1", x(row[0]));
    cursor.setAttribute("x2", x(row[0]));
    dot.setAttribute("cx", x(row[0]));
    dot.setAttribute("cy", y(row[1]));
  };
}
let pointMemory = () => {},
  pointHeight = () => {};
const heights = F.map((f, k) => [k, f.height]);
function graphs() {
  pointMemory = chart("graph", G, total, 0, lim, "#87adff", true);
  pointHeight = chart(
    "motion",
    heights,
    N - 1,
    Math.min(0, ...heights.map((r) => r[1])),
    Math.max(1, ...heights.map((r) => r[1])),
    "#52cbbd",
    false,
  );
  pointMemory(F[i].near);
  pointHeight(i);
}

// Use the recorded images at evenly spaced sample indices. Never interpolate poses.
let generation = 0;
async function paintStrip() {
  const epoch = ++generation,
    selected = camera;
  const strip = $("strip"),
    w = strip.clientWidth,
    h = strip.clientHeight;
  if (!w || !h) return;
  const count = Math.min(N, Math.max(1, Math.round((w / h) * 0.75)));
  const dpr = Math.min(devicePixelRatio, 2);
  const draft = document.createElement("canvas");
  draft.width = Math.round(w * dpr);
  draft.height = Math.round(h * dpr);
  const ctx = draft.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.imageSmoothingQuality = "high";
  ctx.fillStyle = "#0e1015";
  ctx.fillRect(0, 0, w, h);
  for (let j = 0; j < count; j++) {
    const index = Math.round((j * (N - 1)) / Math.max(1, count - 1));
    const img = new Image();
    img.src = jpeg(F[index].images[selected]);
    await img.decode();
    if (epoch !== generation) return;
    const left = Math.round((w * j) / count),
      width = Math.round((w * (j + 1)) / count) - left;
    const height = Math.min(h, ((width - 1) * img.naturalHeight) / img.naturalWidth);
    const tw = (height * img.naturalWidth) / img.naturalHeight;
    ctx.drawImage(img, left + (width - tw) / 2, (h - height) / 2, tw, height);
  }
  strip.width = draft.width;
  strip.height = draft.height;
  strip.getContext("2d").drawImage(draft, 0, 0);
}
function ruler() {
  const c = Math.min(N - 1, Math.max(1, Math.floor($("track").clientWidth / 100)));
  $("scale").replaceChildren();
  $("scale").style.setProperty("--minor", 100 / Math.max(1, c * 5) + "%");
  for (let j = 0; j <= c; j++) {
    const k = Math.round(((N - 1) * j) / Math.max(c, 1));
    const label = document.createElement("span");
    label.style.left = fraction(k);
    label.textContent = F[k].sim.toFixed(2) + " s";
    $("scale").append(label);
  }
  paintStrip();
}
for (const phase of phases.values()) {
  for (const event of ["grasp", "handover", "release"]) {
    const k = phase[event];
    if (k < 0) continue;
    const mark = document.createElement("i");
    if (event === "handover") mark.className = "exchange";
    mark.style.left = fraction(k);
    mark.style.background = partColor(F[k]);
    $("marks").append(mark);
  }
}
$("slider").onpointermove = (e) => {
  const rect = $("track").getBoundingClientRect();
  const loc = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
  const index = Math.round((loc / rect.width) * (N - 1));
  $("hover").style.left = Math.min(rect.width - 56, Math.max(56, loc)) + "px";
  $("hover").textContent = "#" + index + " · " + F[index].sim.toFixed(2) + " s";
  $("hover").hidden = false;
};
$("slider").onpointerleave = () => {
  $("hover").hidden = true;
};
function updateReadouts(f, r, p, e) {
  document.body.style.setProperty("--part", partColor(f));
  $("material").textContent = !panda ? tr("方块") : tr(f.part ? "青色工件" : "橙色工件");
  $("track").style.setProperty("--x", fraction(i));
  $("timecode").textContent = clock(f.sim);
  $("elapsed").textContent = tr("墙钟 ") + r[0].toFixed(2) + " s";
  $("slider").setAttribute("aria-valuetext", "#" + i + " · " + clock(f.sim));
  document.querySelectorAll(".finger").forEach((el, j) => el.classList.toggle("touching", !!e[j]));
  for (const key of ["grasp", "handover", "release"]) $(key).classList.toggle("current", p[key] === i);
  pointMemory(f.near);
  pointHeight(i);
}
function show(n) {
  i = Math.min(Math.max(n, 0), N - 1);
  const f = F[i],
    r = G[f.near];
  $("slider").value = i;
  ["preview", "high", "left", "right"].forEach(
    (key, j) => ($(key).src = "data:image/jpeg;base64," + f.images[j]),
  );
  const e = f.touch ?? f.events,
    p = phases.get(f.phase ?? 0);
  for (const key of ["grasp", "handover", "release"]) {
    $(key).disabled = p[key] < 0;
    $(key).onclick = () => seek(p[key]);
  }
  let t = e[0] && e[1] ? tr("双指") : e[0] || e[1] ? tr("单指") : e[2] ? tr("桌面") : tr("无");
  if (panda) {
    $("phase").value = f.phase;
    $("phase").classList.toggle("amber", f.part === 0);
    const left = e[0] && e[1],
      right = e[2] && e[3];
    t =
      left && right
        ? tr("双臂共持")
        : left
          ? tr("左臂夹持")
          : right
            ? tr("右臂夹持")
            : e.slice(0, 4).some(Boolean)
              ? tr("指尖接触")
              : e[4]
                ? tr("桌面")
                : tr("无");
  }
  for (const [k, v] of Object.entries({
    id: i,
    control: f.control,
    tick: f.tick,
    sim: f.sim.toFixed(2) + " s",
    z: f.height.toFixed(1) + " mm",
    contact: t,
    now: r[1].toFixed(1) + " MiB",
    at: tr("墙钟 ") + r[0].toFixed(2) + tr(" s · 最近读数相差 ") + f.gap_ms + " ms",
  }))
    $(k).textContent = v;
  updateReadouts(f, r, p, e);
}
function playing(active) {
  const name = tr(active ? "暂停" : "播放");
  $("play").title = name;
  $("play").setAttribute("aria-label", name);
  $("play").firstElementChild.hidden = active;
  $("play").lastElementChild.hidden = !active;
}
function pause() {
  clearTimeout(timer);
  timer = null;
  playing(false);
}
function schedule(deadline = performance.now()) {
  if ((i === N - 1 && !looping) || N <= 1) return pause();
  const next = (i + 1) % N;
  const interval = next ? F[next].sim - F[i].sim : F[1].sim - F[0].sim;
  const due = deadline + (Math.max(0.01, interval) * 1000) / Number($("speed").value);
  timer = setTimeout(
    () => {
      show(next);
      schedule(Math.max(due, performance.now() - 100));
    },
    Math.max(0, due - performance.now()),
  );
}
function toggle() {
  if (timer !== null) return pause();
  if (i === N - 1) show(0);
  playing(true);
  schedule();
}
function seek(j) {
  pause();
  show(j);
}
$("play").onclick = toggle;
$("loop").onclick = () => {
  looping = !looping;
  $("loop").setAttribute("aria-pressed", looping);
};
$("slider").oninput = (e) => seek(+e.target.value);
$("back").onclick = () => seek(i - 1);
$("forward").onclick = () => seek(i + 1);
$("speed").onchange = () => {
  if (timer !== null) {
    clearTimeout(timer);
    schedule();
  }
};
for (let [key, title] of [
  ["Space", "播放或暂停"],
  ["← →", "逐帧"],
  ["1 – 4", "切换视角"],
  ["G", "四宫格"],
  ["F", "单视角"],
  ["L", "循环"],
  ["Home / End", "首帧与尾帧"],
]) {
  let row = document.createElement("div"),
    label = document.createElement("span"),
    kbd = document.createElement("kbd");
  label.textContent = tr(title);
  kbd.textContent = key;
  row.className = "row";
  row.append(label, kbd);
  $("keyList").append(row);
}
function help(keys) {
  pause();
  $("helpTitle").textContent = tr(keys ? "快捷键" : "数据来源和播放说明");
  $("keyList").hidden = !keys;
  $("details").hidden = keys;
  $("help").showModal();
}
$("about").onclick = () => help(false);
$("keys").onclick = () => help(true);
$("dismiss").onclick = () => $("help").close();
document.addEventListener("keydown", (e) => {
  if (
    $("help").open ||
    e.altKey ||
    e.metaKey ||
    e.ctrlKey ||
    ["SELECT", "INPUT"].includes(e.target.tagName)
  )
    return;
  if (e.key === "ArrowLeft") seek(i - 1);
  else if (e.key === "ArrowRight") seek(i + 1);
  else if (e.key === "Home") seek(0);
  else if (e.key === "End") seek(N - 1);
  else if (e.code === "Space" && e.target.tagName !== "BUTTON") toggle();
  else if (/^[1-4]$/.test(e.key)) promote(Number(e.key) - 1);
  else if (e.code === "KeyF") layoutView("solo");
  else if (e.code === "KeyL") $("loop").click();
  else if (e.code === "KeyG") layoutView(layout === "grid" ? "focus" : "grid");
  else if (e.key === "?") help(true);
  else return;
  e.preventDefault();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
new ResizeObserver(graphs).observe($("inspector"));
new ResizeObserver(ruler).observe($("track"));
show(i);
// A sandboxed, file-based gallery has an opaque origin. Only announce readiness.
if (window.parent !== window) window.parent.postMessage("sim2hand.player.ready", "*");
