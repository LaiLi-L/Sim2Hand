"use strict";
const studioEvents = new AbortController();
const $ = (id) => document.getElementById(id),
  all = (query) => [...document.querySelectorAll(query)];
const text = (id, t) => ($(id).textContent = t),
  visible = (id, yes) => $(id).toggleAttribute("hidden", !yes);
const names = { high: tr("俯视"), left: tr("左侧"), right: tr("右侧") },
  schema = "s2h.recipe.v1";
const cameraGuide = tr("仅作训练的画面可稍后补图。策略、操作员或任务判定要用的画面必须实时。");
const trainingOnly = uses => uses.every(use => ["training", "offline"].includes(use));
const finishMode = () => ({compact:"reuse",batch:"parallel"})[$("preset").value];
const backends = {
  host: ["ISAAC SIM", tr("由你的脚本控制仿真、相机和采样频率。工作台只指定输出目录。"), 0, 0],
  cpu: ["CPU", tr("无需 GPU。先用合成轨迹体验采集、错位检测与报告。"), 180, 20],
  isaac: ["ISAAC SIM", tr("双 Panda 依次交接两个工件。需安装 Isaac Sim 和 Franka 模型。"), 1200, 5],
  mujoco: ["MUJOCO",tr("运行内置任务，或用 --model 绑定自己的 MJCF。"),80,20],
  robosuite: ["ROBOSUITE", tr("使用 robosuite 1.5.1 录制双 Panda 的状态与指令。"), 120, 20],
};
const operations = {
  collect: [tr("采集示范"), tr("选择示例和采样方式，先录下可复核的机器人状态与控制命令。"), tr("开始采集")],
  render: [
    tr("相机渲染"),
    tr("从已完成的状态轨迹逐路生成图像。已验证的相机结果可以复用。"),
    tr("开始渲染"),
  ],
  inspect: [
    tr("检查数据"),
    tr("在 CPU 上核对采样、动作和图像，生成可脱机查看的检查报告。"),
    tr("生成报告"),
  ],
  doctor: [tr("显存诊断"), tr("先检查可用设备，再按需要实测各阶段的显存占用。"), tr("检查环境")],
};
let op = "collect",
  backend = "cpu",
  tab = "cli",
  items = [],
  binding = null,
  root = "",
  prepared = null,
  revision = 0,
  active = false,
  timer = 0,
  refreshTimer = 0;
const mk = (tag, parent, value, cls) => {
  let e = document.createElement(tag);
  if (value != null) e.textContent = value;
  if (cls) e.className = cls;
  parent.append(e);
  return e;
};
async function api(path, body = {}) {
  const lifetime = studioEvents.signal;
  if (lifetime.aborted) throw new DOMException("Studio closed", "AbortError");
  const res = await fetch("/api/" + path, {
    method: "POST",
    credentials: "omit",
    signal: path === "status" ? AbortSignal.timeout?.(8000) : lifetime,
    headers: { "Content-Type": "application/json", "X-S2H-Key": "__S2H_TOKEN__" },
    body: JSON.stringify(body),
  });
  const d = await res.json();
  if (lifetime.aborted) throw new DOMException("Studio closed", "AbortError");
  if (!res.ok) throw Error(tr(d.error) || tr("本地操作没有完成"));
  return d;
}
function issue(reason) {
  if (studioEvents.signal.aborted) return;
  text("homeError",reason||"");
  visible("homeError",!$("home").hidden && !!reason);
  text("error", reason || "");
  visible("error", !!reason);
}
function buttons(query, key, value) {
  for (let b of all(query)) {
    let on = b.dataset[key] === value;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
  }
}
function cleanName(prefix) {
  const used = new Set(items.map((entry) => entry.name.split("/")[0].toLowerCase()));
  const chars = [...prefix.replaceAll("/", "-")];
  for (let j = 1; ; j++) {
    const suffix = j === 1 ? "" : "-" + String(j).padStart(2, "0");
    const v = chars.slice(0, 80 - suffix.length).join("").replace(/[ .]+$/, "") + suffix;
    if (!used.has(v.toLowerCase())) return v;
  }
}
const sceneNames = { panda: "panda-handover", desk: "desk", bench: "bench" };
function sceneSteps() {
  return $("variant").value === "panda" ? backends.isaac[2] : 420;
}
function defaultOutput() {
  if (op === "inspect" || op === "check") return;
  if (isTool()) { $("out").value=cleanName(toolName());return; }
  let base =
    op === "render"
      ? [...($("source").value || "desk")].slice(0, 76).join("") + "-rgb"
      : op === "doctor"
        ? "probe"
        : { cpu: "first-demo", isaac: sceneNames[$("variant").value], robosuite: "panda", host: "my-task" }[backend];
  $("out").value = cleanName(base);
}
function renderSources(value) {
  const s = $("source");
  s.replaceChildren();
  for (const file of items.filter((x) => (op === "render" ? canDraw(x) : dataItem(x)))) {
    let e = mk("option", s, file.name + " · " + file.kind.toUpperCase());
    e.value = file.name;
  }
  if (value && [...s.options].some((x) => x.value === value)) s.value = value;
  if (!s.options.length) {
    let e = mk("option", s, op === "render" ? tr("请先录制带相机的轨迹") : tr("工作区还没有数据"));
    e.value = "";
  }
  text(
    "sourceHint",
    op === "render"
      ? tr("选择 MuJoCo 或 Isaac Sim 录制，渲染结果会单独保存。")
      : tr("只读检查当前工作区中的 HDF5 文件、轨迹包和补图结果。"),
  );
}
function renderViews() {
  return items.find((x) => x.name === $("source").value)?.cameras || [];
}
let changedViews = new Map();
function cameraLabels(sizes={}) {
  for (const c of renderViews()) {
    const elem = $("desc-" + c.id);
    if (!elem) continue;
    const view = { ...c, ...changedViews.get(c.id) };
    elem.textContent = [Object.hasOwn(names, c.id) ? c.id : "", (Object.hasOwn(sizes,c.id)?sizes[c.id]:view.resolution).join(" × "), view.parent]
      .filter(Boolean).join(" · ");
    elem.classList.toggle("edited", changedViews.has(c.id));
  }
}
function selectLens() {
  const camera = renderViews().find(c => c.id === $("lens").value);
  if (!camera) return;
  const view = {...camera, ...changedViews.get(camera.id)};
  $("viewSelect").value = camera.id;
  $("mount").value = view.parent;
  $("lensWidth").value = view.resolution[0];
  $("lensHeight").value = view.resolution[1];
  $("focal").value = view.fx_px;
  const coords = (vec) => vec.map(n => Number.isFinite(n) ? Number(n.toPrecision(8)) : "").join(", ");
  $("eye").value = coords(view.offset);
  $("aim").value = coords(view.look_at);
  $("viewUp").value = view.up ? coords(view.up) : "";
  [$("clipNear").value, $("clipFar").value] = view.clip_m ?? [0.005, 10];
  $("resetLens").disabled = !changedViews.has(camera.id);
  cameraLabels();
}
function changeLens(field) {
  const id = $("lens").value;
  const original = renderViews().find(c => c.id === id);
  if (!original) return;
  const vector = (key) => $(key).value.trim().split(/[,，\s]+/).map(Number);
  const view = {...changedViews.get(id)};
  if (field === "lensWidth" || field === "lensHeight" || field === "scale")
    view.resolution = [$("lensWidth").valueAsNumber, $("lensHeight").valueAsNumber];
  if (field === "mount") view.parent = $("mount").value;
  if (field === "focal" || field === "scale") view.fx_px = $("focal").valueAsNumber;
  if (field === "eye") view.offset = vector("eye");
  if (field === "aim") view.look_at = vector("aim");
  if (field === "viewUp") {
    if ($("viewUp").value.trim()) view.up = vector("viewUp");
    else delete view.up;
  }
  if (field === "clipNear" || field === "clipFar") {
    view.clip_m = [$("clipNear").valueAsNumber, $("clipFar").valueAsNumber];
    if (!original.clip_m && view.clip_m[0] === 0.005 && view.clip_m[1] === 10)
      delete view.clip_m;
  }
  for (const k of Object.keys(view)) if (JSON.stringify(view[k]) === JSON.stringify(original[k])) delete view[k];
  if (Object.keys(view).length) changedViews.set(id, view);
  else changedViews.delete(id);
  $("resetLens").disabled = !changedViews.has(id);
  cameraLabels();
}
for (const btn of all("[data-scale]")) btn.onclick = () => {
  const original = renderViews().find(c => c.id === $("lens").value);
  const [w, h] = original.resolution.map(n => Math.round(n * Number(btn.dataset.scale)));
  const fx = $("focal").valueAsNumber * w / $("lensWidth").valueAsNumber;
  $("focal").value = Number.isFinite(fx) ? fx : original.fx_px * w / original.resolution[0];
  $("lensWidth").value = w;
  $("lensHeight").value = h;
  changeLens("scale");
  schedule();
};
$("viewSelect").oninput = () => {
  $("lens").value = $("viewSelect").value;
  selectLens();
  schedule();
};
$("resetLens").onclick = () => {
  changedViews.delete($("lens").value);
  selectLens();
  schedule();
};
function cameraSettings() {
  const parent = $("cameras");
  parent.replaceChildren();
  $("camHint").classList.remove("warn");
  changedViews.clear();
  $("lens").replaceChildren();
  $("viewSelect").replaceChildren();
  $("mount").replaceChildren();
  visible("optics", op === "render" && renderViews().length > 0);
  visible("renderResolution",op==="render");
  if (op === "render") {
    $("renderWidth").value="";
    $("serial").checked=true;
    const activeItem = items.find(x => x.name === $("source").value);
    for (const mount of ["world", ...(activeItem?.mounts || [])])
      mk("option", $("mount"), mount).value = mount;
    for (const cam of renderViews()) {
      mk("option", $("lens"), cam.id).value = cam.id;
      mk("option", $("viewSelect"), cam.id).value = cam.id;
    }
    selectLens();
  }
  const views = op === "render" ? renderViews() : Object.keys(names).map(id => ({id}));
  for (const {id: name, parent: mount, resolution} of views) {
    const label = Object.hasOwn(names, name) ? names[name] : name;
    const row = mk("div", parent, null, "camera"),
      l = mk("div", row, null, "camName");
    mk("span", l, label);
    const key = label.toLowerCase() === name.toLowerCase() ? "" : name;
    mk("small", l, resolution ? [key, resolution.join(" × "), mount].filter(Boolean).join(" · ") : key).id = "desc-" + name;
    if (op === "render") {
      const choice = mk("label", row),
        e = mk("input", choice);
      e.type = "checkbox";
      e.checked = true;
      e.value = name;
      e.id = "cam-" + name;
      e.setAttribute("aria-label", tr("生成图像") + " · " + name);
      choice.append(tr(" 生成图像"));
    } else {
      const e = mk("select", row);
      e.id = "cam-" + name;
      e.setAttribute("aria-label", label + " · " + tr("相机用途"));
      e.setAttribute("aria-describedby", "camHint");
      for (let [v, t] of [
        ["deferred", tr("只训练 · 稍后补图")],
        ["live", tr("只训练 · 在线录制")],
        ["policy", tr("策略输入 · 必须实时")],
        ["operator", tr("操作观察 · 必须实时")],
        ["task", tr("任务判定 · 必须实时")],
      ]) {
        const o = mk("option", e, t);
        o.value = v;
      }
    }
  }
  if (op==="render") cameraOrder(parent);
  if (op==="collect" && backend==="isaac") orderedViews($("finishCameras"),Object.keys(names));
  text("camTitle", op === "render" ? tr("选择输出相机") : tr("相机用途"));
  text(
    "camHint",
    op === "render"
      ? tr("一路完成并验证后，再启动下一路。已录制的同配置在线图像会直接合并。")
      : cameraGuide,
  );
}
let budgetDefaults = null;
const drafts = new Map();
const draftKey = () => op === "collect" ? backend : ["scene","controls"].includes(op) ? op+"-"+backend : op;
function readCameras() {
  const modes = {},
    consumers = {};
  for (const n of Object.keys(names)) {
    const field = $("cam-" + n),
      use = field.value;
    if (use === "imported") {
      modes[n] = field.imported.mode;
      consumers[n] = field.imported.consumers;
    } else {
      modes[n] = use === "live" ? "live" : "deferred";
      consumers[n] = ["policy", "operator", "task"].includes(use) ? [use, "training"] : ["training"];
    }
  }

  return { cameras: modes, consumers };
}
function applyCameras(c) {
  for (let n in names) {
    const uses = c.consumers?.[n] || ["training"],
      mode = c.cameras?.[n] || "deferred",
      field = $("cam-" + n);
    field.querySelector('option[value="imported"]')?.remove();
    if (uses.length === 1 && uses[0] === "training") field.value = mode;
    else if (
      uses.length === 2 &&
      uses[1] === "training" &&
      ["operator", "policy", "task"].includes(uses[0]) &&
      mode === "deferred"
    )
      field.value = uses[0];
    else {
      const opt = mk("option", field, tr("已导入 · ") + uses.join(" + "));
      opt.value = "imported";
      field.imported = { mode, consumers: uses };
      field.value = "imported";
    }
  }
}
function deferTrainingViews() {
  const draft = readCameras();
  for (const [name, uses] of Object.entries(draft.consumers))
    if (trainingOnly(uses)) draft.cameras[name] = "deferred";
  applyCameras(draft);
}
function rememberDraft() {
  if (!revision) return;
  const recipe = request();
  if (recipe.source === "") drafts.delete(draftKey());
  else drafts.set(draftKey(), {recipe, lens: $("lens").value});
}
function usesKit() {
  return (
    (op === "collect" && ["isaac", "host"].includes(backend)) || (op === "render" && items.find(x=>x.name===$("source").value)?.kind!=="mujoco") || (op === "doctor" && $("probe").checked)
  );
}
function applyBudget(budget) {
  $("reserve").value = budget.reserve_mib;
  $("disk").value = budget.disk_mib;
}
function setView(next, source, engine = backend, imported = null) {
  rememberDraft();
  invalidatePlan();
  homeMode(false);
  expandCode(false);
  op = next;
  backend = op==="snapshot" ? "mujoco" : engine;
  const draft = drafts.get(draftKey());
  let saved = imported ?? draft?.recipe;
  if (!imported && saved && ((source && source !== saved.source) ||
      (saved.source && !(op==="windows"?windowSources():items).some((x) => x.name === saved.source)))) saved = null;
  buttons("[data-op]", "op", $("home").hidden?op:"");
  buttons("[data-backend]", "backend", backend);
  let isCollect = op === "collect",
    isaac = isCollect && backend === "isaac",
    env = backends[backend];
  text("title", operations[op][0]);
  text("runLabel", operations[op][2]);
  text("envHint", env[1]);
  text("freq", backend === "robosuite" ? tr("20 Hz 控制") : tr("60 Hz 控制"));
  visible("backendBlock", isCollect);
  $("hostHelp").open = false;
  visible("configBlock", isCollect && backend !== "host" && !isTool());
  visible("toolFields",isTool());
  if(isTool()) setupTool(source,saved);
  text("envMode", backend === "host" ? tr("本机脚本") : tr("运行公共示例"));
  visible("inputBlock", ["render", "inspect"].includes(op));
  visible("probePlan", isaac || (isCollect && backend === "host"));
  visible("doctorBlock", op === "doctor");
  visible("isaacSettings", isaac);
  visible("advanced", backend !== "robosuite");
  visible("cameraBlock", isaac || op === "render");
  $("hz").disabled = backend === "robosuite";
  if (isCollect) {
    $("steps").value = isaac ? sceneSteps() : env[2];
    $("hz").value = env[3];
  }
  renderSources(source || saved?.source);
  $("exportCheck").checked = false;
  $("legacyAck").checked = false;
  $("exportTask").value = "";
  cameraSettings();
  defaultOutput();
  if (saved && !isTool()) applyRecipe(saved, imported ? null : draft.lens);
  if (saved?.out && isTool()) $("out").value=saved.out;
  if (imported && (imported.budget || usesKit())) applyBudget(imported.budget || budgetDefaults);
  document.querySelector(".settings").scrollTop = 0;
  $("workspace").scrollTop = 0;
  $("plan").scrollTop = 0;
  schedule();
}
function request() {
  if (isTool()) return toolRequest();
  const r = { schema, operation: op };
  if (["inspect", "render"].includes(op)) r.source = $("source").value;
  if (op === "inspect" && !$("exportOptions").hidden && $("exportCheck").checked) {
    r.export_check = true;
    if (!$("legacyField").hidden && $("legacyAck").checked) r.legacy_post_update = true;
    if (!$("exportTaskField").hidden && $("exportTask").value.trim())
      r.export_task = $("exportTask").value.trim();
  }
  if (op === "doctor") r.probe = $("probe").checked;
  if (r.probe && $("watchFrames").valueAsNumber !== 24) r.watch_frames = $("watchFrames").valueAsNumber;
  if (r.probe && $("targetHz").value !== "") r.target_hz = $("targetHz").valueAsNumber;
  if (r.probe && $("probeSource").value === ":host") r.host_sha256 = binding?.sha256;
  else if (r.probe && $("probeSource").value) r.source = $("probeSource").value;
  else if (r.probe) {
    r.variant = $("variant").value;
    // A plain probe has a standalone CLI. Only non-default uses need a recipe.
    const c = readCameras();
    if (Object.keys(names).some(id => c.cameras[id] !== "deferred" ||
        c.consumers[id].length !== 1 || c.consumers[id][0] !== "training")) r.config = c;
  }
  if (usesKit()) {
    r.budget = { reserve_mib: $("reserve").valueAsNumber, disk_mib: $("disk").valueAsNumber };
  }
  if ((op === "collect" && backend === "isaac") || (r.probe && !r.source && !r.host_sha256)) r.width = Number($("width").value);
  if (["collect", "render"].includes(op) || r.probe) r.out = $("out").value.trim();
  if (op === "render") {
    r.cameras = checkedCameras("cameras");
    if (!$("serial").checked) r.render_preset=document.querySelector('input[name="renderPolicy"]:checked').value;
    if ($("renderWidth").value!=="" || $("renderWidth").validity.badInput) r.width=$("renderWidth").valueAsNumber;
  }
  if (op === "render" && changedViews.size) r.view_changes = Object.fromEntries(changedViews);
  if (op === "collect") {
    r.backend = backend;
    if (backend === "host") return {...r, host_sha256:binding?.sha256};
    r.steps = Number($("steps").value);
    if (backend !== "robosuite") {
      const is = backend === "isaac";
      r.config = {
        preset: is ? $("preset").value : "minimal",
        record_hz: Number($("hz").value),
        preview_fps: is ? Number($("fps").value) : 0,
        queue_frames: Number($("queue").value),
        queue_bytes: Math.round(Number($("bytes").value) * 1048576),
        timeout_s: Number($("timeout").value),
      };
      if (is) {
        r.variant = $("variant").value;
        if (finishMode()) {
          r.finish=finishMode();
          r.cameras=checkedCameras("finishCameras");
          r.config.preset="minimal";
          r.config.preview_fps=0;
        }
        if (r.config.preset === "low-vram" && r.config.preview_fps > 0 && $("savePreview").checked)
          r.save_preview = true;
        Object.assign(r.config, readCameras());
      }
    }
  }
  return r;
}
function displayCode() {
  buttons("[data-tab]", "tab", tab);
  $("copy").disabled = !prepared;
  if (!prepared) {
    text("code", tr("填写有效配置后，这里将显示可运行的命令。"));
    text("codeNote", "");
    return;
  }
  const recipe = prepared.recipe,
    body = JSON.stringify(recipe, null, 2);
  if (tab === "json") {
    codeText(body);
    text("codeNote", tr("导出配置后，可以在其他工作区载入并调整。"));
  }
  if (tab === "cli") {
    text("code", prepared.command);
    text(
      "codeNote",
      prepared.needs_file
        ? tr("先导出 sim2hand.json，再在文件所在目录执行。可加 --plan-only 预检。")
        : tr("在当前 Python 环境中运行。"),
    );
  }
  if (tab === "python") {
    const py = (v) =>
      v === true
        ? "True"
        : v === false
          ? "False"
          : v === null
            ? "None"
            : Array.isArray(v)
              ? "[" + v.map(py).join(", ") + "]"
              : typeof v === "object"
                ? "{" +
                  Object.entries(v)
                    .map(([k, x]) => py(k) + ": " + py(x))
                    .join(", ") +
                  "}"
                : JSON.stringify(v);
    const lines = ["from sim2hand.workbench import execute", "", "recipe = {"];
    for (const [k, v] of Object.entries(recipe)) {
      if (k !== "config") lines.push("    " + py(k) + ": " + py(v) + ",");
      else {
        lines.push('    "config": {');
        for (const [field, value] of Object.entries(v)) {
          if (
            value == null ||
            (field === "queue_frames" && value === 128) ||
            (field === "queue_bytes" && value === 8388608) ||
            (field === "timeout_s" && value === 5)
          )
            continue;
          lines.push("        " + py(field) + ": " + py(value) + ",");
        }
        lines.push("    },");
      }
    }
    lines.push(
      "}",
      "execute(recipe, root=" +
        py(root) +
        (prepared.runtime ? ", runtime=" + py(prepared.runtime) : "") +
        ")",
    );
    codeText(lines.join("\n"));
    text("codeNote", tr("与本页调用相同的 Python 函数。已有仿真循环可直接使用 attach。"));
  }
}
function codeText(value) {
  // Set text nodes only. Filenames and camera IDs come from a local workspace.
  const out = document.createDocumentFragment();
  const tokens = /"(?:\\.|[^"\\])*"|\b(?:from|import|true|false|null|True|False|None)\b|-?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi;
  let end = 0;
  for (const m of value.matchAll(tokens)) {
    out.append(value.slice(end, m.index));
    end = m.index + m[0].length;
    const key = m[0][0] === '"' ? (value[end] === ":" ? "key" : "string") : "value";
    mk("span", out, m[0], key);
  }
  out.append(value.slice(end));
  $("code").replaceChildren(out);
}
function expandCode(open) {
  document.querySelector(".stage").classList.toggle("expanded", open);
  const button = $("expandCode");
  button.setAttribute("aria-pressed", String(open));
  button.title = open ? tr("收起代码") : tr("展开代码");
  button.setAttribute("aria-label", button.title);
  if (open) stopPoints();
}
$("expandCode").onclick = () => expandCode($("expandCode").getAttribute("aria-pressed") !== "true");
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.querySelector(".stage.expanded")) {
    expandCode(false);
    $("expandCode").focus();
  }
}, {signal:studioEvents.signal});
// One second of the planned clock, centered on the selected post-step sample.
// Decimal ratios use the same exact integer arithmetic as the Python Clock.
let timingKey = "";
function sampleTiming(r, p) {
  const hz = r.backend === "robosuite" ? 20 : 60;
  const rate = r.config?.record_hz ?? hz;
  const slider = $("cycle");
  const key = [r.backend, r.steps, rate].join("/");
  if (key !== timingKey) slider.value = 0;
  timingKey = key;
  slider.max = p.samples - 1;
  slider.disabled = p.samples < 2;
  text("controlRate", hz + " Hz");
  text("recordRate", rate + " Hz");
  // Every valid example has at least one sample in at most 36,000 controls.
  const [whole, frac = ""] = String(rate).split(".");
  const a = BigInt(whole + frac), b = BigInt(hz) * 10n ** BigInt(frac.length);
  function show() {
    const i = slider.valueAsNumber, tick = Number((BigInt(i + 1) * b + a - 1n) / a);
    const w = Math.min(hz, r.steps), dx = 480 / w;
    const first = Math.max(1, Math.min(tick - Math.floor(w / 2), r.steps - w + 1));
    const svg = $("ticks");
    svg.replaceChildren();
    text("tickWindow", "#" + (first - 1) + " – #" + (first + w - 2));
    svg.onclick = (event) => {
      const bounds = svg.getBoundingClientRect();
      const index = Math.floor((event.clientX - bounds.left) / bounds.width * w);
      const nearest = Math.round((first + index) * rate / hz) - 1;
      slider.value = Math.max(0, Math.min(p.samples - 1, nearest));
      show();
    };
    function box(x, y, width, height, fill) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      for (const [k, v] of Object.entries({ x, y, width, height, fill, rx: Math.min(2, width / 2) }))
        el.setAttribute(k, v);
      svg.append(el);
    }
    box((tick - first + 0.5) * dx - 0.75, 22, 1.5, 78, "var(--cyan)");
    for (let k = first; k < first + w; k++) {
      const sampled = BigInt(k) * a / b > BigInt(k - 1) * a / b;
      const width = Math.min(dx * 0.56, 14), x = (k - first + 0.5) * dx - width / 2;
      box(x, 3, width, 30, k === tick ? "var(--cyan)" : "#647087");
      box(x, sampled ? 82 : 113, width, sampled ? 37 : 6,
        k === tick ? "var(--cyan)" : sampled ? "var(--accent)" : "#343c49");
    }
    $("prevSample").disabled = !i;
    $("nextSample").disabled = i === p.samples - 1;
    text("tickId", "#" + (tick - 1));
    text("targetTime", ((i + 1) / rate).toFixed(4) + " s");
    text("sampleTime", (tick / hz).toFixed(4) + " s");
    text("cycleId", "#" + i);
    slider.setAttribute("aria-valuetext", "#" + i + " · " + $("sampleTime").textContent);
  }
  slider.oninput = show;
  $("prevSample").onclick = () => { slider.stepDown(); show(); };
  $("nextSample").onclick = () => { slider.stepUp(); show(); };
  show();
}
let showTiming = false;
$("toggleTiming").onclick = () => {
  showTiming = !showTiming;
  if (prepared) renderPlan(prepared);
};
let projection = null;
let frameTimer = null;
function stopPoints() {
  clearTimeout(frameTimer);
  frameTimer = null;
  $("playPoints").setAttribute("aria-pressed", "false");
  text("playPoints", tr("播放"));
}
function playPoints() {
  const track = $("scrub");
  if (!projection || $("framing").hidden || document.hidden) return stopPoints();
  const i = track.valueAsNumber, rows = projection.rows;
  if (i >= rows.length - 1) return stopPoints();
  const delta = rows[i + 1].time - rows[i].time;
  const delay = rows[i].segment !== rows[i + 1].segment ? 450 : Math.min(300, Math.max(40, delta * 1000));
  frameTimer = setTimeout(() => {
    track.value = i + 1;
    paintProjection();
    playPoints();
  }, delay);
}
$("playPoints").onclick = () => {
  if (frameTimer !== null) return stopPoints();
  if (!projection) return;
  const track = $("scrub");
  if (track.valueAsNumber >= projection.rows.length - 1) track.value = 0;
  $("playPoints").setAttribute("aria-pressed", "true");
  text("playPoints", tr("暂停"));
  paintProjection();
  playPoints();
};
$("nextOutside").onclick = () => {
  if (!projection?.outside.length) return;
  stopPoints();
  const track = $("scrub"), positions = projection.outside;
  track.value = positions.find(i => i > track.valueAsNumber) ?? positions[0];
  paintProjection();
};
document.addEventListener("visibilitychange", () => { if (document.hidden) stopPoints(); }, {signal:studioEvents.signal});
const pointColors = ["#ffb064", "#64decb", "#dc95f3", "#f6dc8f", "#f08e97", "#ab98fe"];
async function requestFraming(recipe, ticket) {
  const camera = $("lens").value;
  if (!camera) return;
  try {
    // A single bounded preview is enough while editing the output name, job
    // mode or reservations. Opening a new catalog invalidates it.
    const key = JSON.stringify([recipe.source, camera, recipe.view_changes?.[camera],recipe.cameras.includes(camera)?recipe.width:null]);
    const data = projection?.key === key ? projection : await api("framing", {recipe, camera});
    if (ticket !== revision || op !== "render") return;
    const track = $("scrub");
    track.max = data.rows.length - 1;
    if (projection?.source !== recipe.source) track.value = Math.floor(data.rows.length / 2);
    stopPoints();
    const outside = [];
    data.rows.forEach((row, i) => {
      if (data.objects.some((_, j) => !row.xy[j])) outside.push(i);
    });
    projection = {...data, source: recipe.source, key, outside};
    $("playPoints").disabled = data.rows.length < 2;
    visible("nextOutside", data.objects.length > 0);
    $("nextOutside").disabled = !outside.length;
    text("nextOutside", tr("中心出框") + "  " + outside.length + "/" + data.rows.length + (outside.length ? "  →" : ""));
    $("nextOutside").title = tr("至少一个物体中心在画面或裁剪范围外的预览样本数。点击跳到下一处。");
    visible("drawing", false);
    visible("framing", true);
    text("sceneName", tr("离线补图") + "  /  " + recipe.source);
    text("frameSpecs", data.resolution.join(" × ") + "  ·  " + data.fov + "° HFOV");
    const note = [
      !recipe.cameras.includes(camera) && tr("未选中输出"),
      data.rows.length < data.samples && tr("抽样") + " " + data.rows.length + "/" + data.samples,
      data.omitted > 0 && tr("省略点位") + " " + data.omitted,
      tr("投影只显示原点，不判断遮挡。"),
    ];
    text("frameNote", note.filter(Boolean).join("  ·  "));
    paintProjection();
  } catch (err) {
    if (ticket !== revision) return;
    text("sceneName", tr("离线补图") + "  /  " + tr("轨迹预览不可用"));
    $("sceneName").title = err.message;
  }
}
function paintProjection() {
  if (!projection || $("framing").hidden) return;
  const {rows, objects, mounts, resolution} = projection;
  const row = rows[$("scrub").valueAsNumber];
  const canvas = $("points"), ctx = canvas.getContext("2d");
  const bw = canvas.clientWidth, bh = canvas.clientHeight;
  const scale = Math.min(bw / resolution[0], bh / resolution[1]);
  if (!row || !scale) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(bw * ratio);
  canvas.height = Math.round(bh * ratio);
  const w = resolution[0] * scale, h = resolution[1] * scale;
  ctx.scale(ratio, ratio);
  ctx.translate((bw-w)/2, (bh-h)/2);
  ctx.fillStyle = "#151921";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#495368";
  ctx.strokeRect(0.5, 0.5, w-1, h-1);
  ctx.strokeStyle = "#303747";
  ctx.beginPath();
  for (const k of [1/3, 2/3]) {
    ctx.moveTo(w*k, 0);
    ctx.lineTo(w*k, h);
    ctx.moveTo(0, h*k);
    ctx.lineTo(w, h*k);
  }
  ctx.stroke();
  ctx.strokeStyle = "#76829b";
  ctx.beginPath();
  ctx.moveTo(w/2-6, h/2);
  ctx.lineTo(w/2+6, h/2);
  ctx.moveTo(w/2, h/2-6);
  ctx.lineTo(w/2, h/2+6);
  ctx.stroke();
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.clip();
  const legend = $("frameLegend");
  legend.replaceChildren();
  const bullet = (name, color, show) => {
    const element = mk("span", legend, name, show ? "" : "out");
    element.style.setProperty("--color", color);
  };
  const dot = ([x, y], size, color) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x*w, y*h, size, 0, 2*Math.PI);
    ctx.fill();
  };
  const links = row.xy.slice(objects.length).filter(Boolean);
  ctx.strokeStyle = "#739de4b3";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [a,b] of projection.edges) {
    const p = row.xy[a], q = row.xy[b];
    if (p && q) {
      ctx.moveTo(w*p[0], h*p[1]);
      ctx.lineTo(w*q[0], h*q[1]);
    }
  }
  ctx.stroke();
  for (const xy of links) dot(xy, 3, "#8eb5ff");
  const tracks = objects.length ? objects : mounts.slice(0, 8);
  tracks.forEach((name, i) => {
    const color = pointColors[i % pointColors.length];
    ctx.strokeStyle = color + "9c";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let connected = false;
    for (const sample of rows) {
      const xy = sample.xy[i];
      if (!xy || sample.segment !== row.segment) {
        connected = false;
        continue;
      }
      if (connected) ctx.lineTo(xy[0]*w, xy[1]*h);
      else ctx.moveTo(xy[0]*w, xy[1]*h);
      connected = true;
    }
    ctx.stroke();
    const xy = row.xy[i];
    if (xy) {
      dot(xy, 8, "#111319");
      dot(xy, 5.5, color);
    }
    bullet(name, color, !!xy);
  });
  if (mounts.length) bullet(tr("连杆") + " " + links.length + "/" + mounts.length, "#8eb5ff", true);
  if (!row.xy.some(Boolean)) {
    ctx.fillStyle = "#ecbd85";
    ctx.font = "13px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(tr("当前样本没有点位入画"), w/2, h/2+25, w-10);
  }
  const label = (rows[0].segment === rows[rows.length - 1].segment ? "" : "S" + row.segment + " · ") + "#" + row.id;
  text("pointId", label);
  text("pointTime", row.time.toFixed(3) + " s");
  $("scrub").setAttribute("aria-valuetext", label + " / " + row.time.toFixed(3) + " s");
}
$("scrub").oninput = () => { stopPoints(); paintProjection(); };
const projectionObserver = new ResizeObserver(paintProjection);
projectionObserver.observe($("points").parentElement);
function renderPlan(info) {
  visible("videoInstall", !!info.plan.encoder_missing);
  const deps=info.plan.requirements;
  visible("suiteInstall",!!deps?.missing.length);
  if (deps) {
    visible("mjInstall",false);
    text("suiteMissing",tr("所需依赖")+" · "+deps.missing.join(", "));
    text("suitePip",deps.install);
  }
  $("sceneName").removeAttribute("title");
  visible("toolStage",false);
  if(isTool()) return toolPlan(info);
  const sample = op === "collect" && backend === "isaac" && info.recipe.variant === "panda";
  const hasClock = op === "collect" && backend !== "host";
  const timing = hasClock && (backend !== "isaac" || showTiming);
  visible("toggleTiming", hasClock && backend === "isaac");
  $("toggleTiming").setAttribute("aria-pressed", String(timing));
  visible("timing", timing);
  visible("distribution", false);
  visible("framing", false);
  visible("emptyPlan", false);
  visible("views", sample && !timing);
  visible("reference", sample && !timing);
  visible("drawing", !sample && !timing);
  text("sceneName", timing ? tr("采样时序预览") : sample ? "Franka Panda × 2" : operations[op][0]);
  if (timing) sampleTiming(info.recipe, info.plan);
  if (sample) {
    const c = info.recipe.config;
    text("mode-preview", c.preset === "minimal" || !c.preview_fps ? tr("关闭") : "");
    for (const n in names) {
      const live = info.plan.cameras[n]?.effective === "live";
      $("mode-" + n).classList.toggle("live", live);
      text("mode-" + n, live ? tr("实时") : info.recipe.finish&&!info.recipe.cameras.includes(n)?tr("跳过"):tr("补图"));
    }
  }
  const p = info.plan,
    r = info.recipe;
  const overLimit = r.save_preview && p.samples > p.preview_limit;
  visible("previewWarning", overLimit);
  text("previewWarning", overLimit
    ? tr("预计 {count} 个样本，超过同步回放上限 {limit}。仍将保存全部视口帧。需要同步回放时，请降低采样率或减少控制步数。")
      .replace("{count}", p.samples).replace("{limit}", p.preview_limit)
    : "");
  let channels = Object.values(p.cameras || {}),
    live = channels.filter((c) => c.effective === "live").length;
  const basic = op === "collect" && backend !== "isaac";
  const v = $("drawing"),
    nz = "http://www.w3.org/2000/svg";
  v.replaceChildren();
  function shape(tag, attrs = {}, label) {
    const el = document.createElementNS(nz, tag);
    for (const [k, x] of Object.entries(attrs)) el.setAttribute(k, x);
    if (label != null) el.textContent = label;
    v.append(el);
    return el;
  }
  const line = (x, y, a, b, c, dash) =>
    shape("path", {
      d: "M" + x + " " + y + " H" + (x + a) / 2 + " V" + b + " H" + a,
      stroke: c,
      fill: "none",
      "stroke-width": 1.4,
      "stroke-dasharray": dash ? "4 3" : "none",
    });
  const caption = (x, y, t, size = 12, c = "#edf2ff", weight = 500) =>
    shape(
      "text",
      {
        x,
        y,
        fill: c,
        "font-family": "system-ui, Microsoft YaHei",
        "font-weight": weight,
        "font-size": size,
        "text-anchor": "middle",
      },
      t,
    );
  function box(x, y, w, h, top, bottom, on = false) {
    shape("rect", {
      x,
      y,
      width: w,
      height: h,
      rx: 8,
      fill: on ? "#203667" : "#20242d",
      stroke: on ? "#80acff" : "#484e5c",
    });
    caption(x + w / 2, y + (bottom ? h / 2 - 1 : h / 2 + 4), top, 12, on ? "#dceaff" : "#edf2ff", 600);
    if (bottom) caption(x + w / 2, y + h / 2 + 15, bottom, 10, "#afbbcf");
  }
  const stats = $("stats");
  stats.replaceChildren();
  function metric(k, v) {
    let d = mk("div", stats);
    mk("small", d, k);
    mk("b", d, v);
  }
  if ((op === "collect" && !basic) || op === "render") {
    const reuse = p.mode === "reuse", parallel=p.mode==="parallel";
    text("chip", op === "render" ? p.mode.toUpperCase() : "ISAAC SIM");
    text(
      "summary",
      op === "render"
        ? parallel ? tr("并行渲染 RGB") : tr("逐路回填 RGB")
        : live === 3
          ? tr("在线三视角")
          : live
            ? tr("保留实时输入")
            : tr("采状态，稍后补图"),
    );
    const pick = op === "render" || r.finish ? r.cameras : Object.keys(names);
    const sizes =
      op === "render" ? pick.map((n) => p.sizes[n].join(" × ")) : [r.width + " × " + (r.width * 3) / 4];
    text("camSize", [...new Set(sizes)].join(" / ") + " RGB");
    visible("camSize", op === "render");
    line(82, 72, 127, 72, "#7999c9");
    box(
      2,
      45,
      80,
      54,
      op === "render" ? tr("状态轨迹") : tr("宿主循环"),
      op === "render" ? "HDF5" : "60 Hz",
    );
    const keys = op === "render" ? p.cameras : Object.keys(names);
    const rows = Math.min(3, keys.length);
    for (let j = 0; j < rows; j++) {
      const n = keys[j], group = j === 2 && keys.length > 3,
        label = Object.hasOwn(names, n) ? names[n] : n.length > 9 ? n.slice(0, 8) + "…" : n,
        y = 54 + (j - (rows-1)/2) * 45,
        enabled = pick.includes(n),
        online = op === "collect" && p.cameras[n]?.effective === "live";
      line(210, 72, 259, y + 18, online ? "#7caaff" : enabled ? "#8092b1" : "#414956", !online);
      box(
        259,
        y,
        95,
        36,
        group ? (keys.slice(2).filter(x => pick.includes(x)).length + " / " + (keys.length-2) + " RGB") : label,
        group ? "" : online ? tr("实时") : enabled ? tr("补图") : tr("跳过"),
        online,
      );
    }
    box(
      123,
      44,
      89,
      56,
      op === "render" ? tr("逐帧还原") : tr("记录状态"),
      op === "render" ? "Δt = 0" : r.config.record_hz + " Hz",
      true,
    );
    caption(165, 131, op === "render" ? (parallel ? tr("并行渲染 RGB") : p.backend==="mujoco" ? tr("逐路渲染") : reuse ? tr("复用进程") : tr("独立进程串行运行")) : r.finish?tr("无窗口脚本"):tr("预览与采样分开调度"), 10, "#a7b4cd");
    if (r.finish) {
      text("summary",r.finish==="reuse"?tr("复用同分辨率的渲染器"):tr("并行渲染 RGB"));
      metric(tr("预计样本"),p.samples);
      metric(tr("选中相机"),pick.length);
      metric(tr("计划图像"),p.samples*pick.length);
      text("explanation",r.out+"/rgb · "+pick.join(" → "));
      text("camHint",r.finish==="reuse"?tr("逐路渲染，适合显存有限的设备。"):tr("同时加载所有已选机位，显存吃紧时请选择 Compact。"));
      return;
    }
    if (op === "render") {
      cameraLabels(p.sizes);
      text("camHint",pick.join(" → "));
      metric(tr("状态样本"), p.samples);
      metric(tr("选中相机"), pick.length);
      metric(tr("计划图像"), p.images);
      text("explanation", parallel ? tr("按所选画幅预计可并行渲染。显存紧张时请选逐路渲染。") : reuse
        ? (pick.length === 1 ? tr("当前只选中一路，无需在视角间切换。") : tr("同分辨率的视角依次渲染，逐路验证。"))
        : p.backend==="mujoco" ? tr("按记录的仿真状态重建画面，无需再次执行动作。")
        : tr("逐路进程有额外启动成本，适合限制峰值。改变相机配置后需要重新验证相关图像。"));
    } else {
      metric(tr("预计样本"), p.samples);
      metric(tr("在线相机"), live + " / 3");
      metric(tr("仿真秒"), +p.sim_s.toFixed(2));
      visible("distribution", true);
      text("liveCount", tr("在线图像 ") + p.samples * live);
      text("laterCount", tr("补图 ") + p.samples * (3 - live));
      $("distribution").style.setProperty("--live", (100 * live / 3) + "%");
      const required = Object.keys(p.cameras).filter(id => !trainingOnly(p.cameras[id].consumers));
      $("camHint").classList.toggle("warn", !!required.length);
      visible("deferTraining", live > required.length);
      text(
        "camHint",
        required.length
          ? tr("保留实时输入 · ") + required.map((x) => names[x]).join(tr("、"))
          : cameraGuide,
      );
      text(
        "explanation",
        (r.config.preset === "minimal"
          ? tr("无窗口脚本")
          : r.config.preview_fps ? tr("交互预览上限 ") + r.config.preview_fps + " FPS" : tr("预览关闭")) +
          tr("。") +
          (live === 3
            ? tr("每次采样同步读回三路训练图像。")
            : tr("采集时不创建 ") + countLabel(3 - live, " 路延迟相机，退出仿真后再补齐。")),
      );
    }
  } else {
    if (op === "collect" && backend === "host") {
      text("chip", "ISAAC SIM");
      text("summary", tr("运行本机脚本"));
      text("explanation", backends.host[1]);
      line(80, 60, 270, 60, "#80a3d5");
      [tr("你的脚本"), "attach()", tr("轨迹包")].forEach((label, i) =>
        box(2+i*132, 38, 87, 44, label, "", i === 1));
      caption(178, 110, p.script.length > 38 ? "…" + p.script.slice(-37) : p.script, 12, "#b2c3e2");
      metric(tr("控制"), tr("宿主"));
      metric(tr("格式"), "HDF5");
      metric(tr("报告"), "HTML");
      return;
    }
    let a = op === "doctor",
      b = op === "inspect",
      panda = backend === "robosuite";
    text("chip", a ? "PREFLIGHT" : b ? "INSPECT" : backends[backend][0]);
    text(
      "summary",
      a
        ? r.probe
          ? tr("逐级测量显存")
          : tr("静态环境检查")
        : b
          ? r.export_check ? tr("预检 LeRobot 数据配对") : tr("检查轨迹与画面")
          : panda
            ? tr("双 Panda · 无窗口")
            : tr("第一条可验证的轨迹"),
    );
    let labels = a
      ? r.probe
        ? [tr("基础场景"), tr("交互预览"), tr("训练相机")]
        : [tr("解释器"), tr("GPU 状态"), tr("资源余量")]
      : b
        ? [tr("原始数据"), r.export_check ? tr("动作配对") : tr("全量核验"), tr("本地报告")]
        : [panda ? tr("双 Panda") : tr("合成示例"), tr("采样记录"), tr("本地报告")];
    line(80, 50, 137, 50, "#80a3d5");
    line(222, 50, 270, 50, "#80a3d5");
    [2, 134, 266].forEach((x, i) => box(x, 28, 87, 44, labels[i], "", i === 1));
    if (a || b) {
      caption(
        178,
        111,
        a ? tr("驱动  /  设备  /  可用显存") : r.export_check
          ? tr("分段  /  时间戳  /  训练行数") : tr("源索引  /  动作相位  /  图像解码"),
        12,
        "#b2c3e2",
      );
      caption(
        178,
        132,
        a ? (r.probe ? tr("按资源余量逐级探测") : tr("不分配训练渲染资源")) : tr("原始文件只读"),
        11,
        "#a9b9d4",
      );
    }
    if (b) {
      metric(tr("方式"), tr("只读"));
      metric(tr("图像"), p.state_only ? tr("跳过") : tr("全检"));
      metric(tr("报告"), "HTML");
    } else if (a && r.probe) {
      metric(tr("目标频率"), p.target_hz == null ? tr("宿主") : p.target_hz + " Hz");
      metric(tr("窗口"), tr("可见"));
      if (!r.source && !r.host_sha256) {
        const ids = p.live || [];
        const label = (id) => Object.hasOwn(names, id) ? names[id] : id;
        const required = ids.filter(id => !trainingOnly(r.config?.consumers?.[id] || []));
        metric(tr("采集时在线"), ids.length + " / " + Object.keys(names).length);
        $("camHint").classList.toggle("warn", !!ids.length);
        text("camHint", required.length
          ? tr("必须实时 · ") + required.map(label).join(tr("、"))
          : ids.length
            ? tr("采集时在线 · ") + ids.map(label).join(tr("、"))
            : tr("采集时可延后全部训练相机。探针仍会逐路加载相机。"));
        text("camSize", r.width + " × " + (r.width * 3 / 4));
        visible("camSize", true);
      } else metric(tr("负载"), tr("分级"));
    } else if (a) {
      metric(tr("设备"), tr("本机"));
      metric(tr("窗口"), tr("无"));
      metric(tr("负载"), tr("静态"));
    } else {
      metric(tr("预计样本"), p.samples);
      metric(tr("控制步数"), r.steps);
      metric(tr("仿真秒"), +p.sim_s.toFixed(2));
    }
    text(
      "explanation",
      a
        ? tr("显存读数包含桌面和其他应用，采样峰值可能低于瞬时峰值。")
        : b
          ? r.export_check
            ? tr("检查可导出的行数和分段。实际导出时再运行 LeRobot 加载器。")
            : tr("报告支持按样本查看动作与状态曲线。有图像时会同时显示相应视角。")
          : panda
            ? tr("只使用 MuJoCo 物理引擎，记录双臂状态、OSC 命令和动态物体。")
            : tr("生成一段合成轨迹，查看状态和指令的时间对齐。"),
    );
  }
}
async function sync() {
  const ticket = ++revision;
  prepared = null;
  visible("suiteInstall",false);
  buttons("[data-op]", "op", $("home").hidden?op:"");
  $("start").disabled = true;
  $("download").disabled = true;
  $("copy").disabled = true;
  const renderable = op === "render" && !!$("source").value;
  const input = items.find(x => x.name === $("source").value);
  const eligible = op === "inspect" && !!input && !["cpu", "compat"].includes(input.kind);
  visible("measureFrame",["inspect","render"].includes(op)&&input?.kind==="mujoco"&&canDraw(input));
  visible("trackPath",["inspect","render"].includes(op)&&!!input?.targets);
  visible("viewContacts",["inspect","render"].includes(op)&&!!input?.contact);
  visible("windowInput",["inspect","render"].includes(op)&&!!input&&recorded(input)&&input.kind!=="rgb");
  visible("exportOptions", eligible);
  visible("exportHint", eligible && input.kind !== "native");
  visible("legacyField", eligible && input.kind === "native" && $("exportCheck").checked);
  visible("exportTaskField", eligible && input.kind !== "native" && $("exportCheck").checked);
  visible("renderOptions", renderable);
  const showPreview = renderable && input?.kind === "mujoco";
  visible("fastPreviewField",showPreview);
  if (!showPreview && $("fastPreview").checked) $("serial").checked = true;
  text("renderMode", $("fastPreview").checked ? tr("快速预览") : $("autoRender").checked?tr("自动选择"):$("reuse").checked ? tr("复用进程") : tr("逐路渲染"));
  text("reuseHint",$("fastPreview").checked ? tr("阴影贴图最大为 512 像素。相机分辨率、抗锯齿和帧率不变。") : input?.kind==="mujoco"?tr("自动模式按分辨率复用渲染器，按所选顺序输出。"):tr("自动模式可并行处理小画幅。显存紧张时请选逐路渲染。"));
  updateToolFields();
  visible("outputBlock", (isTool() && op!=="check" && (op!=="windows" || $("windowSave").checked)) || op === "collect" || renderable || (op === "doctor" && $("probe").checked));
  visible("previewSet", op === "collect" && backend === "isaac" && $("preset").value === "low-vram");
  visible(
    "savePreviewField",
    op === "collect" &&
      backend === "isaac" &&
      $("preset").value === "low-vram" &&
      Number($("fps").value) > 0,
  );
  visible("budgetBlock", usesKit() && (op !== "render" || renderable));
  text("budgetLabel", "");
  visible("probeSelection", op === "doctor" && $("probe").checked && $("probeSource").options.length > 1);
  visible("setupHint", $("probeSource").value === ":host");
  visible("watchOptions", op === "doctor" && $("probe").checked);
  const builtinProbe = op === "doctor" && $("probe").checked && !$("probeSource").value;
  const pickScene = (op === "collect" && backend === "isaac") || builtinProbe;
  const finish = op==="collect" && backend==="isaac" && !!finishMode();
  visible("finishHint",finish);
  const current=finish&&readCameras();
  const blocked=finish && Object.keys(names).some(id=>current.cameras[id]==="live" || !trainingOnly(current.consumers[id]));
  if(finish) {
    $("camHint").classList.toggle("warn",blocked);
    if (blocked) text("camHint",cameraGuide);
  }
  visible("finishCameras",finish&&!blocked);
  visible("cameras",!finish||blocked);
  text("camTitle",op==="render"||finish&&!blocked?tr("选择输出相机"):tr("相机用途"));
  visible("cameraBlock", renderable || pickScene);
  $("targetHz").placeholder = builtinProbe ? "5" : tr("跟随采集");
  visible("widthSet", pickScene);
  visible("variantSet", pickScene);
  if (op === "collect" && backend === "isaac")
    text(
      "envHint",
      $("variant").value === "panda"
        ? backends.isaac[1]
        : tr("使用已安装的 Isaac Sim。双臂桌面任务包含接触、抓取和释放。"),
    );
  text("fpsText", $("fps").value + " FPS");
  text(
    "outHint",
    op === "render" ? tr("使用独立文件夹，同名渲染可续跑。") : tr("使用新的文件夹名，已有数据不会被覆盖。"),
  );
  try {
    const recipe = request();
    if (recipe.source === "")
      throw new Error(tr(op === "render" ? "请先录制带相机的轨迹" : "工作区还没有数据"));
    const d = await api("plan", recipe);
    if (ticket !== revision) return;
    prepared = d;
    if (usesKit())
      text(
        "budgetLabel",
        tr("显存 ") +
          (d.runtime?.reserve ?? 1200) +
          " MiB · " +
          tr("磁盘 ") +
          (d.runtime?.disk ?? 1024) +
          " MiB",
      );
    issue("");
    renderPlan(d);
    if (op === "render") requestFraming(d.recipe, ticket);
    $("start").disabled = active || !readyToRun();
    $("download").disabled = false;
  } catch (e) {
    if (ticket !== revision) return;
    issue(e.message);
    visible("toolStage",false);
    text("summary", tr("请检查运行设置"));
    text("chip", "CHECK");
    text("sceneName", operations[op][0]);
    visible("views", false);
    visible("reference", false);
    visible("distribution", false);
    visible("previewWarning", false);
    text("previewWarning", "");
    visible("timing", false);
    visible("toggleTiming", false);
    visible("drawing", false);
    visible("framing", false);
    visible("emptyPlan", true);
    visible("captureFirst", ((op === "render" || op === "inspect") && !$("source").value) ||
        (["extract","windows","replay","snapshot","trace","contacts"].includes(op) && !$("toolSource").value));
    text("planNotice", e.message);
    $("drawing").replaceChildren();
    $("stats").replaceChildren();
    text("explanation", tr("设置有效后才能执行。"));
  }
  displayCode();
}
function invalidatePlan() {
  stopPoints();
  visible("deferTraining", false);
  clearTimeout(refreshTimer);
  revision++;
  prepared = null;
  $("copy").disabled = true;
  text("copyLabel", tr("复制"));
  $("start").disabled = true;
  $("download").disabled = true;
}
function schedule() {
  invalidatePlan();
  refreshTimer = setTimeout(sync, 85);
}

function choose(next, name, engine) {
  visible("viewer", false);
  setView(next, name, engine);
  $("title").scrollIntoView({ block: "start" });
}
async function library() {
  const d = await api("list");
  projection = null;
  stopPoints();
  if (!budgetDefaults) {
    budgetDefaults = d.budget;
    applyBudget(d.budget);
  }
  items = d.items;
  taskViews=d.task_views||{};
  for (const quick of [$("homeSetup"), $("quickSetup")]) {
    quick.replaceChildren();
    mk("option",quick,tr(quick.id === "homeSetup" ? "预设方案" : "选择一套配置…")).value = "";
    for (const [name, item] of Object.entries(d.setups || {})) {
      mk("option",quick,english ? item.en : item.zh).value = name;
    }
    quick.onchange = () => {
      const setup = d.setups[quick.value];
      quick.value = "";
      if (setup) restoreRecipe({...setup.recipe});
    };
  }
  mjAvailable=!!d.mujoco;
  modelBinding=d.model||null;
  stageBinding=d.stage||null;
  binding = d.binding || null;
  visible("boundHost", !!binding);
  visible("hostHelp", !binding);
  if (binding) text("boundHost", tr("我的脚本") + " · " + binding.name);
  const menu = $("probeSource"), prior = menu.value;
  menu.replaceChildren();
  mk("option", menu, tr("内置场景")).value = "";
  if (binding) mk("option", menu, tr("我的脚本") + " · " + binding.name).value = ":host";
  for (const x of items.filter(x => x.kind === "isaac"))
    mk("option", menu, x.name + " · " + x.cameras.length + " RGB").value = x.name;
  if ([...menu.options].some(o => o.value === prior)) menu.value = prior;
  root = d.root;
  text("root", d.folder || root);
  $("root").title = root;
  visible("filter", items.length > 5);
  if ($("filter").hidden) $("filter").value = "";
  renderFiles();
  updateHome();
  if (isTool()) {
    const saved=["trace","contacts","extract","windows"].includes(op)?toolRequest():null;
    toolSourceList();
    if (op==="windows") windowFrames(saved.source===$("toolSource").value?saved.frames:null);
    else if (saved) {
      const fields={trace:traceFields,contacts:contactFields,extract:exportFields}[op];
      fields(saved.source===$("toolSource").value?saved:null);
    }
  }
  const previous = $("source").value;
  const ids = [...$("cameras").querySelectorAll("input")].map(el => el.id);
  renderSources(previous);
  if (op === "render" && (previous !== $("source").value ||
      JSON.stringify(ids.sort()) !== JSON.stringify(renderViews().map(c => "cam-" + c.id).sort()))) {
    cameraSettings();
    if (previous !== $("source").value) defaultOutput();
  }
}
function renderFiles() {
  const query = $("filter").value.trim().toLowerCase();
  const matches = query ? items.filter((x) => (x.name + " " + x.kind).toLowerCase().includes(query)) : items;
  text("total", query ? matches.length + " / " + items.length : items.length);
  const files = document.createDocumentFragment();
  if (!matches.length) mk("p", files, query ? tr("没有匹配的记录。") :
    tr("这里还没有轨迹。用 CPU 入门示例可以立即生成第一份报告。"), "help");
  for (const x of matches) {
    const row = mk("div", files, null, "fileRow");
    const label = mk("div", row);
    mk("code", label, x.name);
    mk("span", label, x.kind.toUpperCase(), "kind");
    const action = (title, run) => {
      const button = mk("button", row, title);
      button.setAttribute("aria-label", title + " · " + x.name);
      button.onclick = run;
    };
    if (canDraw(x)) action(tr("渲染"), () => choose("render", x.name));
    if (x.kind==="tables" && x.window_file) action(tr("切分训练样本"),()=>choose("windows",x.window_file));
    if (x.kind === "diagnosis") action(tr("显存报告"), () => openDiagnosis(x.name));
    else if (x.kind==="scene" && x.controls && x.backend) action(tr("控制"),()=>controlFor(x.name,x.backend));
    else if (x.kind==="csv") action(tr("控制"),()=>openItem(x));
    else if (dataItem(x)) action(tr("检查"), () => choose("inspect", x.name));
  }
  $("library").replaceChildren(files);
}
$("filter").oninput = renderFiles;
async function openDiagnosis(source) {
  try {
    const { report } = await api("diagnosis", { source });
    showReport({ diagnosis: report }, "diagnosis");
  } catch (e) {
    issue(e.message);
  }
}
// CLI diagnostics are in English. Translate only known messages, never paths.
const diagnosticsZh = new Map(Object.entries(messages).map(([zh, en]) => [en, zh]));
const diagnosticText = value => english ? tr(value) : (diagnosticsZh.get(value) ?? value);
function displayDiagnostic(d) {
  visible("diagnosis", true);
  const bars = $("diagbars");
  bars.replaceChildren();
  const gpu = d.gpu?.[0];
  if (gpu) {
    const pairs = d.levels || [
      { stage: "used", device_mib: gpu.device_used_mib },
      { stage: "available", device_mib: gpu.available_mib },
    ];
    const t = {
      scene: tr("场景就绪"),
      preview: tr("交互预览"),
      one: tr("单相机"),
      two: tr("双相机"),
      three: tr("三相机"),
      encode: tr("编码写盘"),
      used: tr("设备占用"),
      available: tr("当前可用"),
    };
    for (let l of pairs) {
      const row = mk("div", bars, null, "level");
      mk("span", row, t[l.stage] || l.stage);
      let track = mk("div", row);
      mk("i", track).style.width = Math.min(100, (100 * l.device_mib) / gpu.total_mib) + "%";
      mk("code", row, Math.round(l.device_mib) + " MiB");
    }
  }
  const launcherIssue = {
    not_configured: tr("用 S2H_ISAAC_PYTHON 指定 Isaac Sim 安装目录或启动器，重启工作台。"),
    missing: tr("找不到指定的 Isaac Sim 路径。"),
    launcher_missing: tr("安装目录里缺少 python.bat 或 python.sh。"),
    wrong_platform: tr("请选择当前系统的 Isaac Sim 启动器。"),
    not_executable: tr("请检查 Isaac Sim 启动器的执行权限。"),
    invalid: tr("请选择有效的 Isaac Sim 安装目录或启动器。"),
  }[d.isaac_error];
  const blocked = {
    busy: tr("GPU 正在使用中，请稍后重新检查。"),
    budget: tr("可用资源未达到预留值。") + " " + tr("显存 ") + d.reserve_mib +
      " MiB · " + tr("磁盘 ") + d.disk_mib + " MiB",
  }[d.blocked_by];
  const notes = [
    gpu ? gpu.name + "  /  " + gpu.total_mib + " MiB  /  " + gpu.driver : tr("未找到可用 NVIDIA 监控设备"),
    d.isaac_python
      ? "Isaac Python · " + d.isaac_python
      : launcherIssue || tr("尚未连接 Isaac 运行时，请设置 S2H_ISAAC_PYTHON 后重启工作台。"),
    !d.isaac_python && d.isaac_requested && [d.isaac_source, d.isaac_requested].filter(Boolean).join(" · "),
    tr("剩余磁盘 ") + Math.round(d.free_disk_mib / 1024) + " GiB",
    blocked,
    ...(d.issues || []).filter(value => !launcherIssue || !value.startsWith("Pass --isaac-python")).map(diagnosticText),
    d.gate
      ? tr("当前可用 ") +
        Math.round(d.gate.free_mib) +
        " MiB  /  " +
        tr("预留 ") +
        d.reserve +
        " MiB  /  " +
        tr("上一路增量 ") +
        Math.round(d.gate.margin_mib) +
        " MiB"
      : "",
    diagnosticText(d.advice || ""),
  ];
  text("diagnostic", notes.filter(Boolean).join("\n"));
  const extras = $("optionalSetup");
  extras.replaceChildren();
  visible("optionalSetup", !!d.optional_installs);
  if (d.optional_installs) {
    mk("summary", extras, tr("可选依赖"));
    for (const [key, title] of [["jpeg_checks", tr("JPEG 检查")], ["host_ram_sampling", tr("主机内存监控")]]) {
      const command = d.optional_installs[key];
      if (!command) continue;
      mk("small", extras, title);
      mk("code", extras, command);
    }
  }
}
function showReport(result, initial = "report") {
  const labels = { report: tr("检查报告"), playback: tr("同步回放"), diagnosis: tr("显存报告") };
  if (result.operation==="snapshot") labels.report=tr("单帧测量");
  if (result.operation==="trace") labels.report=tr("运动轨迹");
  if (result.operation==="contacts") labels.report=tr("接触时间线");
  const paired = !!(result.playback || result.path_view);
  labels.path_view=tr("运动轨迹");
  const second=document.querySelector("#outputs [data-output]:last-child");
  second.dataset.output=result.path_view?"path_view":"playback";
  second.textContent=labels[second.dataset.output];
  visible("viewerTitle", !paired);
  visible("outputs", paired);
  function openView(key) {
    const path = "/report/" + result[key] + "#" + lang;
    buttons("[data-output]", "output", key);
    text("viewerTitle", labels[key]);
    $("report").title = labels[key];
    $("report").sandbox.toggle("allow-downloads",key==="path_view" ||
      (key==="report" && result.operation==="trace"));
    if ($("report").getAttribute("src") !== path) $("report").src = path;
    $("newTab").href = path;
    $("saveReport").href = path;
    $("saveReport").download = "sim2hand-" + key + ".html";
  }
  for (const b of all("[data-output]")) {
    b.onclick = paired ? () => openView(b.dataset.output) : null;
  }
  openView(initial);
  visible("viewer", true);
  $("viewer").scrollIntoView({ block: "start", behavior: "instant" });
}
function status(j) {
  if (j.state === "idle") return;
  visible("job", true);
  $("job").dataset.kind = j.state;
  $("job").classList.remove("attention");
  visible("dismiss", j.state !== "running");
  visible("progress", j.state === "running");
  const follow = $("follow");
  follow.replaceChildren();
  visible("toolResult",false);
  visible("diagnosis", false);
  if (j.state === "running") {
    const e = j.worker || {}, hasTotal = Number.isFinite(e.total) && e.total > 0,
      last = hasTotal ? (e.completed ?? e.sample) : null;
    const name = {
      startup: tr("启动仿真器"),
      empty: tr("加载场景"),
      warmup: tr("相机预热"),
      ready: tr("相机就绪"),
      checkpoint: tr("视角写入完成"),
      capture: tr("采集"),
      render: tr("补图"),
      flush: tr("排空写入"),
      drained: tr("写入完成"),
      closing: tr("释放进程"),
    }[e.stage];
    text("jobTitle", tr(j.stage).replace(" 已验证并提交", tr(" 已验证并提交")));
    text(
      "jobBody",
      (name ? name + "  ·  " : "") +
        (e.camera_ids?.length ? e.camera_ids.join(", ") + "  ·  " : "") +
        (last != null ? last + " / " + e.total + "  ·  " : "") +
        tr("已用 ") +
        Math.floor(j.elapsed || 0) +
        tr(" 秒"),
    );
    if (last != null) {
      $("progress").max = e.total;
      $("progress").value = last;
    } else $("progress").removeAttribute("value");
  } else if (j.state === "failed") {
    text("jobTitle", j.recipe?.export_check ? tr("LeRobot 数据配对预检未通过") : tr("未完成 · 已保留现场"));
    if (j.recipe?.operation==="windows") {
      text("jobTitle",tr("未能切分样本"));
      text("jobBody",diagnosticText(j.reason.replace(/^ValueError · /,"")));
    } else text("jobBody", [j.reason, tr(j.advice)].filter(Boolean).join("　"));
    if (j.report) mk("button", follow, tr("查看报告"), "actionLink").onclick =
      () => showReport({ report:j.report, episode:j.recipe.source });
    if (j.retry_out)
      mk("button", follow, tr("沿用配置，新建目录") + " · " + j.retry_out, "actionLink").onclick =
        () => restoreRecipe({ ...j.recipe, out: j.retry_out });
  } else {
    const r = j.result;
    if (r.tool) { displayToolResult(j,follow);return; }
    if (r.doctor) {
      $("job").classList.toggle("attention", ["blocked", "budget_stop"].includes(r.doctor.status));
      text(
        "jobTitle",
        r.doctor.status === "budget_stop" ? tr("达到预算边界，已停止升档") :
          r.doctor.status === "blocked" ? tr("环境检查完成，启动条件未满足") : tr("环境检查完成"),
      );
      text("jobBody", tr("用时 ") + r.wall_s.toFixed(1) + tr(" 秒"));
      displayDiagnostic(r.doctor);
      if (r.doctor.source)
        mk("button", follow, tr("显存报告"), "actionLink").onclick = () => openDiagnosis(r.doctor.source);
      const d = r.doctor,
        probe = j.recipe;
      const defer =
        d.status === "budget_stop" &&
        ["two", "three"].includes(d.stop) &&
        d.gate?.disk_mib >= d.disk &&
        d.levels?.some((l) => l.stage === "one" && l.free_mib >= d.reserve);
      if (probe.host_sha256) {
        if (d.status === "complete" || defer)
          mk("button", follow, tr("下一步 · 采集"), "actionLink").onclick = () => {
            applyBudget({reserve_mib:d.reserve, disk_mib:d.disk});
            choose("collect", null, "host");
          };
      } else if (probe.source && (d.status === "complete" || defer)) {
        mk("button", follow, tr("下一步 · 补图"), "actionLink").onclick = () => choose("render", probe.source);
      } else if (d.source && (d.status === "complete" || defer))
        mk("button", follow, defer ? tr("改用离线训练相机") : tr("下一步 · 采集"), "actionLink").onclick =
          () => {
            choose("collect", null, "isaac");
            $("variant").value = probe.variant || "desk";
            $("width").value = probe.width;
            if (probe.config) applyCameras(probe.config);
            if (["420", "1200"].includes($("steps").value)) $("steps").value = sceneSteps();
            if (Object.values(sceneNames).some((name) => cleanName(name) === $("out").value)) defaultOutput();
            applyBudget({ reserve_mib: d.reserve, disk_mib: d.disk });
            if (defer) {
              deferTrainingViews();
              $("preset").value = "low-vram";
              if (Number($("fps").value) === 0) $("fps").value = "15";
            }
            schedule();
          };
      return;
    }
    const s = r.summary, sources = Object.values(s.image_sources || {});
    const preview = s.export_check;
    const live = sources.filter(source => source === "live").length;
    const offline = sources.filter(source => source === "offline").length;
    const recording = s.image_layout === "recording";
    const episode = items.find(x => x.name === r.episode && canDraw(x));
    const builtin = ["cartesian_desk_1", "panda_handover_1"].includes(s.profile);
    const canRender = (builtin || s.profile === "isaac_portable_v1" || (s.backend==="mujoco" && s.cameras?.length && ["controls","collect"].includes(r.operation)) || episode) &&
      (recording || (!s.decoded && s.image_layout !== "merged"));
    $("job").classList.toggle("attention", !!(s.missed || s.missing_ticks || r.task_success === false));
    text(
      "jobTitle",
      r.episode +
        " · " +
        (s.missed || s.missing_ticks
          ? tr("存在时钟缺口")
          : r.task_success === false
            ? tr("已采集，任务未达标")
            : tr("结构检查通过")),
    );
    text(
      "jobBody",
      [
        countLabel(s.frames, " 个样本"),
        r.task_success === true ? tr("任务完成") : "",
        r.goal_distance_m != null ? tr("目标距离")+" "+(r.goal_distance_m*1000).toFixed(2)+" mm" : "",
        r.angle_error_rad != null ? tr("角度偏差")+" "+(r.angle_error_rad*180/Math.PI).toFixed(2)+"°" : "",
        r.tipped != null ? tr("倒下的骨牌")+" "+r.tipped+"/"+r.pieces : "",
        r.caught != null ? tr("落入对应格子")+" "+r.caught+"/3" : "",
        r.posts_passed != null ? tr("绕桩")+" "+r.posts_passed+"/3" : "",
        r.parking_error_m != null ? tr("停车偏差")+" "+(r.parking_error_m*1000).toFixed(2)+" mm" : "",
        r.hoops_passed != null ? tr("穿环")+" "+r.hoops_passed+"/2" : "",
        r.landing_error_m != null ? tr("落点偏差")+" "+(r.landing_error_m*1000).toFixed(2)+" mm" : "",
        r.placement_error_m != null ? tr("落箱偏差")+" "+(r.placement_error_m*1000).toFixed(2)+" mm" : "",
        r.final_sway_deg != null ? tr("末段摆角峰值")+" "+r.final_sway_deg.toFixed(2)+"°" : "",
        r.final_second_peak_deg != null ? tr("末秒倾角峰值")+" "+r.final_second_peak_deg.toFixed(2)+"°" : "",
        r.max_tracking_error_m != null ? tr("最大跟踪偏差")+" "+(r.max_tracking_error_m*1000).toFixed(2)+" mm" : "",
        r.obstacle_contact === true ? tr("碰到障碍物") : "",
        r.stack ? tr("最大中心偏差")+" "+(Math.max(...r.stack.center_error_m)*1000).toFixed(2)+" mm" : "",
        r.stack?.stable ? tr("叠放稳定") : "",
        r.released || r.stack?.released ? tr("夹爪已松开") : "",
        preview ? countLabel(preview.frames, " 行可导出") : canRender && !s.decoded ? tr("训练图像待补齐") : countLabel(s.decoded, " 张图像"),
        preview ? countLabel(preview.episodes, " 个分段") : "",
        preview ? countLabel(preview.rgb_images, " 张配对图像") : "",
        preview ? tr("未调用加载器") : "",
        recording ? tr("在线录制，待合并") : s.image_layout === "merged" ? tr("已合并") : "",
        r.wall_s.toFixed(1) + tr(" 秒"),
        r.peak_mib != null ? tr("设备峰值 ") + r.peak_mib.toFixed(0) + " MiB" : "",
        live ? countLabel(live, " 路在线训练相机") : "",
        offline ? countLabel(offline, " 路离线补图") : "",
        !sources.length && r.products != null ? countLabel(r.products, " 路在线训练相机") : "",
      ]
        .filter(Boolean)
        .join("  ·  "),
    );
    mk("button", follow, tr("查看报告"), "actionLink").onclick = () => showReport(r);
    if (r.playback)
      mk("button", follow, tr("同步回放"), "actionLink").onclick = () => showReport(r, "playback");
    if (r.playback_error) mk("span", follow, tr("回放未生成") + " · " + tr(r.playback_error), "hint");
    if (items.some(x=>x.name===r.episode && x.targets))
      mk("button",follow,tr("运动轨迹"),"actionLink").onclick=()=>choose("trace",r.episode,tabFor(s.backend));
    if (items.some(x=>x.name===r.episode && x.contact))
      mk("button",follow,tr("接触时间线"),"actionLink").onclick=()=>choose("contacts",r.episode,tabFor(s.backend));
    if (j.recipe?.operation === "collect" && j.recipe.backend === "cpu")
      mk("button", follow, tr("接入自己的脚本"), "actionLink").onclick = () => {
        visible("viewer", false);
        setView("collect", null, binding ? "host" : "cpu");
        if (!binding) $("hostHelp").open = true;
        const target = binding ? $("boundHost") : $("hostHelp").querySelector("summary");
        window.scrollTo(0, 0);
        target.focus();
      };
    if (["collect","controls","render"].includes(r.operation)) {
      mk("button",follow,tr("提取数据"),"actionLink").onclick=()=>choose("extract",r.episode,tabFor(s.backend));
      if (r.operation!=="render")
        mk("button",follow,tr("切分训练样本"),"actionLink").onclick=()=>choose("windows",j.recipe?.finish?j.recipe.out:r.episode,tabFor(s.backend));
      if (!s.decoded && (builtin || s.backend==="mujoco"&&s.cameras?.length)) mk("button",follow,tr("回放验证"),"actionLink").onclick=()=>choose("replay",r.episode,tabFor(s.backend));
    }
    if (canRender) {
      if (s.backend==="mujoco")
        mk("button",follow,tr("单帧测量"),"actionLink").onclick=()=>choose("snapshot",r.episode,"mujoco");
      const count = episode?.cameras?.length ?? (builtin ? Object.keys(names).length : null);
      const label = !recording ? tr("下一步 · 相机渲染")
        : live === count ? tr("下一步 · 合并图像") : tr("下一步 · 补图并合并");
      mk("button", follow, label, "actionLink").onclick = () => choose("render", r.episode);
    }
  }
}
let lastStarted = null, submitError = null;
async function poll(retry = 0) {
  clearTimeout(timer);
  let j;
  try {
    j = await api("status");
  } catch {
    if (studioEvents.signal.aborted) return;
    // Only retry the read. The recorder may be writing even if the tab lost contact.
    active = true;
    $("start").disabled = $("exit").disabled = true;
    $("follow").replaceChildren();
    visible("job", true);
    visible("progress", false);
    visible("diagnosis", false);
    visible("dismiss", false);
    $("job").dataset.kind = "reconnecting";
    text("jobTitle", tr("正在核对本地任务状态"));
    text("jobBody", tr("暂时无法联系工作台。任务可能仍在执行。"));
    if (retry < 5) timer = setTimeout(() => poll(retry + 1), Math.min(4000, 500 * 2 ** retry));
    else {
      text("jobTitle", tr("工作台连接中断"));
      mk("button", $("follow"), tr("重新连接")).onclick = () => poll();
    }
    return;
  }
  try {
    if (submitError && j.state !== "running" && (!j.started || j.started === lastStarted)) {
      // The server still shows the previous job. Do not present that result as
      // confirmation of this submission or allow a blind double click.
      active = false;
      $("exit").disabled = false;
      $("start").disabled = true;
      status({state: "failed", reason: submitError});
      text("jobTitle", tr("尚未确认任务启动"));
      mk("button", $("follow"), tr("刷新")).onclick = () => $("refresh").click();
      submitError = null;
      return;
    }
    lastStarted = j.started;
    submitError = null;
    if (j.state === "idle") visible("job", false);
    status(j);
    if (j.state === "running") {
      active = true;
      $("start").disabled = $("exit").disabled = true;
      timer = setTimeout(poll, 900);
      return;
    }
    if (active) {
      await library();
      if (j.state==="complete" && j.result?.summary) status(j);
      if (j.state === "complete" && j.recipe.out && j.recipe.operation !== "render") {
        const draft = drafts.get(j.recipe.backend || j.recipe.operation);
        if (draft?.recipe.out === j.recipe.out) drafts.delete(j.recipe.backend || j.recipe.operation);
        if (op === j.recipe.operation && $("out").value === j.recipe.out) defaultOutput();
      }
      schedule();
    }
    active = false;
    $("exit").disabled = false;
    $("start").disabled = !readyToRun();
  } catch (e) {
    if (studioEvents.signal.aborted) return;
    active = j.state === "running";
    $("exit").disabled = active;
    issue(e.message);
    $("start").disabled = true;
  }
}
async function start() {
  if (active || !readyToRun() || prepared.recipe.operation !== op) return;
  $("start").disabled = $("exit").disabled = true;
  active = true;
  visible("viewer", false);
  try {
    const j = await api("run", prepared.recipe);
    status(j);
    $("job").scrollIntoView({ block: "center" });
    await poll();
  } catch (e) {
    // A failed POST response does not imply that the worker failed to start.
    // Only read its status. Never submit an identical capture automatically.
    submitError = e.message;
    await poll();
    $("job").scrollIntoView({ block: "center" });
  }
}
function download() {
  if (!prepared) return;
  const data = new Blob([JSON.stringify(prepared.recipe, null, 2)], { type: "application/json" });
  let a = document.createElement("a");
  a.href = URL.createObjectURL(data);
  a.download = "sim2hand.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
async function loadFile(file) {
  if (!file) return;
  try {
    if (file.size > 32768) throw Error(tr("请选择小于 32 KiB 的配置"));
    const input = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
    return await restoreRecipe(input);
  } catch (e) {
    issue(e.message);
  } finally {
    if (!studioEvents.signal.aborted) $("file").value = "";
  }
}
async function restoreRecipe(input) {
  try {
    if (input.out && items.some((x) => x.name.split("/")[0].toLowerCase() === String(input.out).toLowerCase()) && input.operation !== "render")
      input.out = cleanName(input.out);
    const r = (await api("plan", input)).recipe;
    setView(r.operation, r.source, r.backend || backend, r);
  } catch (e) {
    issue(e.message);
  }
}
function applyRecipe(r, lens) {
  if (r.out !== undefined) $("out").value = r.out;
  if (r.steps !== undefined) $("steps").value = r.steps;
  if (r.variant || r.probe) $("variant").value = r.variant || "desk";
  if (r.width && r.operation!=="render") $("width").value = r.width;
  if (r.backend === "isaac") $("savePreview").checked = !!r.save_preview;
  if (r.operation === "inspect") {
    $("exportCheck").checked = !!r.export_check;
    $("legacyAck").checked = !!r.legacy_post_update;
    $("exportTask").value = r.export_task || "";
  }
  if (r.operation === "collect" && r.config) {
    const c = r.config;
    $("hz").value = c.record_hz;
    if (backend === "isaac") {
      $("preset").value = r.finish==="reuse"?"compact":r.finish==="parallel"?"batch":c.preset;
      if (r.finish) restoreOrder($("finishCameras"),r.cameras);
      $("fps").value = c.preview_fps;
    }
    $("queue").value = c.queue_frames;
    $("bytes").value = c.queue_bytes / 1048576;
    $("timeout").value = c.timeout_s;
    if (backend === "isaac") applyCameras(c);
  }
  if (r.operation === "render") {
    restoreOrder($("cameras"),r.cameras);
    $("renderWidth").value=r.width??"";
    const policy = [...document.querySelectorAll('input[name="renderPolicy"]')].find(b => b.value === r.render_preset);
    (policy || $("serial")).checked=true;
    if (!$("serial").checked) $("renderOptions").open = true;
    changedViews = new Map(Object.entries(r.view_changes ?? {}));
    const selected = lens || changedViews.keys().next().value;
    if (selected && renderViews().some((c) => c.id === selected)) $("lens").value = selected;
    selectLens();
  }
  if (r.operation === "doctor") {
    $("probe").checked = !!r.probe;
    $("probeSource").value = r.host_sha256 ? ":host" : r.source || "";
    if (r.config) applyCameras(r.config);
    $("watchFrames").value = r.watch_frames ?? 24;
    $("targetHz").value = r.target_hz ?? "";
  }
}
all("[data-angle]").forEach((button) => {
  button.onclick = () => {
    for (const v of all("[data-angle]")) v.setAttribute("aria-pressed", String(button === v));
  };
});
all("[data-op]").forEach((b) => (b.onclick = () => {
  if (!$("home").hidden) choose(b.dataset.op,null,b.dataset.op==="doctor"?"isaac":homeEngine);
  else if (op !== b.dataset.op) setView(b.dataset.op);
  else $("workspace").scrollTop = 0;
}));
all("[data-backend]").forEach((b) => (b.onclick = () => {
  if (backend !== b.dataset.backend) setView("collect", null, b.dataset.backend);
  if (["isaac","mujoco"].includes(backend)) switchSim(backend);
}));
all("[data-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      tab = b.dataset.tab;
      displayCode();
    }),
);
$("form").addEventListener("input", (e) => {
  if (e.target.id === "probeSource") {
    // An episode or bound host defines its own cameras and recording rate.
    $("targetHz").value = "";
    applyCameras({});
  }
  if (e.target.id === "lens") selectLens();
  else if (e.target.closest("#optics")) changeLens(e.target.id);
  if (e.target.id === "source") {
    $("exportTask").value = "";
    $("exportCheck").checked = false;
    $("legacyAck").checked = false;
    if (op === "render") cameraSettings();
    defaultOutput();
  }
  if (e.target.id === "variant") {
    if (op === "collect") {
      if (["420", "1200"].includes($("steps").value)) $("steps").value = sceneSteps();
      if (Object.values(sceneNames).some((name) => cleanName(name) === $("out").value)) defaultOutput();
    }
  }
  schedule();
});
$("out").oninput = schedule;
$("skip").onclick = () => {
  if(!$("home").hidden){$("exampleLaunch").focus();return;}
  const target = !$("outputBlock").hidden ? $("out") : !$("start").disabled ? $("start") : $("title");
  target.focus();
};
$("jump").onclick = () => {
  $("stage").scrollIntoView({block: "start"});
  ($("expandCode").getAttribute("aria-pressed") === "true" ? $("code") : $("sceneName")).focus();
};
for (const group of ["[data-op]", "[data-backend]", "[data-tab]", "[data-angle]", "[data-output]"]) {
  for (const item of all(group)) item.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key) ||
        event.altKey || event.ctrlKey || event.metaKey) return;
    const list = all(group).filter((el) => !el.hidden && !el.disabled);
    const i = list.indexOf(item), n = list.length;
    if (i < 0) return;
    const next = {ArrowLeft: (i + n - 1) % n, ArrowRight: (i + 1) % n, Home: 0, End: n - 1};
    event.preventDefault();
    list[next[event.key]].focus();
    list[next[event.key]].click();
  });
}
$("start").onclick = start;
$("deferTraining").onclick = () => {
  deferTrainingViews();
  schedule();
  $("cam-high").focus();
};
$("captureFirst").onclick = () => choose("collect", null, op === "render" ? homeEngine : backend);
$("probePlan").onclick = () => {
  const host = backend === "host", variant = $("variant").value, width = $("width").value;
  const rate = $("hz").value, cameras = host ? {} : readCameras();
  choose("doctor");
  $("probe").checked = true;
  $("probeSource").value = host ? ":host" : "";
  $("targetHz").value = host ? "" : rate;
  applyCameras(cameras);
  $("variant").value = variant;
  $("width").value = width;
  schedule();
  $("probe").focus();
};
$("download").onclick = download;
$("refresh").onclick = async () => {
  try {
    await library();
    schedule();
  } catch (e) {
    issue(e.message);
  }
};
$("import").onclick = () => $("file").click();
$("file").onchange = (e) => loadFile(e.target.files[0]);
async function copyText(source, label) {
  const contents = source.textContent;
  const unchanged = () => !studioEvents.signal.aborted && contents === source.textContent && (source !== $("code") || prepared);
  try {
    await navigator.clipboard.writeText(contents);
    if (!unchanged()) return;
    label.textContent = tr("已复制");
  } catch (e) {
    if (!unchanged()) return;
    const r = document.createRange();
    r.selectNodeContents(source);
    getSelection().removeAllRanges();
    getSelection().addRange(r);
    label.textContent = tr("已选中");
  }
  setTimeout(() => label.textContent = tr("复制"), 1500);
}
$("copy").onclick = () => prepared && copyText($("code"), $("copyLabel"));
$("windowInput").onclick=()=>choose("windows",$("source").value);
for (const source of all("#hostHelp code, #micrave code")) {
  const button = mk("button", source.parentElement, tr("复制"), "flat");
  button.setAttribute("aria-label", tr("复制") + " · " + source.textContent);
  button.setAttribute("aria-live", "polite");
  button.onclick = () => copyText(source, button);
}
$("dismiss").onclick = () => visible("job", false);
$("hideViewer").onclick = () => visible("viewer", false);
$("openMicrave").onclick = async () => {
  $("openMicrave").disabled = true;
  visible("micraveStatus", true);
  text("micraveStatus", tr("正在启动桌面监控…"));
  try {
    const {started} = await api("micrave");
    text("micraveStatus", started ? tr("Micrave 已启动。按 P 切换置顶，按 Esc 退出。")
      : tr("Micrave 已在运行。请在桌面或任务栏查看。"));
  } catch (error) {
    if (!studioEvents.signal.aborted) text("micraveStatus", error.message);
  } finally {
    if (!studioEvents.signal.aborted) $("openMicrave").disabled = false;
  }
};
$("exit").onclick = async () => {
  $("exit").disabled = true;
  try {
    await api("close");
    studioEvents.abort();
    projectionObserver.disconnect();
    invalidatePlan();
    projection = null;
    clearTimeout(timer);
    document.body.replaceChildren();
    const b = mk("div", document.body, null, "panel");
    b.id = "studioClosed";
    mk("h2", b, tr("工作台已关闭"));
    mk("p", b, tr("数据仍保存在本机。可以关闭这个标签页。"));
  } catch (e) {
    $("exit").disabled = false;
    issue(e.message);
  }
};
/* TOOLBOX */
languageState = () => {
  try {
    rememberDraft();
    sessionStorage.setItem(
      "s2h-language-switch",
      JSON.stringify({ drafts: [...drafts], tab, op, backend, home:!$("home").hidden, homeEngine,homeTask, hostHelp: $("hostHelp").open,
        budget: [$("reserve").value, $("disk").value] }),
    );
  } catch {}
  return "";
};
(async () => {
  try {
    await library();
    let prev;
    try {
      prev = JSON.parse(sessionStorage.getItem("s2h-language-switch"));
      sessionStorage.removeItem("s2h-language-switch");
    } catch {}
    if (prev?.drafts && Object.hasOwn(backends, prev.backend) && Object.hasOwn(operations, prev.op)) {
      switchSim(prev.homeEngine||"mujoco",prev.homeTask);
      tab = prev.tab;
      for (const [key, draft] of prev.drafts) drafts.set(key, draft);
      [$("reserve").value, $("disk").value] = prev.budget;
      setView(prev.op, null, prev.backend);
      $("hostHelp").open = !!prev.hostHelp;
      if(prev.home) homeMode(true);
    } else if (binding) setView("collect",null,"host");
    else if (modelBinding||stageBinding) {
      switchSim(modelBinding?"mujoco":"isaac");
      $("openBound").click();
    } else {
      setView("collect",null,"cpu");
      homeMode(true);
    }
    await poll();
  } catch (e) {
    issue(e.message);
  } finally {
    for (const el of all("main, nav, #home")) el.inert = false;
    document.querySelector("main")?.removeAttribute("aria-busy");
  }
})();
