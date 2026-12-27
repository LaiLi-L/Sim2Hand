const $ = (id) => document.getElementById(id);
const d = JSON.parse($("data").textContent);
const put = (id, value) => ($(id).textContent = value);
const make = (tag, container, value, cls) => {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (cls) node.className = cls;
  container.appendChild(node);
  return node;
};
const mib = (v) => (Number.isFinite(v) ? Math.round(v) + " MiB" : "—");
const secs = (v) => (Number.isFinite(v) ? v.toFixed(2) + " s" : "—");
const names = {
  process: tr("创建进程"),
  startup: tr("启动 Kit"),
  empty: tr("载入场景"),
  scene: tr("场景就绪"),
  preview: tr("开启预览"),
  one: tr("一路相机"),
  two: tr("两路相机"),
  three: tr("三路相机"),
  encode: tr("编码写盘"),
  drained: tr("排空队列"),
  closing: tr("退出 Kit"),
  budget_stop: tr("预算拦截"),
};
const name = (key) =>
  Object.hasOwn(names, key) ? names[key] : String(key).replace(/^camera_/, tr("相机数 "));
const stopped = d.status === "budget_stop";
$("status").dataset.stop = String(stopped);
put("status", stopped ? tr("预算拦截") + " · " + name(d.stopped) : tr("已测完"));
put(
  "system",
  [
    d.device.name,
    d.device.total_mib ? mib(d.device.total_mib) : null,
    d.device.driver,
    d.graphics?.toUpperCase(),
    d.kit_version?.split("+")[0],
    d.scene,
  ]
    .filter(Boolean)
    .join("  ·  "),
);
put("peak", mib(d.device_peak_mib));
put("reserve", mib(d.reserve));
put("time", secs(d.duration_s));
if (d.setup) {
  $("setup").hidden = false;
  put("setup", tr("启动探针前的脚本初始化") + "  ·  " + secs(d.setup.duration_s) +
      "  ·  " + tr("整卡采样峰值") + " " + mib(d.setup.device_peak_mib));
}

if (d.pressure) {
  const w = d.pressure, trace = w.trace, svg = $("series");
  const ms = (v) => Number.isFinite(v) ? v.toFixed(2) + " ms" : "—";
  const fmt = (x) => Number(x.toFixed(2));
  $("pressure").hidden = false;
  put("pace", fmt(w.target_hz) + " Hz · " + ms(w.period_ms));
  put("watchScope", w.samples + tr(" 组连续读数") + "  ·  " + tr("渲染产品数") +
    " " + [...new Set(w.product_range)].join(" – ") + "  ·  " + tr("整卡显存") + " / MiB");
  function node(tag, attrs, label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,String(v));
    if(label != null) el.textContent = label;
    svg.appendChild(el);
  }
  const low = Math.max(0,Math.floor(Math.min(...trace)/32 - 1)*32),
    high = Math.ceil(Math.max(...trace)/32 + 1)*32,
    x = i => 55 + 674*i/Math.max(1,trace.length-1),
    y = v => 103 - 90*(v-low)/(high-low);
  for(const v of [low,(low+high)/2,high]) {
    node("text",{x:46,y:y(v)+4,"text-anchor":"end"},v);
    node("line",{x1:55,x2:729,y1:y(v),y2:y(v),stroke:"#e1e5ec"});
  }
  for(const i of new Set([0,Math.floor((trace.length-1)/2),trace.length-1]))
    node("text",{x:x(i),y:121,"text-anchor":"middle"},"#"+(i+1));
  node("polyline",{points:trace.map((v,i)=>x(i)+","+y(v)).join(" "),fill:"none",stroke:"#2555bc","stroke-width":2});
  node("circle",{cx:x(trace.length-1),cy:y(trace.at(-1)),r:3,fill:"#2555bc"});
  const trend = t => t.status === "short" ? tr("窗口过短，未判断趋势") :
    t.status === "rising" ? tr("四段中位数连续上升") : tr("未检出持续上升信号");
  put("pattern", trend(w.device) + (w.device.medians_mib ? "  ·  " +
      w.device.medians_mib.map(Math.round).join(" → ") + " MiB" : ""));
  $("pattern").dataset.risk = String(w.device.status === "rising");
  for (const [key, name] of [["read_ms",tr("渲染与读回")],["encode_ms",tr("JPEG 编码")],
        ["io_ms",tr("文件写入")],["write_ms",tr("编码与写入合计")]]) {
    const row = make("tr",$("latency")), t=w.times[key];
    for(const value of [name,ms(t.mean),ms(t.p50),ms(t.p95)]) make("td",row,value);
  }
  const hints = {
    products: tr("相机配置不变时渲染产品数量增加。检查重置后是否重复创建传感器。"),
    growth: tr("在空闲设备上重复测量，排查未释放的 GPU 张量、纹理和渲染产品。"),
    encoding: tr("编码与写入的平均耗时超过采样周期，主要耗时在 JPEG 编码。"),
    disk: tr("编码与写入的平均耗时超过采样周期，优先测试更快的本地磁盘。"),
    cadence: tr("整组同步读写耗时超过实时目标。保留实时输入，将训练专用视角延后生成。")
  };
  for(const k of w.codes) make("li",$("findings"),hints[k]);
  if(d.writer) {
    const a = d.writer;
    $("writer").hidden = false;
    put("writerStats", tr("状态队列峰值") + " " + a.peak_frames + " / " + a.frame_limit + "  ·  " +
        fmt(a.peak_bytes / 1024) + " / " + fmt(a.byte_limit / 1024) + " KiB  ·  " +
        (a.waits == null ? tr("旧版本未单列背压等待") :
          tr("等待次数") + " " + a.waits + "  ·  " + tr("最长等待") + " " + ms(1000*a.max_wait_s)));
    const t = d.capture_memory;
    put("captureTrend", t.status === "unavailable" ? tr("缺少原采集时段的本机遥测") :
      tr("采集时段") + " " + secs(t.span_s) + "  ·  " + trend(t));
    if(a.waits > 0) make("li",$("findings"),tr("原采集曾等待状态写入。检查磁盘速度与在途帧上限。"));
  }
}

const bound = Math.max(1, ...d.stages.map((x) => Math.max(x.settled, x.peak || 0))) * 1.04;
const percentage = (v) => Math.max(0, Math.min(100, (100 * v) / bound)) + "%";
const buttons = d.stages.map((v, i) => {
  const button = make("button", $("bars"), null, "entry");
  make("span", button, name(v.stage));
  const bar = make("span", button, null, "track");
  make("b", bar).style.width = percentage(v.settled);
  if (v.peak != null) make("i", bar).style.left = percentage(v.peak);
  make("strong", button, mib(v.settled));
  button.onclick = () => select(i);
  return button;
});
function select(i) {
  const row = d.stages[i];
  buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
  put("stage", name(row.stage));
  put("delta", (row.delta > 0 ? "+" : "") + mib(row.delta));
  put("localPeak", mib(row.peak));
  put("free", mib(row.free));
  put("products", row.products);
  put("tick", row.tick);
  put("views", row.ids.length ? row.ids.join(" · ") : tr("当前没有训练相机。"));
  languageState = () => String(i);
}
let active = d.stages.findIndex((x) => x.stage === "encode");
if (stopped || active < 0) active = d.stages.length - 1;
else active = Math.max(0, active - 1);
const saved = Number(fragment?.[2]);
select(Number.isInteger(saved) && saved >= 0 && saved < d.stages.length ? saved : active);
const suggestions = {
  preview: tr("手动控制时保留预览。纯脚本任务可用 minimal 关闭视口，再测一次。"),
  one: tr("先在独立进程中测试单路相机，再决定是否增加相机。"),
  more: tr("仅供训练的相机可改为逐路离线生成。策略和操作员依赖的视角保持实时。"),
  encode: tr("检查磁盘空间和编码速度，限制等待写盘的图像数量。"),
  scene: tr("先检查基础场景、纹理和其他进程的显存占用。"),
};
put("advice", Object.hasOwn(suggestions, d.focus) ? suggestions[d.focus] : suggestions.more);
if (d.gate) {
  $("gate").hidden = false;
  const g = d.gate;
  put(
    "gate",
    g.disk < g.disk_limit
      ? tr("磁盘可用量低于预留值。")
      : tr("升档前可用显存 ") +
          mib(g.free) +
          tr("，预留与上一步增量合计 ") +
          mib(d.reserve + g.margin) +
          (english ? "." : "。"),
  );
}
for (const c of d.cameras) {
  const card = make("div", $("cameras"), null, "view");
  const heading = make("div", card, null, "row");
  make("code", heading, c.id);
  make("small", heading, c.live ? tr("实时") : tr("延迟")).dataset.live = String(c.live);
  make("p", card, c.size.join(" × ") + "  ·  " + c.consumers.join(", "));
}
for (const p of d.phases) {
  const row = make("tr", $("history"));
  for (const value of [name(p.stage), secs(p.wall_s), p.n, mib(p.peak_mib), mib(p.tail_mib)])
    make("td", row, value);
}
put(
  "sampling",
  tr("目标采样间隔 ") +
    d.target_ms +
    " ms  ·  " +
    tr("最长间隔 ") +
    Math.round(d.max_gap_ms) +
    " ms  ·  " +
    tr("估计漏采 ") +
    d.estimated_missed,
);
