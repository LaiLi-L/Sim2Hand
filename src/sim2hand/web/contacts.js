(() => {
  const $ = id => document.getElementById(id);
  const put = (id, label) => { $(id).textContent = label; };
  const payload = JSON.parse($("data").textContent);
  const demo = !!payload.contacts, embedded = demo && window.parent !== window;
  const task = $("task"), segment = $("segment"), scrub = $("scrub");
  let data, part, lanes, selected, index, frames, loads;
  const time = x => x.toFixed(4) + " s";
  const forces = x => Number(x.toPrecision(4)) + " N";
  const span = (a,b) => a === b ? time(a) : a.toFixed(4) + " – " + time(b);
  const palette = ["#74b7fa", "#60d8c4", "#ffb577", "#ac9dff", "#d4d978"];
  const label = lane => lane.pair.join(" · ");
  const table = () => part.bins[index];
  const isPeak = () => loads && selected?.peak > 0;
  const cursor = () => (index + 0.5) / part.bins.length;

  function draw(lane) {
    const canvas = lane.canvas;
    if (lane.button.hidden || !canvas.clientWidth) return;
    const ratio = Math.min(3, devicePixelRatio || 1);
    const w = canvas.width = Math.round(canvas.clientWidth * ratio);
    const h = canvas.height = Math.round(canvas.clientHeight * ratio);
    const ctx = canvas.getContext("2d"), step = w / lane.values.length;
    ctx.fillStyle = lane.color;
    const pad = 6 * ratio, total = h - pad * 2;
    // Each signal has its own vertical scale. Preserve the largest value per pixel.
    lane.values.forEach((v,i) => {
      if (!v) return;
      const height = loads ? Math.max(3 * ratio, total * v / lane.peak) : total;
      const x = Math.floor(i * step);
      ctx.fillRect(x,h-pad-height,Math.max(1, Math.ceil((i+1)*step)-x),height);
    });
  }
  const resize = new ResizeObserver(() => lanes.forEach(draw));

  function inspect() {
    const [t,end,source,stop,step] = table();
    put("clock", span(t,end));
    put("source", source + (source!==stop ? " – "+stop : step ? " / "+step : ""));
    $("lanes").style.setProperty("--cursor", (100 * cursor()) + "%");
    scrub.value = index;
    scrub.setAttribute("aria-valuetext", span(t,end));
    const value = selected?.values[index] || 0;
    const normal = value || !data.threshold_n ? forces(value) : "≤ " + data.threshold_n + " N";
    put("value", !selected ? "—" : loads ? normal : tr(value ? "接触" : "分离"));
    $("value").classList.toggle("active",value > 0);
    $("prev").disabled = !selected?.edges.some(i => i < index);
    $("next").disabled = !selected?.edges.some(i => i > index);
    $("detail").hidden = !selected;
    $("maximum").hidden = !isPeak();
    $("peak").hidden = !loads;
    $("peak").disabled = !isPeak() || selected.at === index;
    if (selected) {
      const window = selected.spans.find(([a,b]) => a <= index && index <= b);
      let next = window || selected.spans.find(([a]) => a > index);
      if (!next && selected.spans.length) next = selected.spans.at(-1);
      put("spanLabel", tr(!next ? "本回合" : window ? "所在接触区间" : next[0] > index ? "下次接触" : "上次接触"));
      put("window", next ? span(part.bins[next[0]][0],part.bins[next[1]][1]) : tr("无接触记录"));
      if (isPeak()) put("max", forces(selected.peak) + "  ·  " + span(part.bins[selected.at][0],part.bins[selected.at][1]));
    }
    if (embedded) {
      const nearest = frames.reduce((best,x) => Math.abs(x[1]-t) < Math.abs(best[1]-t) ? x : best);
      const diff = (nearest[1]-t)*1000;
      $("goFrame").dataset.sample = nearest[0];
      put("nearest", tr("最近帧")+" "+nearest[0]+(Math.abs(diff)>0.05 ? "  ·  "+(diff>0?"+":"")+diff.toFixed(1)+" ms" : ""));
    }
  }
  function describe() {
    const subtitle = {
      sample:"按保存的状态还原",
      substep:"物理步标记 · 120 Hz",
      interval:"控制区间标记 · 60 Hz",
    };
    put("mode", (loads ? "MuJoCo" : "Isaac Sim")+"  /  "+tr(subtitle[data.method]));
    put("title", selected ? label(selected) : tr("接触时间线"));
    put("measured", loads ? tr(part.width > 1 ? "区间峰值" : "法向力之和") : tr("传感器"));
    put("total", part.ticks+" "+tr(loads?"帧":data.method==="substep"?"物理步":"指令"));
    put("spans", part.windows);
    put("start", time(part.bins[0][0]));
    put("end", time(part.bins.at(-1)[1]));
    $("empty").hidden = !!selected;
    put("empty",tr(lanes.length ? "没有匹配的对象" : "本回合没有超过阈值的接触。"));
    put("note", loads
      ? tr("每行显示两个物体间所有接触点的法向力之和。各行按自身峰值缩放。仅统计已保存的采样帧，阈值为")+" > "+data.threshold_n+" N"+(english?".":"。")
      : data.method==="substep" ? tr("每条指令包含两个物理步，分别记录接触力是否超过 0.01 N。指令行后的数字表示第几个物理步。L 和 R 分别表示左右机械臂。")
      : tr("每条指令包含两个物理步。任一步接触力超过 0.01 N 即点亮对应区间，时间标在该指令末端。"));
    const notes = [];
    if (part.width>1) notes.push(tr("长录制按区间显示。每格保留该区间的最大值，连续高亮可能包含短暂断开。"));
    if (part.channels>lanes.length || data.total_segments>data.segments.length)
      notes.push(tr("此处显示部分通道或回合。"));
    if (notes.length) notes.push(tr("完整记录见导出目录中的 CSV。"));
    $("notice").hidden=!notes.length;
    put("notice", notes.join(" "));
    inspect();
  }
  function select(lane) {
    selected = lane;
    lanes.forEach(l => l.button.setAttribute("aria-pressed", String(l===selected)));
    describe();
  }
  function seek(i) {
    index = Math.max(0,Math.min(i,part.bins.length-1));
    inspect();
  }
  function build(lane,k) {
    const values = lane.values;
    const peak = Math.max(...values), at = values.indexOf(peak);
    const edges = [], spans = [];
    values.forEach((v,i) => {
      if (Boolean(v)!==Boolean(values[i-1])) edges.push(i);
      if (v && !values[i-1]) spans.push([i,i]);
      else if (v) spans.at(-1)[1] = i;
    });
    const button = document.createElement("button");
    button.className="lane";
    const name=document.createElement("span");
    button.title=label(lane);
    button.setAttribute("aria-label",button.title);
    if (button.title.length<=14) name.textContent=button.title;
    else {
      for(const item of lane.pair) {
        const line=document.createElement("span");
        line.textContent=item;
        name.append(line);
      }
    }
    const track=document.createElement("div");
    track.className="track";
    const canvas=document.createElement("canvas");
    canvas.setAttribute("aria-hidden","true");
    track.append(canvas);
    button.append(name,track);
    $("lanes").append(button);
    const entry = {...lane,button,canvas,peak,at,edges,spans,color:palette[k % palette.length]};
    button.onclick = () => select(entry);
    function point(e) {
      const rect = track.getBoundingClientRect();
      seek(Math.floor((e.clientX - rect.left) / rect.width * values.length));
    }
    track.onpointerdown = e => {
      if (e.button!==0) return;
      select(entry);
      track.setPointerCapture(e.pointerId);
      point(e);
    };
    track.onpointermove = e => { if (track.hasPointerCapture(e.pointerId)) point(e); };
    button.onkeydown = e => {
      if (e.key==="ArrowLeft" || e.key==="ArrowRight") {
        e.preventDefault();
        select(entry);
        seek(index+(e.key==="ArrowRight"?1:-1));
      }
    };
    resize.observe(canvas);
    return entry;
  }
  function choosePart(requested) {
    part = data.segments[Number(segment.value)];
    frames = part.frames;
    scrub.max = part.bins.length - 1;
    $("query").value="";
    resize.disconnect();
    $("lanes").replaceChildren();
    lanes = part.lanes.map(build);
    $("filter").hidden = lanes.length < 12;
    const move = lanes.find(l => l.spans.length && !l.values[0]) || lanes.find(l => l.edges.length>1) || lanes[0];
    const frame = frames?.find(x=>x[0]===requested);
    index = frame ? frame[1] : (move?.spans[0]?.[0] ?? 0);
    // Gallery data stores [film index, timeline index] pairs.
    if (frames) frames = frames.map(([i,k])=>[i,part.bins[k][0]]);
    select(move);
  }
  function open(entry,requested) {
    data = entry;
    loads = data.method==="sample";
    segment.replaceChildren();
    data.segments.forEach((s,i)=>segment.add(new Option(String(s.id),String(i))));
    $("part").hidden = data.segments.length===1;
    segment.value=String(Math.max(0,data.segments.findIndex(s=>s.frames?.some(x=>x[0]===requested))));
    choosePart(requested);
  }

  $("prev").onclick = () => seek(selected.edges.filter(i => i < index).at(-1));
  $("next").onclick = () => seek(selected.edges.find(i => i > index));
  $("peak").onclick = () => seek(selected.at);
  $("query").oninput = () => {
    const query = $("query").value.toLowerCase().trim();
    for (const lane of lanes) lane.button.hidden = !label(lane).toLowerCase().includes(query);
    select(selected && !selected.button.hidden ? selected : lanes.find(l=>!l.button.hidden));
  };
  scrub.oninput = () => seek(Number(scrub.value));
  segment.onchange = () => choosePart();
  document.addEventListener("s2h-language",describe);
  if (demo) {
    task.hidden=embedded;
    const ids=Object.keys(payload.contacts);
    for (const id of ids) task.add(new Option(id,id));
    if (ids.includes(fragment?.[3])) task.value=fragment[3];
    $("goFrame").hidden=!embedded;
    $("goFrame").onclick=()=>parent.postMessage({event:"s2h-contact-seek",task:task.value,sample:Number($("goFrame").dataset.sample)},"*");
    task.onchange=()=>open(payload.contacts[task.value]);
    open(payload.contacts[task.value],Number(fragment?.[2]));
  } else open(payload);
  $("lanes").dataset.ready="true";
})();
