const data = JSON.parse(document.getElementById("data").textContent);
if (data.operation === "export_check") {
  document.querySelector("h1").textContent = tr("LeRobot 数据配对预检未通过");
  document.querySelector("footer").textContent = tr("未写入数据集。可单独检查原始录制。");
}
document.getElementById("source").textContent = data.source;
document.getElementById("errors").textContent = data.errors.join("\n");
document.getElementById("advice").textContent = tr(data.next);
if(data.location) {
  const a = data.location;
  document.getElementById("context").hidden = false;
  document.getElementById("position").textContent =
    [a.stream, a.camera, a.field, "#" + a.row].filter(Boolean).join("  /  ");
  function add(parent, tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    parent.appendChild(node);
    return node;
  }
  const fmt = (x) => typeof x === "number" ? Number(x.toPrecision(8)) : String(x);
  const vector = (x) => Array.isArray(x) ? x.map(fmt).join("  ") :
    x && typeof x === "object" ? "["+x.start+"… / "+x.size+"] "+x.values.map(fmt).join("  ") : fmt(x);
  const rows = document.getElementById("rows");
  if (!data.context?.length) add(rows,"p",tr("相邻记录无法安全读取。"));
  for(const r of data.context || []) {
    const card = add(rows,"article");
    card.dataset.focus = String(r.focus);
    add(card,"h3","#"+r.row + (r.focus ? "  ·  " + tr("首次检出") : ""));
    const photos=add(card,"div");
    photos.className = "photos";
    for(const [name,bytes] of Object.entries(data.thumbnails?.[r.row] || {})){
      const fig=add(photos,"figure"), image=add(fig,"img");
      image.src="data:image/jpeg;base64,"+bytes;
      image.alt=name;
      add(fig,"figcaption",name);
    }
    const dl=add(card,"dl");
    for (const [key,value] of Object.entries(r.values)) {
      add(dl,"dt",key);
      add(dl,"dd",vector(value));
    }
  }
}
