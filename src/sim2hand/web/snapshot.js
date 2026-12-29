(() => {
  const $ = id => document.getElementById(id);
  const packet = JSON.parse($("data").textContent);
  const {frame, layers, x, y} = packet;
  const w = x.length, h = y.length;
  const glist = new Map(frame.geoms.map(item=>[item.geom_id,item]));
  const photo = $("photo");
  const mm = n => (n*1000).toFixed(1);
  const grid = m => m.map(row=>row.map(n=>n.toFixed(4).padStart(9)).join(" ")).join("\n");
  $("intrinsics").textContent=grid(frame.K);
  $("extrinsics").textContent=grid(frame.T_world_camera);
  $("resolution").textContent=frame.resolution.join(" × ");
  photo.style.aspectRatio=w+"/"+h;
  photo.style.maxWidth="min(100%, max(220px, "+(w/h*73)+"dvh))";
  const tabs=document.querySelectorAll("[data-layer]");
  function select(name) {
    $("view").textContent=frame.camera+"  ·  "+tr("采样帧")+" "+frame.frame+"  ·  "+frame.time_s.toFixed(3)+" s";
    for (const button of tabs) button.setAttribute("aria-pressed",button.dataset.layer===name);
    $("layer").src="data:image/png;base64,"+layers[name];
    $("scale").textContent=name==="depth" ? tr("近黄远蓝")+"  ·  "+frame.preview_depth_m.map(v=>v.toFixed(2)).join(" – ")+" m" : "";
  }
  for (const button of tabs) button.onclick=()=>select(button.dataset.layer);
  const modes=["rgb","depth","bodies"];
  const initial=Number(fragment?.[2]||0);
  select(modes[initial]||"rgb");
  document.addEventListener("s2h-language",()=>{
    select(document.querySelector("[data-layer][aria-pressed=true]").dataset.layer);
    if(values) draw();
  });
  let values, current, pins=[];
  function inspect(col,row) {
    const index=row*w+col;
    const z=values.getFloat32(4*index,true);
    const id=values.getInt32(4*(w*h+index),true);
    const g=glist.get(id);
    const u=x[col], v=y[row], K=frame.K;
    const a=(u-K[0][2])*z/K[0][0], b=(v-K[1][2])*z/K[1][1];
    const point=z>0 ? frame.T_world_camera.slice(0,3).map(r=>r[0]*a+r[1]*b+r[2]*z+r[3]) : null;
    return {col,row,u,v,z,id,g,point,left:100*(col+.5)/w,top:100*(row+.5)/h};
  }
  function at(el,p) {
    el.hidden=!p;
    if (!p) return;
    el.style.left=p.left+"%"; el.style.top=p.top+"%";
  }
  function show(p) {
    current=p;
    at($("cursor"),p);
    $("uv").textContent=p.u+", "+p.v;
    $("z").textContent=p.point?mm(p.z)+" mm":"—";
    $("body").textContent=p.g?p.g.body+" · "+p.g.body_id:"—";
    $("geom").textContent=p.g?(p.g.geom ? p.g.geom+" · " : "#")+p.id:"—";
    ["px","py","pz"].forEach((id,i)=>$(id).textContent=p.point?mm(p.point[i]):"—");
    if (pins.length===1) draw();
  }
  function draw() {
    const [first,second]=pins;
    at($("a"),first); at($("b"),second);
    $("clear").disabled=!first;
    const end=second||current;
    const pair=first && end.point;
    $("line").style.display=pair?"":"none";
    if (pair) {
      for (const [n,p] of [[1,first],[2,end]]) {
        $("line").setAttribute("x"+n,p.left);
        $("line").setAttribute("y"+n,p.top);
      }
    }
    const length=pair&&Math.hypot(...first.point.map((n,i)=>n-end.point[i]));
    $("distance").textContent=pair ? mm(length)+" mm" : "—";
    $("hint").textContent=!first ? tr("在图像中选择两个点，测量三维直线距离。") :
      second ? tr("再次选择图像中的点，开始新的测量。") : tr("已选 A 点。选择 B 点完成测量。");
  }
  function pin() {
    if (!current.point) {
      $("hint").textContent=tr("此处没有深度，请选择可见表面。");
      return;
    }
    if (pins.length===2) pins=[];
    pins.push(current);
    draw();
  }
  $("clear").onclick=()=>{ pins=[];draw(); };
  const clamp=(n,size)=>Math.min(size-1,Math.max(0,n));
  function locate(e) {
    const r=photo.getBoundingClientRect();
    const i=Math.floor((e.clientX-r.left)/r.width*w), j=Math.floor((e.clientY-r.top)/r.height*h);
    show(inspect(clamp(i,w),clamp(j,h)));
  }
  async function activate() {
    const compressed=Uint8Array.from(atob(packet.values),c=>c.charCodeAt(0));
    const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate"));
    const buf=await new Response(stream).arrayBuffer();
    if (buf.byteLength!==8*w*h) throw Error("Invalid sample size");
    values=new DataView(buf);
    show(inspect(Math.floor(w/2),Math.floor(h/2)));
    draw();
    photo.onpointermove=e=> { if (e.pointerType!=="touch") locate(e); };
    photo.onclick=e=>{locate(e);pin();};
    photo.onkeydown=e=>{
      if (e.altKey||e.ctrlKey||e.metaKey) return;
      if (e.key==="Enter"||e.key===" ") { e.preventDefault();pin();return; }
      const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if (!delta) return;
      e.preventDefault();
      const step=e.shiftKey?10:1;
      show(inspect(clamp(current.col+step*delta[0],w),clamp(current.row+step*delta[1],h)));
    };
    photo.dataset.ready="true";
  }
  activate().catch(()=>{$("hint").textContent=tr("请用支持 DecompressionStream 的浏览器打开测量工具。");});
})();
