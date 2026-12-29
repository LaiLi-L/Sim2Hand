(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const put = (id,value) => { $(id).textContent = value; };
  const payload = JSON.parse($("data").textContent);
  let data;
  const plot = $("path"), curve = $("curve"), slider = $("scrub");
  const views = Array.from(document.querySelectorAll("[data-view]"));
  const xyz = row => row.slice(4,7);
  const mm = m => (1000*m).toFixed(2);
  const speed = v => v==null ? "—" : v.toFixed(3)+" m/s";
  const clamp = (x,lo,hi) => Math.max(lo,Math.min(hi,x));
  const length = (a,b) => Math.hypot(a[4]-b[4],a[5]-b[5],a[6]-b[6]);
  const label = (a,b) => english ? a : b;
  const colors = ["#ff9886","#58d6ca","#8eb5ff"];
  let part,rows,index=0,anchor=null,points,view="3d",yaw=0.6,pitch=0.55;
  let background,axis,positions,extent,unit,limits,chart,gesture;
  let handle,playing=false;
  const against=$("against"), metric=$("metric"), rose="#e3a3ec";
  let other=null,pairs=[],peak=0,matched=0,previousMetric="8";
  const fraction = i => rows.length>1 ? i/(rows.length-1) : 0;
  const at = (d,t) => d.map((n,k)=>n*t[k]).reduce((a,b)=>a+b,0);
  const bounds = list => [Math.min(...list),Math.max(...list)];

  // Join measured samples once, by elapsed simulation time. The tolerance
  // accounts for floating point accumulation across episode resets.
  function compareEpisodes() {
    pairs=Array(rows.length).fill(null);
    let j=0,sum=0;
    matched=0;peak=0;
    const csv=["sample,other_sample,elapsed_s,dx_m,dy_m,dz_m,gap_m"];
    const ref=other.rows;
    for (const [i,row] of rows.entries()) {
      const t=row[3]-rows[0][3];
      while (j<ref.length && ref[j][3]-ref[0][3]<t-1e-7) j++;
      if (j===ref.length) break;
      if (Math.abs(ref[j][3]-ref[0][3]-t)>1e-7) continue;
      const b=ref[j],gap=length(row,b);
      pairs[i]={j,gap};
      if (!matched || gap>pairs[peak].gap) peak=i;
      sum+=gap*gap;matched++;
      csv.push([row[0],b[0],t,row[4]-b[4],row[5]-b[5],row[6]-b[6],gap].join(","));
      j++;
    }
    put("rmse",mm(Math.sqrt(sum/matched))+" mm");
    put("widest",mm(pairs[peak].gap)+" mm");
    $("difference").href="data:text/csv;charset=utf-8,"+encodeURIComponent(csv.join("\r\n")+"\r\n");
    $("difference").download="gap-"+part.id+"-"+other.id+".csv";
  }
  function overlay() {
    stop();
    const wasComparing=Boolean(other);
    other=against.value===""?null:data.segments[Number(against.value)];
    $("gapBadge").hidden=$("pairs").hidden=$("delta").hidden=$("delta").disabled=!other;
    if (other) {
      if (!wasComparing) { previousMetric=metric.value;metric.value="gap"; }
      compareEpisodes();
    } else {
      pairs=[];
      if (metric.value==="gap") metric.value=previousMetric;
      $("difference").removeAttribute("href");
    }
    const all=other?points.concat(other.rows.map(xyz)):points;
    extent=[0,1,2].map(i=>bounds(all.map(p=>p[i])));
    refreshAll();
  }

  function surface(target) {
    const {width:w,height:h}=target.getBoundingClientRect();
    const buffer=document.createElement("canvas");
    const ratio=Math.min(2,devicePixelRatio||1);
    buffer.width=target.width=Math.max(1,Math.round(w*ratio));
    buffer.height=target.height=Math.max(1,Math.round(h*ratio));
    const ctx=buffer.getContext("2d");
    ctx.scale(ratio,ratio);
    ctx.lineCap="round";ctx.lineJoin="round";
    ctx.font="11px system-ui, sans-serif";
    return {w,h,ratio,ctx,buffer};
  }
  function refresh(target,layer) {
    const ctx=target.getContext("2d");
    ctx.setTransform(1,0,0,1,0,0);
    ctx.clearRect(0,0,target.width,target.height);
    ctx.drawImage(layer.buffer,0,0);
    ctx.scale(layer.ratio,layer.ratio);
    ctx.lineCap="round";ctx.lineJoin="round";
    return ctx;
  }
  function stroke(ctx,a,b,color,size=1,dashed=false) {
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
    ctx.strokeStyle=color;ctx.lineWidth=size;
    if(dashed)ctx.setLineDash([4,5]);
    ctx.stroke();ctx.setLineDash([]);
  }
  function dot(ctx,p,r,fill,edge,box=false) {
    ctx.beginPath();
    if(box)ctx.rect(p[0]-r,p[1]-r,r*2,r*2);
    else ctx.arc(...p,r,0,2*Math.PI);
    ctx.fillStyle=fill;ctx.fill();
    if(edge) {ctx.strokeStyle=edge;ctx.lineWidth=1.8;ctx.stroke();}
  }
  function basis() {
    const c=Math.cos(yaw),s=Math.sin(yaw),v=Math.sin(pitch),z=Math.cos(pitch);
    return {xy:[[1,0,0],[0,1,0]],xz:[[1,0,0],[0,0,1]],yz:[[0,1,0],[0,0,1]],
      "3d":[[c,s,0],[-s*v,c*v,z]]}[view];
  }
  function gridSpacing(size) {
    const scale=10**Math.floor(Math.log10(size));
    return [1,2,5,10].find(k=>scale*k>=size)*scale;
  }
  function pathLayer() {
    background=surface(plot);
    const {w,h,ctx}=background, [u,v]=basis();
    const project = p=>[at(u,p),at(v,p)];
    const coords=points.map(project);
    const fit=coords.slice();
    if (view==="3d") for(const [x,y] of points) fit.push(project([x,y,extent[2][0]]));
    if (other) for (const r of other.rows) fit.push(project(xyz(r)));
    const [x1,x2]=bounds(fit.map(p=>p[0])), [y1,y2]=bounds(fit.map(p=>p[1]));
    const scale=Math.min(Math.max(1,w-90)/Math.max(x2-x1,0.01),
                         Math.max(1,h-106)/Math.max(y2-y1,0.01));
    const projectXY=([x,y])=>[w/2+(x-(x1+x2)/2)*scale,h/2-4-(y-(y1+y2)/2)*scale];
    axis=p=>projectXY(project(p));
    positions=coords.map(projectXY);
    const step=gridSpacing(48/scale);
    const stepMM=Number((step*1000).toPrecision(4));
    const [a,b]=view==="xz"?[0,2]:view==="yz"?[1,2]:[0,1];
    const center=extent.map(([lo,hi])=>(lo+hi)/2);
    if (view==="3d") center[2]=extent[2][0];
    const n=Math.ceil(Math.hypot(w,h)/scale/step);
    for(const k of [a,b]){
      const other=k===a?b:a;
      for(let i=-n;i<=n;i++){
        const start=center.slice();
        start[k]=(Math.round(center[k]/step)+i)*step;
        start[other]-=n*step;
        const end=start.slice();end[other]+=2*n*step;
        stroke(ctx,axis(start),axis(end),i%5?"#4a637231":"#5675884d");
      }
    }
    if(view==="3d"){
      ctx.beginPath();
      for(const [x,y] of points)ctx.lineTo(...axis([x,y,center[2]]));
      ctx.lineWidth=3;ctx.strokeStyle="#080e1699";ctx.stroke();
    }
    ctx.beginPath();
    for (const p of positions) ctx.lineTo(...p);
    ctx.strokeStyle="#758ba3";ctx.lineWidth=2.4;ctx.stroke();
    if(other){
      ctx.beginPath();
      for(const row of other.rows)ctx.lineTo(...axis(xyz(row)));
      ctx.lineWidth=2;ctx.strokeStyle=rose;ctx.setLineDash([5,5]);ctx.stroke();ctx.setLineDash([]);
    }
    const lengthPx=step*scale;
    stroke(ctx,[18,32],[18+lengthPx,32],"#b6c3d2");
    for (const x of [18,18+lengthPx]) stroke(ctx,[x,29],[x,35],"#b6c3d2");
    ctx.fillStyle="#c9d4df";ctx.fillText(stepMM+" mm",18,23);
    const origin=[45,h-44];
    for(let i=0;i<3;i++){
      const dx=u[i],dy=-v[i];
      if(Math.hypot(dx,dy)<0.08)continue;
      stroke(ctx,origin,[origin[0]+dx*25,origin[1]+dy*25],colors[i],2);
      ctx.fillStyle=colors[i];ctx.textAlign="center";
      ctx.fillText("XYZ"[i],origin[0]+dx*35,origin[1]+dy*35+4);
    }
    for (const b of views)b.setAttribute("aria-pressed",String(b.dataset.view===view));
  }
  function drawPath() {
    const ctx=refresh(plot,background);
    const p=positions[index];
    if(view==="3d"){
      const [x,y]=points[index];
      const ground=axis([x,y,extent[2][0]]);
      stroke(ctx,p,ground,"#aeb8c9",1,true);dot(ctx,ground,2,"#8d9eba");
    }
    const gradient=ctx.createLinearGradient(0,0,background.w,background.h);
    gradient.addColorStop(0,"#71a1ff");gradient.addColorStop(1,"#56dec1");
    ctx.beginPath();
    for(let k=0;k<=index;k++) ctx.lineTo(...positions[k]);
    ctx.lineWidth=3.5;ctx.strokeStyle=gradient;ctx.stroke();
    if (pairs[index]) {
      const q=axis(xyz(other.rows[pairs[index].j]));
      stroke(ctx,p,q,rose,1.4,true);dot(ctx,q,5,"#182331",rose,true);
    }
    dot(ctx,positions[0],5,"#182331","#8eb5ff");
    dot(ctx,positions.at(-1),4.1,"#182331","#58d6ca",true);
    if(anchor!=null){
      const a=positions[anchor];
      stroke(ctx,a,p,"#f9cb9c",1.5,true);dot(ctx,a,5,"#182331","#f9cb9c");
    }
    dot(ctx,p,13,"#ffae5627");dot(ctx,p,6,"#ffa964","#fff1dc");
  }
  function chartLayer() {
    chart=surface(curve);
    const {w,h,ctx}=chart;
    const column=Number(metric.value);
    const values=metric.value==="gap"?pairs.map(pair=>pair?.gap):rows.map(r=>r[column]);
    const valid=values.filter(x=>x!=null);
    let [lo,hi]=valid.length ? bounds(valid) : [0,0];
    if(column!==6)lo=0;
    unit=column===8?"m/s":"mm";
    const tick=n=>column===8?n.toFixed(3):Number((n*1000).toFixed(2));
    put("high",tick(hi));put("low",tick(lo));
    limits=values.map((x,i)=>[fraction(i)*w,x==null?null:hi>lo?6+(h-12)*(hi-x)/(hi-lo):h/2]);
    for(let j=0;j<=4;j++)stroke(ctx,[0,6+(h-12)*j/4],[w,6+(h-12)*j/4],"#363f4b");
    ctx.beginPath();
    let pen=false;
    for(const [x,y] of limits){
      if(y==null){pen=false;continue;}
      if(pen)ctx.lineTo(x,y);else ctx.moveTo(x,y);
      pen=true;
    }
    ctx.strokeStyle="#8eb5ff";ctx.lineWidth=2;ctx.stroke();
    if(metric.value==="gap" && valid.length<rows.length){
      for(const p of limits)if(p[1]!=null)dot(ctx,p,1.8,"#8eb5ff");
    }else if(valid.length>1) {
      ctx.lineTo(w,h);ctx.lineTo(limits.find(p=>p[1]!=null)[0],h);
      const grad=ctx.createLinearGradient(0,0,0,h);
      grad.addColorStop(0,"#739ff74d");grad.addColorStop(1,"#739ff703");
      ctx.fillStyle=grad;ctx.fill();
    }
  }
  function drawChart() {
    const ctx=refresh(curve,chart);
    const [x,y]=limits[index];
    if(anchor!=null){
      const a=limits[anchor][0];
      ctx.fillStyle="#ebbd781a";ctx.fillRect(a,0,x-a,chart.h);
      stroke(ctx,[a,0],[a,chart.h],"#f9cb9c",1,true);
    }
    stroke(ctx,[x,0],[x,chart.h],"#ffd6ac",1.4);
    if(y!=null)dot(ctx,[x,y],4,"#ffa964","#fff1dc");
  }
  function paint() {
    const row=rows[index], pinned=anchor!=null, first=rows[anchor??0];
    slider.value=index;
    const clock=(row[3]-rows[0][3]).toFixed(3)+" / "+part.duration_s.toFixed(3)+" s";
    put("clock",clock);
    slider.setAttribute("aria-valuetext", tr("采样帧")+" "+row[0]+" · "+clock);
    put("frame",row[0]);put("source",row[2]);put("time",row[3].toFixed(4)+" s");
    put("speed",speed(row[8]));
    if(other){
      const match=pairs[index];
      $("flip").disabled=!match;
      put("otherFrame",match?other.rows[match.j][0]:"—");
      put("gap",match?mm(match.gap)+" mm":"—");
      put("liveGap",$("gap").textContent);
    }
    for(const [i,key] of ["x","y","z"].entries())put(key,mm(row[4+i]));
    put("from",pinned?tr("相对帧")+" "+first[0]:tr("从首帧开始"));
    put("pin",pinned?tr("清除"):tr("设为起点"));
    put("dt",Math.abs(row[3]-first[3]).toFixed(3)+" s");
    put("distance",mm(Math.abs(row[7]-first[7]))+" mm");
    put("straight",mm(length(row,first))+" mm");
    put("total",mm(part.distance_m)+" mm");put("peak",speed(part.peak_speed_m_s));
    $("prev").disabled=index===0;$("next").disabled=index===rows.length-1;
    drawPath();drawChart();
  }
  function decorate() {
    const names={object:"物体",mount:"挂点",body:"刚体",site:"标记点"};
    const engine={mujoco:"MuJoCo",isaac:"Isaac Sim",robosuite:"robosuite"}[data.backend] || data.backend;
    put("kind",engine+"  /  "+tr(names[data.target.kind]));
    put("count",part.samples+label(" samples"," 个采样点"));
    if(other)put("matched",matched+label(" pairs"," 对采样点"));
    put("span",tr("采样帧")+" "+rows[0][0]+" – "+rows.at(-1)[0]);
    put("step",$("metric").selectedOptions[0].textContent+" · "+unit);
    $("play").setAttribute("aria-label",playing?tr("暂停"):tr("播放"));
  }
  function refreshAll() {
    pathLayer();chartLayer();decorate();paint();
  }
  function stop() {
    playing=false;
    cancelAnimationFrame(handle);
    $("play").children[0].hidden=false;$("play").children[1].hidden=true;
    $("play").setAttribute("aria-label",tr("播放"));
  }
  function seek(k) {
    stop();index=clamp(k,0,rows.length-1);paint();
  }
  function toggle() {
    if(playing){stop();return;}
    if(rows.length===1)return;
    if(index===rows.length-1)index=0;
    playing=true;
    $("play").children[0].hidden=true;$("play").children[1].hidden=false;
    $("play").setAttribute("aria-label",tr("暂停"));
    const start=performance.now(), base=rows[index][3];
    paint();
    function tick(now) {
      const t=base+(now-start)/1000;
      let k=index;
      while(k<rows.length-1 && rows[k+1][3]<=t)k++;
      if(k!==index){index=k;paint();}
      if(index===rows.length-1)stop();else handle=requestAnimationFrame(tick);
    }
    handle=requestAnimationFrame(tick);
  }
  function selectPart(n,reference="",sample=null) {
    stop();
    part=data.segments[n];rows=part.rows;points=rows.map(xyz);
    index=sample??(part.distance_m>1e-6?rows.findIndex(r=>r[7]>=part.distance_m/2):Math.floor(rows.length/2));
    while(against.options.length>1)against.remove(1);
    if(rows.length===part.samples) data.segments.forEach((s,i)=>{
      if(i!==n && s.samples===s.rows.length)against.add(new Option(String(s.id),String(i)));
    });
    $("overlay").hidden=against.options.length===1;
    against.value=reference;
    anchor=null;
    $("notice").hidden=rows.length===part.samples && data.total_segments===data.segments.length;
    slider.max=rows.length-1;slider.disabled=$("play").disabled=rows.length===1;
    overlay();
  }
  function setView(next) {
    view=next;yaw=0.6;pitch=0.55;pathLayer();drawPath();
  }
  for(const b of views)b.onclick=()=>setView(b.dataset.view);
  $("reset").onclick=()=>setView("3d");
  $("prev").onclick=()=>seek(index-1);$("next").onclick=()=>seek(index+1);
  $("play").onclick=toggle;
  $("pin").onclick=()=>{stop();anchor=anchor==null?index:null;paint();};
  slider.oninput=()=>seek(Number(slider.value));
  $("metric").onchange=()=>{chartLayer();decorate();drawChart();};
  plot.onpointerdown=e=>{
    if(e.button!==0 || gesture)return;
    plot.setPointerCapture(e.pointerId);
    gesture={id:e.pointerId,x:e.clientX,y:e.clientY,yaw,pitch,moved:false};
  };
  plot.onpointermove=e=>{
    if(gesture?.id!==e.pointerId)return;
    const dx=e.clientX-gesture.x,dy=e.clientY-gesture.y;
    if(!gesture.moved && Math.hypot(dx,dy)<4)return;
    gesture.moved=true;view="3d";yaw=gesture.yaw+dx*0.011;
    pitch=clamp(gesture.pitch+dy*0.009,-1.55,1.55);
    pathLayer();drawPath();
  };
  plot.onpointerup=e=>{
    if(gesture?.id!==e.pointerId)return;
    if(!gesture.moved){
      const rect=plot.getBoundingClientRect();
      let best=Infinity, k=0;
      positions.forEach(([x,y],i)=>{
        const d=Math.hypot(x-e.clientX+rect.left,y-e.clientY+rect.top);
        if(d<best){best=d;k=i;}
      });
      seek(k);
    }
    gesture=null;
  };
  plot.onlostpointercapture=()=>{gesture=null;};
  plot.onkeydown=e=>{
    if(e.key===" "){e.preventDefault();toggle();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();seek(index+(e.key==="ArrowLeft"?-1:1)*(e.shiftKey?10:1));
    }
  };
  const select=$("segment");
  select.onchange=()=>selectPart(Number(select.value));
  against.onchange=overlay;
  $("widest").onclick=()=>seek(peak);
  $("flip").onclick=()=>{
    if(!pairs[index])return;
    const previous=select.value;
    select.value=against.value;
    selectPart(Number(select.value),previous,pairs[index].j);
  };
  function openPath(entry, requested) {
    data=entry;
    select.replaceChildren();
    data.segments.forEach((s,i)=>select.add(new Option(String(s.id),String(i))));
    $("part").hidden=data.total_segments===1;
    put("name",data.target.name);
    const match=data.segments.findIndex(s=>s.rows[0][0]<=requested && requested<=s.rows.at(-1)[0]);
    select.value=String(Math.max(0,match));
    selectPart(Number(select.value));
    if(match>=0)seek(rows.findIndex(r=>r[0]>=requested));
  }
  if (payload.paths) {
    const task=$("task"), ids=Object.keys(payload.paths);
    const embedded=window.parent!==window;
    task.hidden=embedded;
    $("demoActions").hidden=false;
    $("goFrame").hidden=!embedded;
    if(embedded) {
      document.body.classList.add("film");
      $("language").before($("demoActions"));
    }
    for (const id of ids) task.add(new Option(id,id));
    if (ids.includes(fragment?.[3])) task.value=fragment[3];
    function choosePath(requested) {
      openPath(payload.paths[task.value],requested);
      const lines=[data.fields.join(",")];
      for (const s of data.segments) for (const r of s.rows) lines.push(r.join(","));
      $("csv").href="data:text/csv;charset=utf-8,"+encodeURIComponent(lines.join("\r\n")+"\r\n");
      $("csv").download="s2h-"+task.value+"-path.csv";
    }
    task.onchange=()=>choosePath();
    $("goFrame").onclick=()=>{
      stop();
      parent.postMessage({event:"s2h-path-seek",task:task.value,sample:rows[index][0]},"*");
    };
    choosePath(Number(fragment?.[2]));
    if (fragment?.[3]===task.value && fragment[4]) {
      const reference=Array.from(against.options).find(o=>o.text===fragment[4]);
      if (reference) { against.value=reference.value;overlay(); }
    }
  } else openPath(payload,Number(fragment?.[2]));
  new ResizeObserver(refreshAll).observe(plot);
  new ResizeObserver(()=>{chartLayer();drawChart();}).observe(curve);
  document.addEventListener("s2h-language",()=>{decorate();paint();});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
  plot.dataset.ready="true";
})();
