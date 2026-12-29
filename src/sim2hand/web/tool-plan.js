// Present the same validated simulation plan for the form, CLI and Python views.
function toolPlan(info) {
  const r=info.recipe, p=info.plan, kind=p.backend;
  for (const id of ["toggleTiming","timing","distribution","framing","emptyPlan","views","reference","drawing","previewWarning"]) visible(id,false);
  visible("toolStage",true);
  text("chip",op==="extract"?r.format.toUpperCase():op==="trace"&&!["isaac","mujoco"].includes(kind)?kind.toUpperCase():simLabel(kind));
  text("summary",operations[op][0]);
  text("explanation",$("toolHelp").textContent);
  const stats=$("stats"), stage=$("toolStage");
  stats.replaceChildren();stage.replaceChildren();
  const add=(title,value)=>{const node=mk("div",stats);mk("small",node,title);mk("b",node,value);};
  if (op==="windows") {
    text("sceneName",r.source);
    text("chip","CPU");
    add(r.image_history?tr("历史帧数"):tr("历史步数"),r.history);
    add(tr("预测步数"),r.horizon);
    if (r.image_history) add(tr("采样方式"),tr("逐帧"));
    else add(tr("最少连续步数"),r.history+r.horizon-1);
    const hint=mk("div",stage,null,"filesPreview");
    for (const [label,count,sign] of [[tr("观测"),r.history,"−"],[tr("动作"),r.horizon,"+"]]) {
      const row=mk("div",hint);
      mk("span",row,label);
      const unit=r.image_history && sign==="−" ? "f" : "t";
      const edge=unit+" "+sign+" "+(count-1);
      mk("code",row,count===1?unit:sign==="−"?edge+" … "+unit:unit+" … "+edge);
    }
    mk("p",hint,r.image_history?tr("动作 t 紧跟采样帧 f。"):tr("在执行动作 t 之前读取观测 t。"));
    mk("p",hint,r.holdout==null?tr("全部用于训练"):tr("验证回合")+" · "+r.holdout);
    if (r.out) mk("p",hint,"windows.npz  ·  windows.json");
    text("explanation",r.out?tr("保存观测、动作、原始行号和帧索引。图像留在原文件中。"):tr("预览样本数量和张量形状，不创建目录。"));
    return;
  }
  if (r.steps) add(tr("控制步数"),r.steps);
  if (r.record_hz) add(tr("状态采样率"),r.record_hz+" Hz");
  if (p.controls) add(tr("指令"),p.controls);
  if (p.samples) add(tr("状态样本"),p.samples);
  if (p.views) text("explanation",tr("离线渲染机位")+" · "+p.views.join(" → ")+" · "+r.width+" px");
  if (op==="scene") add(tr("图像宽度"),r.width+" px");
  if (op==="example") {
    text("chip",p.suite);
    text("explanation",operations[op][1]);
    add(tr("回合数"),p.episodes);
    add(tr("状态采样率"),p.record_hz+" Hz");
    if (r.images) add(tr("相机"),r.camera || 2);
    else add(tr("图像"),0);
  }
  if (op==="extract") {
    if (r.video) add(tr("回合数"),p.segments);
    else add(tr("数据表"),2);
    if (p.media_views) add(tr("相机"),p.media_views.length);
  }
  if (op==="snapshot") add(tr("采样帧"),r.frame);
  if (op==="trace"||op==="contacts") add(tr("回合数"),p.segments);
  if (op==="check") add(tr("仿真器"),"MuJoCo");
  const task=r.task||r.variant;
  text("sceneName",taskNames[task]||p.model||p.stage||r.source||"MuJoCo");
  const photo=task && $(task+"Image");
  if (photo) {
    const image=mk("img",stage);
    image.src=photo.src;image.alt=photo.alt;
    visible("reference",true);
  } else {
    const hint=mk("div",stage,null,"filesPreview");
    if (op==="contacts") {
      mk("h2",hint,p.method==="sample"?tr("法向力之和")+" > "+r.min_force+" N"
        :p.method==="substep"?tr("物理步标记 · 120 Hz"):tr("控制区间标记 · 60 Hz"));
      mk("p",hint,p.method==="sample"?tr("用录制时的 MuJoCo 模型还原每个采样点。"):tr("直接读取指令中的接触标记，无需启动 Isaac Sim。"));
      mk("p",hint,"index.html  ·  ticks.csv  ·  contacts.csv  ·  windows.csv  ·  contacts.json");
    } else if (op==="trace") {
      mk("h2",hint,$("traceTarget").selectedOptions[0].textContent);
      mk("p",hint,tr("世界坐标 · 路程 · 速度"));
      mk("p",hint,"index.html  ·  path.csv  ·  trace.json"+(r.camera?"  ·  trace.mp4":""));
    } else if (op==="snapshot") {
      mk("h2",hint,r.camera+" · "+p.resolution.join(" × "));
      mk("p",hint,"RGB · "+tr("轴向深度")+" · "+tr("刚体"));
      mk("p",hint,"index.html  ·  frame.npz  ·  frame.json"+(r.cloud?"  ·  cloud.ply":""));
    } else if (op==="extract" && p.media_views) {
      const count=p.media_views.length;
      hint.classList.add("exportPreview");
      mk("h2",hint,r.out);
      const row=(key,value)=>{
        const line=mk("div",hint);
        mk("code",line,key);
        mk("strong",line,value);
      };
      if (r.video) {
        row("MP4 · "+p.record_hz+" fps", (count*p.segments).toLocaleString());
        mk("small",hint,p.media_views.join("  ·  "));
      }
      if (r.images) row("JPEG", (count*p.samples).toLocaleString());
      mk("p",hint,(r.format==="csv"?"commands.csv  ·  samples.csv":"trajectory.npz")+"  ·  columns.json");
      if (r.video) mk("p",hint,tr("打开 index.html，按采样行逐帧查看视频。"),"openFilm");
    } else if (op==="extract"||op==="replay") {
      const commands=mk("div",hint);
      mk("code",commands,op==="extract"&&r.format==="csv"?"commands.csv":"commands");
      mk("strong",commands,p.controls.toLocaleString());
      const samples=mk("div",hint);
      mk("code",samples,op==="extract"&&r.format==="csv"?"samples.csv":"samples");
      mk("strong",samples,p.samples.toLocaleString());
      if (op==="extract") mk("p",hint,r.format==="npz"?"columns.json  ·  trajectory.npz":"columns.json");
      else mk("p",hint,r.mode==="action"?"action-replay.json":"state-replay.json");
    } else {
      mk("h2",hint,p.model||p.stage||"MuJoCo");
      mk("p",hint,op==="scene"?"scene.json  ·  cameras.json":$("toolHelp").textContent);
    }
  }
}

function controlFor(source,engine,recipe) {
  const csv=items.find(entry=>entry.name===source);
  const selected=recipe?.model_sha256 || (csv?.example==="mjcf"&&modelBinding) ?
    {model_sha256:recipe?.model_sha256||modelBinding?.sha256} :
    engine==="isaac"?{variant:recipe?.variant||csv?.example||"desk"}:{task:recipe?.task||csv?.example||"push"};
  const options={schema,operation:"controls",backend:engine,...selected,source,out:cleanName("trajectory")};
  if (recipe?.keyframe || csv?.keyframe) options.keyframe=recipe?.keyframe||csv.keyframe;
  if (recipe?.width) options.width=recipe.width;
  setView("controls",source,engine,options);
}

function displayToolResult(j,follow) {
  const r=j.result,d=r.tool,op=r.operation,options=j.recipe;
  visible("toolResult",true);
  const details=$("toolResult");
  details.replaceChildren();
  function action(label,fn) { mk("button",follow,label,"actionLink").onclick=fn; }
  const summary=[];
  text("jobTitle",r.episode||tr("环境检查"));
  if (op==="example") {
    text("jobTitle",taskNames[d.task]+" · "+r.episode);
    summary.push(tr("指令")+" "+d.controls,tr("状态样本")+" "+d.samples,d.images+" RGB");
    if (d.episode_return!=null) summary.push(tr("累计奖励")+" "+d.episode_return.toFixed(2));
    if (d.episodes) summary.push(tr("达标回合")+" "+d.episodes.filter(e=>e.reached).length+"/"+d.episodes.length);
    summary.push("transitions.npz");
    action(tr("查看报告"),()=>showReport(r));
    action(tr("打开轨迹图"),()=>showReport(r,"path_view"));
    action(tr("提取数据"),()=>choose("extract",r.episode+(d.images?"/rgb":"/state"),"mujoco"));
    action(tr("切分训练样本"),()=>restoreRecipe({
      schema,operation:"windows",source:r.episode+"/transitions.npz",
      ...(d.images ? {frames:r.episode+"/rgb",image_history:true} : {})
    }));
    action(tr("渲染相机"),()=>choose("render",r.episode+"/state","mujoco"));
    action(tr("单帧测量"),()=>choose("snapshot",r.episode+"/state","mujoco"));
    action(tr("接触时间线"),()=>choose("contacts",r.episode+"/state","mujoco"));
  } else if (op==="scene") {
    const labels={
      bodies:tr("刚体"),joints:tr("关节"),actuators:tr("执行器"),
      cameras:tr("相机"),sites:tr("定位点"),sensors:tr("传感器"),
      keyframes:tr("关键帧"),articulations:tr("关节系统"),
    };
    for (const k of ["joints","actuators","cameras","sensors"]) if (d.counts[k]!=null) summary.push(labels[k]+" "+d.counts[k]);
    if (d.fields.physics_dt) summary.push((d.fields.physics_dt*1000).toFixed(3)+" ms");
    if (d.fields.up_axis) summary.push(d.fields.up_axis+" ↑");
    if (d.fields.meters_per_unit) summary.push(d.fields.meters_per_unit+" m/unit");
    const previews=Object.entries(d.previews||{});
    if (previews.length) {
      const grid=mk("div",details,null,"toolThumbs");
      for (const [id,jpeg] of previews) {
        const figure=mk("figure",grid);
        const img=mk("img",figure);
        img.src="data:image/jpeg;base64,"+jpeg;img.alt=id;
        mk("figcaption",figure,id);
      }
    }
    const panel=mk("details",details);
    mk("summary",panel,tr("查看场景清单"));
    const list=mk("div",panel,null,"sceneList");
    for (const key of ["joints","actuators","cameras","bodies","sites","keyframes","articulations","sensors"]) {
      const values=d.entries[key];
      if (!values?.length) continue;
      const col=mk("div",list);
      mk("h3",col,labels[key]+" · "+d.counts[key]);
      for (const value of values) {
        const row=mk("div",col,null,"row");
        mk("code",row,value.id||value.name||String(value));
        const count=value.resolution?.join(" × ")||value.range?.map(x=>Number(x.toPrecision(5))).join(" … ")||value.unit||value.type||value.joint;
        if (count) mk("small",row,count);
      }
      if (values.length<d.counts[key]) mk("small",col,"… scene.json");
    }
    if (d.counts.actuators) action(tr("使用控制表"),()=>controlFor(r.episode,r.backend,options));
    if (d.counts.actuators && r.backend==="mujoco") action(tr("设置执行器目标"),()=>{
      const next={...options,operation:"controls",out:cleanName("motion")};
      delete next.preview;
      setView("controls",null,"mujoco",next);
    });
    if (options.stage_sha256) {
      if (binding) {
        action(tr("运行本机脚本")+" · "+binding.name,()=>choose("collect",null,"host"));
      } else {
        const how=mk("details",details,null,"hostHelp");
        mk("summary",how,tr("接入自己的脚本"));
        mk("p",how,tr("用下面的命令生成示例。在自己的脚本里加载已检查的 USD，参考示例中的 record() 接入录制。"));
        mk("code",mk("div",how,null,"command"),"s2h init --out quickstart");
        mk("p",how,tr("将 my_scene.py 换成你的脚本路径，再打开工作台。"));
        mk("code",mk("div",how,null,"command"),"s2h ui --host my_scene.py");
      }
    } else if (d.counts.actuators) action(tr("采集轨迹"),()=>{
      const next={...options,operation:"collect",out:cleanName("trajectory")};
      delete next.preview;
      if (r.backend==="mujoco") setView("collect",null,"mujoco",next);
      else if (options.variant==="tower") setView("controls",null,"isaac",{variant:"tower",width:options.width});
      else {
        choose("collect",null,"isaac");
        $("variant").value=options.variant;
        $("width").value=options.width;
        $("steps").value=sceneSteps();
        defaultOutput();schedule();
      }
    });
  } else if (op==="contacts") {
    summary.push(tr("时间点")+" "+d.ticks,tr("接触区间")+" "+d.windows,"windows.csv");
    action(tr("打开时间线"),()=>showReport(r));
    if (items.some(x=>x.name===options.source && x.targets))
      action(tr("运动轨迹"),()=>choose("trace",options.source,tabFor(r.backend)));
  } else if (op==="trace") {
    summary.push(d.target.name,tr("状态样本")+" "+d.samples,(d.distance_m*1000).toFixed(2)+" mm","path.csv");
    if (d.camera) summary.push("trace.mp4");
    action(tr("打开轨迹图"),()=>showReport(r));
    action(tr("提取数据"),()=>choose("extract",options.source,tabFor(r.backend)));
  } else if (op==="snapshot") {
    summary.push(d.camera,tr("采样帧")+" "+d.frame,d.time_s.toFixed(3)+" s",d.resolution.join(" × "));
    if (d.cloud) summary.push(d.points.toLocaleString()+" "+tr("个点"));
    action(tr("打开测量图"),()=>showReport(r));
    action(tr("渲染完整轨迹"),()=>choose("render",options.source,"mujoco"));
  } else if (op==="windows") {
    text("jobTitle",options.out||tr("样本预览"));
    summary.push(options.source,tr("训练")+" "+d.train,tr("验证")+" "+d.evaluation,
      tr("观测")+" "+d.observation_shape.join(" × "),tr("动作")+" "+d.action_shape.join(" × "),...d.files);
    const rows=mk("div",details,null,"windowEpisodes");
    const heldOut=new Set(d.evaluation_episodes);
    const eligible=d.episodes.filter(e=>e.windows>0);
    const editable=eligible.length>1 && eligible.every(e=>Number.isSafeInteger(e.id));
    for (const e of d.episodes) {
      const line=mk("div",rows,null,"row");
      mk("code",line,tr("回合")+" "+e.id);
      mk("span",line,tr("指令")+" "+e.rows+" · "+tr("样本")+" "+e.windows);
      const selected=heldOut.has(e.id);
      if (selected) mk("b",line,tr("验证"));
      if (editable && e.windows && (selected || heldOut.size < eligible.length-1)) {
        mk("button",line,selected ? tr("移回训练集") : tr("用作验证"),"flat").onclick=()=>{
          const next=new Set(heldOut);
          if (selected) next.delete(e.id); else next.add(e.id);
          const ids=[...next].sort((a,b)=>a-b).join(",");
          restoreRecipe({...options,holdout:ids||undefined,out:undefined});
        };
      }
    }
    if (!options.out)
      action(tr("准备保存"),()=>restoreRecipe({...options,out:cleanName("windows")}));
  } else if (op==="extract") {
    if (options.format==="npz")
      action(tr("切分训练样本"),()=>choose("windows",r.episode+"/trajectory.npz"));
    if (options.video) {
      summary.push(d.files.filter(name=>name.endsWith(".mp4")).length+" MP4",r.episode+"/index.html");
    } else summary.push(...d.files,d.metadata);
    if (options.images && d.cameras?.length) summary.push(d.cameras.length*d.samples+" JPEG");
  } else if (op==="check") {
    summary.push("MuJoCo "+d.version,Number((d.timestep*1000).toPrecision(5))+" ms","nq "+d.nq,"nv "+d.nv,"nu "+d.nu,d.cameras.join(", "));
    action(tr("场景与相机"),()=>choose("scene",null,"mujoco"));
  } else if (op==="replay") {
    $("job").classList.toggle("attention",!d.passed);
    text("jobTitle",d.passed?tr("回放验证通过"):tr("回放出现偏差"));
    summary.push(r.episode,options.mode+"-replay.json");
    if (d.commands||d.controls) summary.push(tr("指令")+" "+(d.commands||d.controls));
    if (d.restored) summary.push(tr("已还原")+" "+d.restored);
    if (d.max_abs_qpos_error!=null) summary.push("max |Δq| "+Number(d.max_abs_qpos_error.toPrecision(5)));
    if (d.first_divergent_row!=null) summary.push(tr("首次偏差行")+" "+d.first_divergent_row);
    action(tr("数据检查"),()=>choose("inspect",options.source));
  }
  text("jobBody",summary.filter(Boolean).join("  ·  "));
}

function homeEvents() {
  $("homeBtn").onclick=()=>{homeMode(true);$("homeTitle").focus();};
  $("exampleLaunch").onclick=openTask;
  $("exampleCPU").onclick=$("toolCPU").onclick=()=>choose("collect",null,"cpu");
  $("openRecipe").onclick=()=>$("file").click();
  $("openBound").onclick=()=>{
    const key=homeEngine==="mujoco"?"model_sha256":"stage_sha256";
    const file=homeEngine==="mujoco"?modelBinding:stageBinding;
    setView("scene",null,homeEngine,{[key]:file.sha256});
  };
  $("homeRefresh").onclick=async()=>{
    try {await library();visible("homeError",false);}
    catch(e){if(!studioEvents.signal.aborted)issue(e.message);}
  };
  $("copyConnect").onclick=()=>copyText($("connectCode"),$("connectStatus"));
  for(const b of all("[data-engine]")) b.onclick=()=>switchSim(b.dataset.engine);
  const dialog=$("taskDialog");
  $("copyPip").onclick=()=>copyText($("suitePip"),$("pipStatus"));
  for (const btn of all("[data-suite-tab]")) btn.onclick=()=>browseGroup(btn.dataset.suiteTab);
  for(const task of [...taskOrder("mujoco"),...taskOrder("isaac"),...suiteTasks.keys()]) {
    if (task==="bench") continue;
    const item=mk("button",$("taskGallery"));
    item.dataset.example=task;
    const poster=mk("img",item);
    if (suiteTasks.has(task)) $(task+"Image").alt=taskNames[task];
    poster.src=$(task+"Image").src;
    poster.alt="";
    mk("span",item,taskNames[task]);
    mk("small",item,(suiteTasks.get(task)?.suite||simLabel(taskEngine(task)))+" · "+task);
    item.onclick=()=>{switchSim(taskEngine(task),task);dialog.close();};
  }
  const search=$("findTask");
  const clear=()=>{search.value="";findExamples();};
  search.oninput=()=>{findExamples();dialog.scrollTop=0;};
  search.onkeydown=e=>{
    if (e.isComposing) return;
    if (e.key==="Escape" && search.value) { e.preventDefault(); clear(); }
    if (e.key==="Enter" && search.value.trim()) {
      e.preventDefault();
      dialog.querySelector("[data-example]:not([hidden])")?.click();
    }
  };
  $("clearFind").onclick=()=>{clear();search.focus();};
  dialog.addEventListener("close",()=>{if (!dialog.open) clear();},{signal:studioEvents.signal});
  $("browseTasks").onclick=()=>{
    clear();
    dialog.showModal();
    const current=dialog.querySelector('[data-example][aria-pressed="true"]');
    current?.focus();
    current?.scrollIntoView({block:"nearest"});
  };
  document.addEventListener("keydown",e=>{
    if (e.key!=="/" || e.altKey || e.metaKey || e.ctrlKey || e.isComposing ||
        $("home").hidden || e.target.matches("input,textarea,select,[contenteditable]") ||
        (!dialog.open && document.querySelector("dialog[open]"))) return;
    e.preventDefault();
    if (!dialog.open) $("browseTasks").click();
    search.focus();search.select();
  }, {signal:studioEvents.signal});
  $("dismissTasks").onclick=()=>dialog.close();
  dialog.addEventListener("click", event=>{
    if (event.target!==dialog) return;
    const {left,right,top,bottom}=dialog.getBoundingClientRect();
    if (event.clientX<left || event.clientX>right || event.clientY<top || event.clientY>bottom) dialog.close();
  });
  function stepTask(delta) {
    const tasks=groupTasks(homeEngine,taskGroup(homeTask));
    switchSim(homeEngine,tasks[(tasks.indexOf(homeTask)+tasks.length+delta)%tasks.length]);
  }
  $("previousTask").onclick=()=>stepTask(-1);
  $("nextTask").onclick=()=>stepTask(1);
  for(const b of all("[data-tool-engine]")) b.onclick=()=>{if (b.dataset.toolEngine!==backend) setView(op,null,b.dataset.toolEngine);};
  for(const b of all("[data-tool]")) b.onclick=()=>{
    let task=b.dataset.tool;
    if (task==="diagnostics") task=homeEngine==="mujoco"?"check":"doctor";
    const source=items.find(x=>(task==="render"?canDraw(x):task==="replay"?x.replayable:false) && x.kind===homeEngine);
    choose(task,source?.name,homeEngine);
  };
  $("createTable").onclick=()=>{
    const current=toolRequest();
    const config={width:current.width};
    for(const k of ["task","variant","model_sha256","keyframe"]) if(current[k]) config[k]=current[k];
    setView("scene",null,backend,config);
  };
  $("newTarget").onclick=()=>{addTarget();schedule();};
  $("makeWindows").onclick=()=>choose("windows",windowRecording(selectedFile()));
  $("measureFrame").onclick=()=>choose("snapshot",$("source").value,"mujoco");
  $("trackPath").onclick=()=>choose("trace",$("source").value,tabFor(items.find(x=>x.name===$("source").value)?.kind));
  $("viewContacts").onclick=()=>{
    const item=items.find(x=>x.name===$("source").value);
    choose("contacts",item.name,item.contact==="sample"?"mujoco":"isaac");
  };
  $("backToRender").onclick=()=>choose("render",$("toolSource").value,"mujoco");
  $("toolFields").oninput=e=>{
    if (op==="windows" && e.target.id==="toolSource") {
      $("windowHoldout").value="";
      $("windowSave").checked=false;
      $("imageHistory").checked=false;
      windowFrames();
    }
    if (op==="trace" && e.target.id==="toolSource") traceFields();
    if (op==="contacts" && e.target.id==="toolSource") contactFields();
    if (op==="extract" && e.target.id==="toolSource") {
      $("extractImages").checked=$("extractVideo").checked=false;
      exportFields();
    }
    if (op==="snapshot") {
      if(e.target.id==="toolSource") snapshotFields();
      if(e.target.id==="frameSlider") $("snapshotFrame").value=e.target.value;
      if(e.target.id==="snapshotFrame") $("frameSlider").value=e.target.value;
    }
    if (e.target.id==="toolTask") {
      if (op==="collect") captureFields();
      if (op==="example") {suiteViews();text("pipStatus","");}
      if (op==="controls") toolSourceList($("toolTask").value==="tower"?"":undefined);
      setMotionDefaults();
      $("mjKey").value="";
      resetTargets();
    }
    updateToolFields();
    if (["toolSource","toolTask"].includes(e.target.id)) defaultOutput();
  };
}
homeEvents();
