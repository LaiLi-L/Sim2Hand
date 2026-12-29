// Studio's start page and simulator tools share the editor, plan and job runner.
const taskNames = {
  push: tr("推物入圈"),
  insert: tr("转向插装"),
  catch: tr("三色接球"),
  dial: tr("顺时针旋转表盘"),
  tilt: tr("双轴倾斜迷宫"),
  relay: tr("多米诺连锁"),
  reach: tr("触达目标"),
  flight: tr("穿环降落"),
  slalom: tr("差速小车绕桩"),
  crane: tr("吊车防摆"),
  orbit: tr("滚珠循迹"),
  flywheel: tr("反作用轮倒立摆"),
  "Reacher-v5": tr("四次触达"),
  "InvertedDoublePendulum-v5": tr("双倒立摆"),
  "Swimmer-v5": tr("三节游泳器"),
  "FetchPickAndPlace-v4": tr("抓取抬升"),
  "FetchSlide-v4": tr("击打滑盘"),
  "FetchPush-v4": tr("贴面推块"),
  "FetchReach-v4": tr("空间触达"),
  "HandReach-v3": tr("拇指对指"),
  "ball_in_cup-catch": tr("绳球入杯"),
  "finger-spin": tr("指尖拨轮"),
  "cheetah-run": tr("猎豹步态"),
  "fish-swim": tr("游鱼追踪"),
  Stack: tr("方块堆叠"),
  TwoArmLift: tr("协同抬升"),
  PickPlaceCan: tr("易拉罐分拣"),
  panda: tr("双臂交接"),
  tower: tr("双臂交接叠放"),
  desk: tr("桌面抓放"),
  bench: tr("侧视工位"),
};
const suiteGuide = {
  Stack: tr("将橙色方块叠到绿色方块上。用腕部相机观察松爪时的位置。"),
  TwoArmLift: tr("两台 Panda 同时抓住把手，向上提起容器。观察两臂配合时的锅体轨迹。"),
  PickPlaceCan: tr("抓起易拉罐，放入指定料格。比较夹爪打开前后的罐体高度。"),
  "Reacher-v5": tr("机械臂依次触达四个目标。每个回合结束时，检查指尖到目标的距离。"),
  "InvertedDoublePendulum-v5": tr("小车左右移动时，观察两根摆杆如何保持直立。"),
  "Swimmer-v5": tr("两个关节错峰摆动。对比固定视角和跟拍视角，观察躯干前进的距离。"),
  "FetchPickAndPlace-v4": tr("让夹爪拿起方块，比较物体位置与三维目标。"),
  "FetchSlide-v4": tr("机械臂击打滑盘。观察脱离接触后滑盘继续运动的距离。"),
  "FetchPush-v4": tr("沿桌面推送方块。切换到桌边视角检查接触。"),
  "FetchReach-v4": tr("沿平滑轨迹移动夹爪，对比末端位置与目标。"),
  "HandReach-v3": tr("控制 20 个输入，使拇指与另一根手指相对。跟踪拇指尖的路径。"),
  "ball_in_cup-catch": tr("移动杯子接住绳球。对照球心轨迹和每步奖励。"),
  "finger-spin": tr("用指尖拨动转轮。查看转轮标记点的速度变化。"),
  "cheetah-run": tr("用六个电机驱动前后两条腿。跟踪前脚，观察连续步幅。"),
  "fish-swim": tr("摆动鱼尾并调整鱼鳍，游向目标。对比侧面和俯视视角。"),
};
const simLabel = engine => engine === "isaac" ? "Isaac Sim" : "MuJoCo";
const dataItem = x => !["csv","scene","tables","windows","diagnosis","replay","snapshot","trace","contacts"].includes(x.kind);
const recorded = x => dataItem(x) && !["native","compat"].includes(x.kind);
const canDraw = x => !!x?.cameras?.length;
const toolOps = {
  example: [tr("任务示例"),tr("录制状态、动作和奖励，验证回放并绘制三维轨迹。"),tr("运行示例")],
  scene: [tr("场景与相机"),tr("保存场景清单和相机配置。内置任务还会生成可编辑的控制表。"),tr("读取场景")],
  controls: [tr("运动控制"),tr("按列名对齐执行器，每行执行一次控制并记录结果。"),tr("运行并记录")],
  replay: [tr("回放验证"),tr("从分段起点执行每条指令，比较回放和录制的位置。"),tr("开始回放")],
  snapshot: [tr("单帧测量"),tr("还原一帧录制，生成彩色图、轴向深度和物体标注。在图像中选择两点测量三维距离。"),tr("生成测量图")],
  contacts: [tr("接触时间线"),tr("查看接触对象、接触和分离的时刻，并导出 CSV。"),tr("生成时间线")],
  trace: [tr("运动轨迹"),tr("拖动三维轨迹查看运动过程，选择两帧比较路程和直线距离。"),tr("生成轨迹图")],
  extract: [tr("提取数据"),tr("指令表保留完整控制频率。采样表通过 source 列对应执行过的指令。"),tr("保存数据")],
  windows: [tr("切分训练样本"),tr("每条样本只用同一回合的连续步骤。预览只读取文件。"),tr("预览切分结果")],
  check: [tr("环境检查"),tr("检查当前环境、模型步长和相机配置。"),tr("检查 MuJoCo")],
};
Object.assign(operations,toolOps);
let homeEngine = "mujoco", homeTask = "push", mjAvailable = false;
let modelBinding = null, stageBinding = null, taskViews = {};
const isTool = () => Object.hasOwn(toolOps,op) || (op==="collect" && backend==="mujoco");
const tabFor = (engine) => engine === "isaac" || engine === "host" ? "isaac" : "mujoco";
const taskOrder = engine => engine === "isaac" ? ["panda","tower","desk","bench"] :
  ["push","insert","slalom","flight","tilt","dial","catch","crane","orbit","flywheel","relay","reach"];
const hasFeedback = task => ["slalom","flight","crane","orbit","flywheel"].includes(task);
function setMotionDefaults(recipe) {
  const feedback=hasFeedback($("toolTask").value);
  $("motionSteps").value=recipe?.steps??(feedback?250:80);
  $("motionHz").value=recipe?.record_hz??(currentModel()?"":backend==="isaac"?5:feedback?25:20);
}
const matchTask = (task,engine) => task !== "bench" && taskOrder(engine).includes(task);
const suiteTasks = new Map(all("img[data-suite]").map(image=>[image.dataset.task,image.dataset]));
const taskGroup = task => suiteTasks.get(task)?.suite || "native";
function groupTasks(engine,group) {
  return group==="native" ? taskOrder(engine).filter(t=>matchTask(t,engine)) :
    [...suiteTasks.keys()].filter(t=>taskGroup(t)===group);
}
function browseGroup(group) {
  buttons("[data-suite-tab]","suiteTab",group);
  const tasks = groupTasks(homeEngine,group);
  $("taskGallery").classList.toggle("short",tasks.length===3 || tasks.length===5);
  for (const b of all("[data-example]")) b.hidden=!tasks.includes(b.dataset.example);
  if ($("findTask").value) findExamples();
}
const taskTerms = JSON.parse($("taskIndex").textContent);
const taskEngine = task => taskOrder("isaac").includes(task) ? "isaac" : "mujoco";
const taskWord = value => value.normalize("NFKC").toLowerCase().replace(/[-_/]+/g,"");
function findExamples() {
  const words = taskWord($("findTask").value).trim().split(/\s+/).filter(Boolean);
  visible("taskMatches",words.length>0);
  visible("exampleGroups",!words.length && homeEngine==="mujoco");
  $("taskGallery").classList.toggle("searching",!!words.length);
  text("taskDialogTitle",words.length ? tr("搜索所有示例") : simLabel(homeEngine)+" · "+tr("浏览示例"));
  if (!words.length) {
    $("findTask").value="";
    browseGroup(taskGroup(homeTask));
    return;
  }
  let count=0;
  for (const card of all("[data-example]")) {
    const id=card.dataset.example;
    const key=taskWord(taskTerms[id]+" "+taskNames[id]);
    card.hidden=!words.every(word=>key.includes(word));
    if (!card.hidden) count++;
  }
  $("taskGallery").classList.toggle("short",count>0 && count<=3);
  text("found", count ? tr("匹配的示例")+" · "+count : tr("没有匹配的示例。试试 Panda、无人机或 wrist。"));
}
const eligibleTool = file => op==="controls" ? file.kind==="csv" || file.controls :
  op==="contacts" ? !!file.contact :
  op==="trace" ? !!file.targets :
  op==="snapshot" ? file.kind==="mujoco" && canDraw(file) :
  op==="replay" ? file.replayable : recorded(file);
const hasTable = () => op === "controls" && (backend === "isaac" || $("controlMode").value === "csv");
const selectedFile = () => items.find(x=>x.name===$("toolSource").value);
const currentModel = () => $("toolTask").value===":model";
const externalScene = () => $("toolTask").value===":stage";
const readyToRun = () => !!prepared && !prepared.plan.encoder_missing && !toolNeedsMJ();
const toolNeedsMJ = () => prepared?.plan?.requirements ? !!prepared.plan.requirements.missing.length :
  !mjAvailable && (op==="replay" ? selectedFile()?.kind==="mujoco" :
  op==="contacts" ? selectedFile()?.contact==="sample" :
  op==="extract" ? directExport() :
  op==="trace" ? traceUsesModel() :
  (op!=="windows" && isTool() && backend==="mujoco"));

function homeMode(on) {
  visible("home",on);
  document.querySelector("main").hidden=on;
  $("homeBtn").classList.toggle("on",on);
  $("homeBtn").setAttribute("aria-pressed",String(on));
  document.body.classList.toggle("atHome",on);
  if (on) {
    stopPoints();
    visible("viewer",false);
    buttons("[data-op]","op","");
    updateHome();
    window.scrollTo(0,0);
  }
}
function switchSim(engine,task) {
  homeEngine = engine;
  const native = engine==="mujoco";
  homeTask = matchTask(task,engine) || (native && suiteTasks.has(task)) ? task : taskOrder(engine)[0];
  const suite = suiteTasks.get(homeTask);
  const group = taskGroup(homeTask);
  buttons("[data-engine]","engine",engine);
  buttons("[data-example]","example",homeTask);
  for (const btn of all("[data-example]")) {
    visible(btn.dataset.example+"Image",btn.dataset.example===homeTask);
  }
  visible("exampleGroups",native);
  browseGroup(group);
  const tasks=groupTasks(engine,group);
  text("taskCount",(tasks.indexOf(homeTask)+1)+" / "+tasks.length);
  text("taskDialogTitle",simLabel(engine)+" · "+tr("浏览示例"));
  text("exampleTitle",taskNames[homeTask]);
  text("exampleMeta",suite ? suite.suite+"  ·  "+suite.rate+" Hz" :
    native ? (hasFeedback(homeTask)?"MuJoCo  ·  50 Hz  ·  5 s":"MuJoCo  ·  20 Hz  ·  4 s") : "Isaac Sim  ·  60 Hz  ·  "+ (homeTask==="desk"?"7 s":"20 s"));
  text("motionHint",native ? tr("设置目标或导入控制表") : tr("加载关节目标控制表"));
  text("renderHint",native ? tr("多视角图像、深度与点云") : tr("选择视角，生成逐帧图像"));
  text("diagTitle",native ? tr("环境检查") : tr("显存优化"));
  text("diagHint",native ? tr("检查环境与模型步长") : tr("测量相机显存并选择运行方式"));
  const file = native ? modelBinding : stageBinding;
  text("connectHeading",file ? file.name : tr("接入自己的场景"));
  text("connectHint",native ? tr("绑定本地 MJCF，在工作台中检查、控制和录制。")
    : tr("检查 USD 场景，或用 --host 接入已有采集脚本。"));
  text("connectCode",native ? "s2h ui --model robot.xml" : "s2h ui --scene robot.usd");
  visible("openBound",!!file);
  visible("nativeNotice",native && !mjAvailable);
}
function updateHome() {
  switchSim(homeEngine,homeTask);
  text("homePath",$("root").textContent);
  $("homePath").title = root;
  const recent = $("recent");
  recent.replaceChildren();
  const rows = items.filter(x=>dataItem(x) || x.kind==="diagnosis" || x.controls || x.kind==="csv").slice(0,5);
  if (!rows.length) {
    const hint=mk("div",recent,null,"noData");
    mk("span",hint,tr("录制的轨迹和渲染结果会显示在这里。"));
    mk("button",hint,tr("CPU 快速体验"),"flat").onclick=()=>choose("collect",null,"cpu");
  }
  for (const item of rows) {
    const row=mk("div",recent,null,"homeRow");
    const jump=mk("button",row,item.name,"flat");
    jump.title=item.name;
    jump.onclick=()=>openItem(item);
    mk("small",row,({isaac:"Isaac Sim",mujoco:"MuJoCo",robosuite:"robosuite",scene:"CSV",rgb:"RGB"})[item.kind] || item.kind.toUpperCase());
    const links=mk("div",row,null,"homeLinks");
    if (canDraw(item)) mk("button",links,tr("渲染"),"flat").onclick=()=>choose("render",item.name);
    if (item.replayable) mk("button",links,tr("回放"),"flat").onclick=()=>choose("replay",item.name,tabFor(item.kind));
    if (item.targets) mk("button",links,tr("轨迹"),"flat").onclick=()=>choose("trace",item.name,tabFor(item.kind));
    else mk("button",links,item.kind==="scene"||item.kind==="csv"?tr("控制"):tr("检查"),"flat").onclick=jump.onclick;
    if (item.contact) mk("button",links,tr("接触"),"flat").onclick=()=>choose("contacts",item.name,item.contact==="sample"?"mujoco":"isaac");
  }
}
function openItem(item) {
  if (item.kind==="diagnosis") { choose("doctor",null,"isaac");openDiagnosis(item.name); }
  else if (item.kind==="scene" && item.backend) controlFor(item.name,item.backend);
  else if (item.kind==="csv" || item.kind==="scene") choose("controls",item.name,homeEngine);
  else if (dataItem(item)) choose("inspect",item.name);
}
function openTask() {
  const engine=homeEngine, task=homeTask;
  if (suiteTasks.has(task)) {
    setView("example",null,"mujoco",{task,seed:1,images:true});
    return;
  }
  if (task==="tower") {
    setView("controls",null,"isaac",{variant:"tower",record_hz:5});
    $("toolSource").value="";
    defaultOutput();schedule();
    return;
  }
  choose("collect",null,engine);
  if (engine==="mujoco") {
    $("toolTask").value=task;
    setMotionDefaults();
    $("toolStateOnly").checked=false;
    $("toolWidth").value="320";
    captureFields();
    updateToolFields();
  } else {
    $("variant").value=task;
    $("steps").value=sceneSteps();
    $("hz").value=5;
    $("savePreview").checked=false;
    $("width").value="320";
    applyCameras({});
  }
  defaultOutput();
  schedule();
}
const transitionFile = name => name.split("/").at(-1)==="transitions.npz";
function windowSources() {
  return items.flatMap(x=>[
    ...(x.window_file ? [{name:x.window_file,kind:"NPZ"}] : []),
    ...(recorded(x) || x.kind==="rgb" ? [x] : [])
  ]);
}
function windowRecording(source) {
  return source?.name;
}
function windowFrames(previous) {
  const el=$("windowFrames");
  el.replaceChildren();
  mk("option",el,tr("不配对")).value="";
  for (const item of windowSources().filter(x=>!transitionFile(x.name)))
    mk("option",el,item.name).value=item.name;
  if (previous && [...el.options].some(x=>x.value===previous)) el.value=previous;
}
function toolSourceList(name) {
  const el=$("toolSource"), previous=name??el.value;
  el.replaceChildren();
  const tower=op==="controls" && backend==="isaac" && $("toolTask").value==="tower";
  if (tower) mk("option",el,tr("内置叠放轨迹")).value="";
  const sources=op==="windows"?windowSources():items.filter(eligibleTool);
  for (const item of sources) mk("option",el,item.name+" · "+item.kind.toUpperCase()).value=item.name;
  if (!el.options.length) mk("option",el,tr("暂无可用数据")).value="";
  if ([...el.options].some(x=>x.value===previous)) el.value=previous;
}
function addTarget(name="",value="") {
  const row=mk("div",$("targetRows"),null,"targetRow");
  const controls=currentModel()?modelBinding?.inputs?.actuators:null;
  const key=mk(controls?"select":"input",row);
  key.setAttribute("aria-label",tr("执行器名称"));
  if (controls) {
    const used=new Set(all("#targetRows select").map(s=>s.value));
    for (const entry of controls) mk("option",key,entry.name).value=entry.name;
    key.value=name||controls.find(entry=>!used.has(entry.name))?.name||"";
  } else {
    key.type="text";key.placeholder=tr("执行器名称");key.value=name;
  }
  const v=mk("input",row);
  v.type="number";v.step="any";v.placeholder=tr("目标值");
  v.setAttribute("aria-label",v.placeholder);
  v.value=value;
  const remove=mk("button",row,"×","flat");
  remove.setAttribute("aria-label",tr("删除目标"));
  remove.onclick=()=>{row.remove();targetCount();schedule();};
  if (controls) {
    const note = mk("small",row,null,"targetRange");
    key.onchange=()=>{
      const limits=controls[key.selectedIndex]?.limits;
      note.hidden=!limits;
      note.textContent=limits?tr("输入范围")+"  "+limits.join(" … "):"";
      if (limits) {v.min=limits[0];v.max=limits[1];}
      else {v.removeAttribute("min");v.removeAttribute("max");}
    };
    key.onchange();
  }
  targetCount();
}
function targetCount() {
  $("newTarget").disabled=currentModel()&&$("targetRows").childElementCount>=(modelBinding?.inputs?.actuators.length||0);
}
function resetTargets(entries) {
  $("targetRows").replaceChildren();
  targetCount();
  if (entries) for (const [k,v] of Object.entries(entries)) addTarget(k,v);
  else if (currentModel()) addTarget();
  else if ($("toolTask").value==="tilt") {addTarget("roll",0.18);addTarget("pitch",0.21);}
  else if ($("toolTask").value==="relay") addTarget("stroke",0.094);
  else if ($("toolTask").value==="insert") {addTarget("x",0.308);addTarget("yaw",1.57);}
  else if ($("toolTask").value==="catch") {addTarget("tray",-0.105);addTarget("gate0",0.065);}
  else if ($("toolTask").value==="slalom") {addTarget("left_rate",4);addTarget("right_rate",6);}
  else if ($("toolTask").value==="flight") {
    for(const rotor of ["front_left","front_right","rear_left","rear_right"]) addTarget(rotor+"_thrust",0.31);
  }
  else if ($("toolTask").value==="crane") addTarget("lift_target",0.22);
  else if ($("toolTask").value==="orbit") {addTarget("roll",0.015);addTarget("pitch",-0.01);}
  else if ($("toolTask").value==="flywheel") addTarget("torque",0.005);
  else {addTarget("shoulder",0.42);addTarget("elbow",1.3);}
}
function suiteViews(recipe) {
  const select=$("suiteCamera");
  select.replaceChildren();
  mk("option",select,tr("两个视角")).value="";
  for (const name of suiteTasks.get($("toolTask").value).views.split(","))
    mk("option",select,name).value=name;
  select.value=recipe?.camera||"";
}
function setupTool(source,recipe) {
  const native=backend==="mujoco";
  const select=$("toolTask");
  select.replaceChildren();
  if (op==="example") {
    const groups=new Map();
    for(const [key,item] of suiteTasks) {
      if (!groups.has(item.suite)) {
        const group=mk("optgroup",select);
        group.label=item.suite;
        groups.set(item.suite,group);
      }
      mk("option",groups.get(item.suite),taskNames[key]+" · "+key).value=key;
    }
  } else {
    for(const k of taskOrder(backend)) mk("option",select,taskNames[k]).value=k;
    if (native && modelBinding) mk("option",select,modelBinding.name).value=":model";
  }
  if (!native && stageBinding && op==="scene") mk("option",select,stageBinding.name).value=":stage";
  const bound=recipe?.model_sha256 ? ":model" : recipe?.stage_sha256 ? ":stage" : null;
  const task=bound || recipe?.variant || recipe?.task || (matchTask(homeTask,backend)?homeTask:taskOrder(backend)[0]);
  if ([...select.options].some(x=>x.value===task)) select.value=task;
  $("toolWidth").value=recipe?.width||320;
  setMotionDefaults(recipe);
  $("mjKey").replaceChildren();
  mk("option",$("mjKey"),tr("使用模型的默认姿态")).value="";
  for(const name of modelBinding?.inputs?.keyframes||[]) mk("option",$("mjKey"),name).value=name;
  $("mjKey").value=recipe?.keyframe||"";
  $("toolStateOnly").checked=!!recipe?.state_only;
  if (op==="example") {
    $("suiteSeed").value=recipe?.seed??1;
    $("toolStateOnly").checked=recipe?.images===false;
    suiteViews(recipe);
    text("pipStatus","");
  }
  $("toolPreview").checked=!!recipe?.preview;
  $("tableFormat").value=recipe?.format||"npz";
  $("extractImages").checked=!!recipe?.images;
  $("extractVideo").checked=!!recipe?.video;
  $("controlMode").value=source || recipe?.source || !native ? "csv" : "targets";
  $("replayMode").value=recipe?.mode||"action";
  toolSourceList(source||recipe?.source||($("toolTask").value==="tower"?"":undefined));
  if(op==="snapshot") snapshotFields(recipe);
  if(op==="extract") exportFields(recipe);
  if(op==="collect") captureFields(recipe);
  if(op==="windows") {
    $("windowHistory").value=recipe?.history??3;
    $("windowHorizon").value=recipe?.horizon??8;
    $("windowHoldout").value=recipe?.holdout??"";
    $("imageHistory").checked=!!recipe?.image_history;
    $("windowSave").checked=!!recipe?.out;
    windowFrames(recipe?.frames);
  }
  if(op==="trace") traceFields(recipe);
  if(op==="contacts") contactFields(recipe);
  resetTargets(recipe?.targets);
  updateToolFields();
}
const traceKind = () => $("traceTarget").selectedOptions[0]?.dataset.kind;
const traceUsesModel = () => ["body","site"].includes(traceKind());
function exportViews() {
  const item=selectedFile();
  return item?.kind==="rgb" ? item.streams||[] : item?.kind==="mujoco" ? (item.cameras||[]).map(c=>c.id) : [];
}
function directExport() {
  return selectedFile()?.kind==="mujoco" && exportViews().length>0 && ($("extractImages").checked||$("extractVideo").checked);
}
const checkedCameras = id => all("#"+id+" input:checked").map(el=>el.value);
function restoreOrder(group,selected) {
  const boxes=[...group.querySelectorAll("input")];
  for(const el of boxes) el.checked=selected.includes(el.value);
  for(const name of [...selected].reverse()) {
    const box=boxes.find(el=>el.value===name);
    if(box) group.prepend(box.closest(".orderRow"));
  }
  updateOrder(group);
}
function updateOrder(group) {
  const rows=group.querySelectorAll(".orderRow");
  rows.forEach((row,index)=>{
    row.querySelector(".earlier").disabled=!index;
    row.querySelector(".later").disabled=index===rows.length-1;
  });
}
function cameraOrder(group) {
  const rows=[...group.children];
  if (!rows.length) return;
  for (const row of rows) {
    row.classList.add("orderRow");
    const name=row.querySelector("input").value;
    for (const [key,icon,label] of [["earlier","↑",tr("上移")],["later","↓",tr("下移")]]) {
      const button=mk("button",row,icon,"flat "+key);
      button.title=label+" · "+name;
      button.setAttribute("aria-label",button.title);
      button.hidden=rows.length===1;
      button.onclick=()=>{
        const up=key==="earlier";
        if(up) row.previousElementSibling.before(row);
        else row.nextElementSibling.after(row);
        updateOrder(group);
        (button.disabled?row.querySelector("input"):button).focus();
        schedule();
      };
    }
  }
  updateOrder(group);
  if (rows.length===1) return;
  const tools=mk("div",group,null,"orderTools");
  for(const [label,first] of [[tr("全部机位"),false],[tr("仅第一路"),true]])
    mk("button",tools,label,"flat").onclick=()=>{
      group.querySelectorAll("input").forEach((el,i)=>el.checked=!first||i===0);
      schedule();
    };
}
function orderedViews(group,views,selected) {
  group.replaceChildren();
  for(const id of views) {
    const row=mk("div",group);
    const line=mk("label",row,null,"check");
    const box=mk("input",line);
    box.type="checkbox";
    box.value=id;
    box.checked=true;
    line.append(document.createTextNode(id));
  }
  cameraOrder(group);
  if (selected) restoreOrder(group,selected);
}
function exportFields(recipe) {
  orderedViews($("exportCameras"),exportViews(),recipe?.cameras);
}
function captureFields(recipe) {
  orderedViews($("captureCameras"),taskViews[$("toolTask").value]||[],recipe?.cameras);
}
function segmentFields(segment,recipe) {
  segment.replaceChildren();
  mk("option",segment,tr("全部回合")).value="";
  for (const id of selectedFile()?.segments || []) mk("option",segment,String(id)).value=id;
  segment.value=recipe?.segment??"";
}
function contactFields(recipe) {
  segmentFields($("contactSegment"),recipe);
  $("minForce").value=recipe?.min_force??0;
}
function traceFields(recipe) {
  const file=selectedFile(), target=$("traceTarget"), segment=$("traceSegment"), camera=$("traceCamera");
  const names={object:tr("物体"),mount:tr("挂点"),body:english?"Body":"刚体",site:english?"Site":"定位点"};
  target.replaceChildren();camera.replaceChildren();
  for (const [kind,label] of Object.entries(names)) {
    for (const name of file?.targets?.[kind] || []) {
      const choice=mk("option",target,label+" · "+name);
      choice.value=name;
      choice.dataset.kind=kind;
      if (recipe?.[kind]===name) choice.selected=true;
    }
  }
  if (!target.options.length) mk("option",target,tr("暂无可用数据")).value="";
  segmentFields(segment,recipe);
  mk("option",camera,tr("仅保存轨迹图与数据")).value="";
  for (const id of file?.trace_views || []) mk("option",camera,id).value=id;
  if (recipe?.camera) camera.value=recipe.camera;
  $("traceTail").value=recipe?.tail??50;
}
function snapshotFields(recipe) {
  const file=selectedFile(), select=$("snapshotCamera");
  const last=Math.max(0,(file?.samples||1)-1);
  select.replaceChildren();
  for (const v of file?.cameras||[]) mk("option",select,v.id+" · "+v.resolution.join(" × ")).value=v.id;
  if (recipe?.camera) select.value=recipe.camera;
  $("pointCloud").checked=!!recipe?.cloud;
  for (const id of ["frameSlider","snapshotFrame"]) {
    $(id).max=last;
    $(id).value=recipe?.frame??Math.round(last/2);
  }
  text("frameLimits",file?tr("帧号范围")+" 0 – "+last:tr("请先录制带相机的轨迹"));
}
function updateToolFields() {
  if (!isTool()) return;
  const native=backend==="mujoco", control=op==="controls", action=control||op==="collect";
  const source=selectedFile(), picker=hasTable()||["replay","extract","windows","snapshot","trace","contacts"].includes(op);
  buttons("[data-tool-engine]","toolEngine",backend);
  visible("simSwitch",control||op==="scene");
  const example=op==="example";
  visible("toolExample",action||example||op==="scene"||(op==="check"&&!!modelBinding));
  visible("suiteFields",example);
  visible("suiteViews",example&&!$("toolStateOnly").checked);
  visible("toolSourceField",picker);
  visible("toolPreviewField",native&&op==="scene");
  visible("mjKeyField",native&&currentModel()&&$("mjKey").options.length>1&&(action||op==="scene"));
  visible("controlModeField",control&&native);
  visible("targetFields",control&&!hasTable());
  visible("motionRate",action);
  visible("motionStepsField",action&&!hasTable());
  visible("toolStateField",native&&(action||example));
  visible("captureViews",op==="collect"&&native&&!currentModel()&&!$("toolStateOnly").checked);
  visible("toolResolution",(op==="scene"||action||example)&&!(native&&(action||example)&&$("toolStateOnly").checked));
  visible("createTable",hasTable());
  visible("replayField",op==="replay");
  visible("snapshotFields",op==="snapshot");
  visible("contactFields",op==="contacts");
  visible("contactForce",source?.contact==="sample");
  visible("contactPart",source?.segments?.length>1 || $("contactSegment").value!=="");
  visible("traceFields",op==="trace");
  if (op==="trace") {
    const video=traceUsesModel() && source?.trace_views?.length;
    visible("tracePart",source?.segments?.length>1 || $("traceSegment").value!=="");
    visible("traceVideo",video);
    visible("traceLength",video && !!$("traceCamera").value);
    text("traceInfo",traceUsesModel()?tr("用录制时的 MuJoCo 模型还原每个采样点。"):tr("直接读取已保存的世界坐标，无需启动仿真器。"));
  }
  visible("extractField",op==="extract");
  visible("makeWindows",op==="extract" && (source?.kind!=="rgb" || !!windowRecording(source)));
  visible("windowFields",op==="windows");
  if (op==="windows") {
    visible("windowFramesField",transitionFile($("toolSource").value));
    text("runLabel",$("windowSave").checked?tr("保存样本"):tr("预览切分结果"));
  }
  const canExport=op==="extract" && exportViews().length>0;
  visible("extractImagesField",canExport);
  visible("extractVideoField",canExport);
  visible("mediaPick",canExport && ($("extractImages").checked||$("extractVideo").checked));
  if (!$("extractVideo").checked) visible("videoInstall",false);
  text("mediaExportHint",source?.kind==="mujoco" ? tr("从状态逐帧渲染，依次处理每台相机。") : tr("使用已有图像，无需再次渲染。"));
  visible("mjInstall",!example&&toolNeedsMJ());
  $("replayMode").options[0].disabled=source?.action_replay===false;
  $("replayMode").options[1].disabled=source?.kind!=="mujoco";
  if (source?.action_replay===false) $("replayMode").value="state";
  if (source?.kind!=="mujoco") $("replayMode").value="action";
  text("toolSourceLabel",control ? tr("控制表") : tr("选择源数据"));
  text("toolSourceHint",control ? tr("选择工作区中的 CSV 文件或含 controls.csv 的场景目录。")
    : op==="windows"?tr("选择录制、trajectory.npz 或 transitions.npz。")
    : op==="contacts"?tr("可选择原始录制或渲染结果。自定义 MJCF 需用 --model 绑定。")
    : op==="trace"?tr("选择含物体或相机挂点的录制，或含回放状态的 MuJoCo 录制。")
    : op==="replay"||op==="snapshot"?tr("使用原始录制。自定义模型需用 --model 绑定。")
    :tr("从录制或渲染结果提取两张时间对齐的表。"));
  let hint=operations[op][1];
  if (op==="example") hint=suiteGuide[$("toolTask").value];
  if (op==="collect") hint=$("toolStateOnly").checked?tr("仅保留关节与指令，适合轻量分析。"):
    tr("录制时保存回放状态。完成后可按需选择相机生成图像。");
  if (op==="controls"&&!hasTable()) hint=tr("目标值使用模型定义的控制单位。");
  if (op==="controls" && backend==="isaac" && $("toolTask").value==="tower" && !source) {
    hint=tr("无窗口运行双臂交接。录制结束后检查工件是否稳定叠放。");
    text("toolSourceHint",tr("使用内置指令或选择自己的控制表。"));
  }
  if (op==="replay"&&$("replayMode").value==="state") hint=tr("逐帧还原仿真状态并核对关节、速度和相机挂点。");
  text("toolHelp",hint);
}
function toolRequest() {
  const r={schema,operation:op};
  if (op!=="check") r.out=$("out").value.trim();
  if (op==="windows") {
    r.source=$("toolSource").value;
    r.history=$("windowHistory").valueAsNumber;
    r.horizon=$("windowHorizon").valueAsNumber;
    if ($("imageHistory").checked) r.image_history=true;
    const heldOut=$("windowHoldout").value.trim();
    if (heldOut) r.holdout=heldOut;
    if (transitionFile(r.source) && $("windowFrames").value) r.frames=$("windowFrames").value;
    if (!$("windowSave").checked) delete r.out;
    return r;
  }
  if (op==="example") {
    r.backend="mujoco";
    r.task=$("toolTask").value;
    r.seed=$("suiteSeed").valueAsNumber;
    r.images=!$("toolStateOnly").checked;
    r.width=Number($("toolWidth").value);
    if (r.images && $("suiteCamera").value) r.camera=$("suiteCamera").value;
    return r;
  }
  if (op==="contacts") {
    r.source=$("toolSource").value;
    if ($("contactSegment").value!=="") r.segment=Number($("contactSegment").value);
    if (selectedFile()?.contact==="sample") r.min_force=$("minForce").valueAsNumber;
    return r;
  }
  if (op==="trace") {
    r.source=$("toolSource").value;
    const kind=traceKind();
    if (kind) r[kind]=$("traceTarget").value;
    if ($("traceSegment").value!=="") r.segment=Number($("traceSegment").value);
    if (traceUsesModel() && $("traceCamera").value) {
      r.camera=$("traceCamera").value;r.tail=$("traceTail").valueAsNumber;
    }
    return r;
  }
  if (op==="snapshot") {
    return {...r,source:$("toolSource").value,camera:$("snapshotCamera").value,
      frame:$("snapshotFrame").valueAsNumber,cloud:$("pointCloud").checked};
  }
  if (op==="extract"||op==="replay") {
    r.source=$("toolSource").value;
    if (op==="extract") {
      r.format=$("tableFormat").value;
      const views=exportViews();
      r.images=views.length>0 && $("extractImages").checked;
      r.video=views.length>0 && $("extractVideo").checked;
      if (r.images||r.video) {
        const picked=all("#exportCameras input:checked").map(el=>el.value);
        if (JSON.stringify(picked)!==JSON.stringify(views)) r.cameras=picked;
      }
    } else r.mode=$("replayMode").value;
    return r;
  }
  r.backend=backend;
  if (currentModel()) {
    r.model_sha256=modelBinding?.sha256;
    if (op!=="check"&&$("mjKey").value) r.keyframe=$("mjKey").value;
  } else if (externalScene()) r.stage_sha256=stageBinding?.sha256;
  else if (op!=="check") r[backend==="mujoco"?"task":"variant"]=$("toolTask").value;
  if (op==="check") return r;
  r.width=Number($("toolWidth").value);
  if (op==="scene") {
    if (backend==="mujoco") r.preview=$("toolPreview").checked;
    return r;
  }
  if (hasTable()) {
    if ($("toolSource").value || r.variant!=="tower") r.source=$("toolSource").value;
  }
  else {
    r.steps=Number($("motionSteps").value);
    if (op==="controls") {
      r.targets=Object.create(null);
      for (const row of all("#targetRows .targetRow")) {
        const [key,value]=row.querySelectorAll("select,input");
        const name=key.tagName==="SELECT"?key.value:key.value.trim();
        if (!name || value.value===""||Object.hasOwn(r.targets,name)) r.targets[""]=null;
        else r.targets[name]=value.valueAsNumber;
      }
    }
  }
  if ($("motionHz").value!=="") r.record_hz=$("motionHz").valueAsNumber;
  if (backend==="mujoco") r.state_only=$("toolStateOnly").checked;
  if (op==="collect"&&r.task&&!r.state_only&&taskViews[r.task]) {
    const picked=checkedCameras("captureCameras");
    if (JSON.stringify(picked)!==JSON.stringify(taskViews[r.task])) r.cameras=picked;
  }
  return r;
}
function toolName() {
  if (op==="windows") return ($("toolSource").value||"trial").split("/")[0].slice(0,66)+"-windows";
  if (op==="example") return $("toolTask").value.toLowerCase();
  if (op==="collect") return currentModel()?"my-model":$("toolTask").value;
  if (op==="scene") return (currentModel()||externalScene()?"model":$("toolTask").value)+"-scene";
  if (op==="controls") return $("toolTask").value==="tower"?"tower":"trajectory";
  if (op==="snapshot") return ($("toolSource").value||"trial").slice(0,62)+"-frame";
  if (op==="contacts") return ($("toolSource").value||"trial").slice(0,62)+"-contacts";
  if (op==="trace") return ($("toolSource").value||"trial").slice(0,62)+"-path";
  return ($("toolSource").value||"trial").slice(0,67)+(op==="extract"?"-tables":"-replay");
}
