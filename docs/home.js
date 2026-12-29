// The page also opens directly from an extracted source archive.
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let zh = false, filter = "all", expanded = false, selected = null;
  let moving = !reduce.matches && !navigator.connection?.saveData;
  let install = "mj", shot = "studio";
  const bundle = $("bundle") ? JSON.parse($("bundle").textContent) : {};
  const media = name => Object.hasOwn(bundle,name) ? $(bundle[name]).textContent : name;
  if ($("bundle")) {
    for (const img of all("[data-asset]")) img.src = media(img.dataset.asset);
  }
  const text = (en, cn) => zh ? cn : en;
  const icon = name => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
  const choose = (key, value) => all("[data-" + key + "]").forEach(b =>
    b.setAttribute("aria-pressed", String(b.dataset[key] === value)));
  const repo = "https://github.com/LaiLi-L/Sim2Hand";
  const local = "media/tasks/";
  const labels = {mj:"MuJoCo", isaac:"Isaac Sim", suite:"MuJoCo · robosuite",gym:"MuJoCo · Gymnasium",control:"MuJoCo · Control Suite"};
  const angles = {
    overview:["Overview","全景"], top:["Top","俯视"], wrist:["Wrist","腕部"],
    board:["On board","随动"], finish:["Finish","终点"], high:["Overhead","高位"],
    left:["Left wrist","左腕"], right:["Right wrist","右腕"], front:["Front","正面"], detail:["Close-up","近景"],
    basket:["Tray","料盘"], face:["Front","正面"], chase:["Follow","跟拍"],
    bumper:["On board","车载"], pilot:["Pilot","机载"], carriage:["Trolley","吊车近景"],
    track:["Follow","跟拍"], palm:["Palm","掌心"], tips:["Fingertips","指尖"],
    side:["Side","侧面"], edge:["Edge","桌边"], table:["Table","桌面"],
    reef:["Side","侧面"], above:["Overhead","俯视"], oblique:["Oblique","斜侧"], back:["Rear","后方"]
  };
  function native(id, second, name, goal) {
    const out = "runs/" + id;
    return {
      id, sim:"mj", name, goal, rate:20, views:{overview:local+id+"-overview.mp4",[second]:local+id+"-"+second+".mp4"},
      run:"s2h demo --backend mujoco --task "+id+" --width 960 --out "+out+"\n"+
        "s2h render "+out+" --camera overview --camera "+second+" --preset reuse --out "+out+"-rgb\n"+
        "s2h inspect "+out+"-rgb --html "+out+".html"
    };
  }
  function suite(id, name, goal) {
    const out = "runs/gallery-" + id;
    return {id, name, goal, sim:"suite", rate:20, views:{overview:"media/"+id+".mp4",wrist:local+id+"-wrist.mp4"},
      run:"python examples/mujoco/gallery.py --task "+id+" --out "+out+"\n"+
      "s2h inspect "+out+"/"+id+"/state --html "+out+"/report.html"};
  }
  function gym(id, rate, first, second, name, goal) {
    return {id, sim:"gym", rate, name, goal,
      views:{[first]:local+id+"-"+first+".mp4",[second]:local+id+"-"+second+".mp4"},
      run:"python examples/mujoco/gym_tasks.py --task "+id+" --out runs/"+id};
  }
  function robotics(id, first, second, name, goal) {
    const task = gym(id,25,first,second,name,goal);
    task.run = "python examples/mujoco/robotics.py --task "+id+" --out runs/"+id;
    task.robot = id.startsWith("Fetch") ? "Fetch" : "Shadow Hand";
    return task;
  }
  function control(id, rate, first, second, name, goal) {
    return {id, sim:"control", rate, name, goal,
      views:{[first]:local+id+"-"+first+".mp4",[second]:local+id+"-"+second+".mp4"},
      run:"python examples/mujoco/control.py --task "+id+" --out runs/"+id};
  }
  function feedback(id, second, name, goal) {
    const task = native(id,second,name,goal);
    if (id === "flight" || id === "slalom") {
      task.views = {chase:local+id+"-chase.mp4", ...task.views};
      task.run = task.run.replace("--camera overview","--camera chase --camera overview");
    }
    task.rate = 25;
    return task;
  }
  const tasks = [
    {
      id:"tower", sim:"isaac", rate:15, name:["Handover and stack","双臂交接叠放"],
      goal:["Pass each bar between two Panda arms, then stack the teal bar on the orange one. Switch to the close-up to check the final release.","两台 Panda 机械臂依次交接两根工件，再把青色工件叠到橙色工件上。切换到近景，查看夹爪松开后的叠放状态。"],
      views:{front:local+"tower-front.mp4",detail:local+"tower-detail.mp4"},
      run:"s2h demo --backend isaac --variant tower --width 960 --record-hz 15 --out runs/tower\n"+
          "s2h render runs/tower --cameras-json examples/isaac/tower-cameras.json --preset reuse --timeout 1200 --out runs/tower-rgb\n"+
          "python examples/isaac/tower.py --check runs/tower"
    },
    feedback("slalom","bumper",["Rover slalom","差速小车绕桩"],
      ["Two wheel motors steer the rover around three posts. The follow camera moves with the chassis but holds its heading as the rover turns.","小车分别调节左右轮速，绕过三根路桩后停进车位。跟拍机位随车平移，车载机位随车转向。"]),
    robotics("HandReach-v3","palm","tips",["Thumb opposition","拇指对指"],
      ["The thumb moves toward the middle finger, then the little finger. The controller uses a two-step prediction to adjust 20 inputs. The chart combines the position errors of all five fingertips.","拇指先后与中指和小指靠拢。控制器向前预测两步，调整 20 路输入。曲线表示五个指尖位置误差的二范数。"]),
    native("insert","wrist",["Quarter-turn insertion","转向插装"],
      ["Grip the key, lift it clear of the table and turn it 90°. Watch the wrist view as the key seats in the narrow slot and the fingers open.","夹爪夹起工件，平移时旋转 90°。切到腕部相机，查看工件插入窄槽和夹爪张开的过程。"]),
    feedback("flight","pilot",["Flight through rings","穿环降落"],
      ["Four thrust commands steer a quadrotor through two offset rings. Switch to the pilot camera to watch the change in height, then check the landing from above.","控制器分别调节四个旋翼的推力，让飞行器依次穿过两个高低错开的圆环。切换到机载相机看穿环过程，再用全景确认着陆位置。"]),
    control("fish-swim",25,"reef","above",["Underwater pursuit","游鱼追踪"],
      ["Plan a short sequence of fin and tail movements, then steer again from the new pose. Switch to the overhead view to see the gap between the mouth and the orange target.","根据游鱼当前姿态，规划接下来几次摆尾和摆鳍。切换到俯视视角，观察鱼嘴与橙色目标的距离。"]),
    native("tilt","board",["Tilt maze","双轴迷宫"],
      ["Tilt the board about two axes to roll the marble around both barriers. The board camera moves with the maze.","控制面板的横滚和俯仰，让小球绕过两道隔板滚进绿色区域。随动相机固定在面板上。"]),
    native("dial","top",["Dial alignment","转盘对准"],
      ["The tool pushes a pin on a free hinge. Turn the pointer clockwise through 90° to line it up with the green index.","工具端推动转盘上的销钉，让指针顺时针转动 90°，对准绿色刻度。"]),
    robotics("FetchPickAndPlace-v4","front","detail",["Lift to a target","抓取抬升"],
      ["Fetch closes its gripper around the cube and carries it to a target in the air. Change cameras at the lift to see how the cube sits between the fingers.","Fetch 夹住方块，抬升到空中的目标框。在抬升时切换视角，观察方块在两指之间的位置。"]),
    control("cheetah-run",50,"side","back",["Cheetah gait","猎豹步态"],
      ["Six motors drive the two legs of a planar cheetah. Follow the front foot across the track and compare each stride with the quarter-metre marks.","六个电机驱动平面猎豹模型的前后两条腿。沿前脚轨迹对照跑道上的刻度，相邻两格相距 25 厘米。"]),
    gym("Swimmer-v5",25,"overview","track",["Swimming gait","三节游泳器"],
      ["A phase offset between the two motors propels the swimmer. The trail shows the torso path. Switch to the tracking camera to follow each stroke.","两个电机保持相位差，让三节游泳器向前运动。曲线标出躯干轨迹。切到跟拍视角，观察每次摆动。"]),
    {
      id:"Handover", sim:"isaac", rate:5, name:["Dual-arm handover","双臂交接"],
      goal:["Follow the two Panda arms as they pass each bar across the table. Switch to the wrist camera to see both hands close on the same part.","两台 Panda 机械臂将工件逐件传到桌子另一侧。切到右腕相机，观察两只夹爪同时夹住工件的瞬间。"],
      views:{high:"media/Handover.mp4",right:"media/Wrist.mp4"},
      run:"s2h demo --backend isaac --variant panda --preset minimal --width 640 --out runs/pass\n"+
          "s2h render runs/pass --camera high --camera right --preset serial --out runs/pass-rgb"
    },
    native("catch","basket",["Marble catcher","三色接球"],
      ["Raise the gates one at a time and slide the tray to catch each rolling ball in the pocket of the same color. The second camera travels with the tray.","依次升起三扇闸门，移动料盘，让滚下的小球落入对应颜色的格子。第二个机位跟随料盘移动。"]),
    control("ball_in_cup-catch",50,"front","oblique",["Ball in a cup","绳球入杯"],
      ["A short pulse lifts the tethered ball. Track its height, then step through the landing to see how the cup moves beneath it.","杯子带动绳球腾空。沿高度曲线找到最高点，再逐帧看杯口如何移到落点下方。"]),
    feedback("crane","carriage",["Crane sway control","吊车防摆"],
      ["Lift the load over two containers. The controller measures the free hinge angle and speed to damp the swing before lowering the load onto the cross.","将货箱吊过两只集装箱。控制器读取吊索的摆角和角速度，调节小车位置抑制摆动，再将货箱降到十字标记处。"]),
    native("relay","finish",["Domino relay","多米诺连锁"],
      ["A single actuator starts the chain. Watch the impact travel through 23 free dominoes to the orange tile.","一根推杆启动连锁反应。切换到终点相机，观察碰撞如何传递到第 23 块橙色骨牌。"]),
    feedback("flywheel","face",["Reaction wheel","反作用轮倒立摆"],
      ["Only the wheel has a motor. Swing up from rest, then use angle and speed feedback to balance the free pivot upright.","只有飞轮安装了电机。摆杆从下垂静止状态起摆，通过角度和速度反馈在竖直位置保持平衡。"]),
    native("push","wrist",["Puck push","推物入圈"],
      ["Two joint motors guide the tool along the rails. Check the puck’s final distance from the target in the capture result.","两个关节电机驱动末端沿轨道推送圆块。采集结果会显示圆块中心与目标中心的最终距离。"]),
    robotics("FetchSlide-v4","side","top",["Puck slide","击打滑盘"],
      ["Fetch strikes the puck and lifts its gripper. Switch to the top view to follow the puck as it glides toward the circle. A second simulator previews the strike speed and offset.","Fetch 击出圆盘后抬起夹爪。切到俯视角，观察圆盘滑向目标圈。控制器在独立的仿真环境中预演击打速度和偏移量。"]),
    control("finger-spin",50,"front","oblique",["Fingertip spin","指尖拨轮"],
      ["A two-joint finger strikes a free rotor. Follow the marked tip and watch the angular velocity cross −15 rad/s, the reward threshold for this task.","双关节手指拨动自由转子。跟随转子端点，观察角速度何时降到 −15 rad/s，触发任务奖励。"]),
    gym("Reacher-v5",50,"top","detail",["Four targets","四次触达"],
      ["The arm reaches for four targets in four one-second episodes. Each reset starts a fresh trace and a new segment in the recording.","机械臂依次触达四个目标，每轮一秒。环境重置时，末端轨迹和录制数据一同分段。"]),
    suite("TwoArmLift",["Cooperative lift","协同抬升"],
      ["Two Panda arms grasp opposite handles and lift together. This example uses robosuite’s two-arm controller.","两台 Panda 抓住容器两侧的把手，共同抬起容器。示例使用 robosuite 双臂控制器。"]),
    {
      id:"desk", sim:"isaac", rate:5, name:["Gantry transfer","龙门抓放"],
      goal:["Use a joint-target table to pick up a block and place it inside the marked square. The gantry scene is built from primitives.","用关节目标控制表抓起方块，放到指定方框中。这个龙门场景由基础几何体搭建。"],
      views:{high:local+"desk-high.mp4",left:local+"desk-left.mp4",right:local+"desk-right.mp4"},
      run:"s2h scene --backend isaac --variant desk --out runs/plan\n"+
        "s2h run --backend isaac --variant desk --controls runs/plan/controls.csv --width 640 --out runs/desk\n"+
        "s2h render runs/desk --camera high --camera left --camera right --preset reuse --out runs/desk-rgb"
    },
    feedback("orbit","board",["Orbit tracking","滚珠循迹"],
      ["The controller reads the ball’s position and velocity 50 times a second. Two motors tilt the platform to guide the ball around the green ring.","控制器每秒读取 50 次滚珠位置和速度，调节两个轴的倾角，让滚珠沿绿色圆环走完一周。"]),
    gym("InvertedDoublePendulum-v5",20,"front","detail",["Double pendulum","双倒立摆"],
      ["A single cart motor keeps two free links upright while the cart changes direction. Watch the tip trail as the cart slows and returns.","小车仅靠一个电机调节两个自由摆杆的姿态。观察车体减速、换向时摆杆顶端的轨迹。"]),
    robotics("FetchPush-v4","table","edge",["Contact push","贴面推块"],
      ["The controller positions the closed gripper behind the cube and slows as it approaches the goal. The low camera shows when contact ends.","控制器把闭合的夹爪移到方块后方，接近目标圈时减速。切到桌边视角，查看夹爪何时与方块分离。"]),
    suite("Stack",["Cube stack","方块堆叠"],
      ["Pick up one block, lower it onto the second and release. The example checks the final placement with robosuite.","抓起第一个方块，移到另一个方块上方，下降后松开夹爪。示例用 robosuite 检查最终放置结果。"]),
    native("reach","top",["Arc reach","弧线触达"],
      ["Move the arm along a curved path to a known endpoint. Compare the commanded joint positions with the measured trajectory.","让机械臂沿曲线触达目标点，对照关节指令和实际轨迹。"]),
    robotics("FetchReach-v4","front","detail",["Cartesian reach","空间触达"],
      ["A smooth 3D path guides the gripper to each orange target. The recording pairs the Cartesian commands with the resulting joint positions.","沿平滑的三维轨迹将夹爪移向橙色目标。每条笛卡尔运动指令都能对应到执行后的关节位置。"]),
    suite("PickPlaceCan",["Can sorting","易拉罐分拣"],
      ["Follow a Panda from approach to release as it moves a can into its assigned bin in robosuite.","观察 Panda 接近、夹取和松开的全过程，将易拉罐放进 robosuite 场景中指定的料格。"])
  ];

  // Source frames for the Cycles renders. Times in the films start at frame zero.
  const takes = {
    mj: {id:"Stack", frame:99, alt:["Panda holding a cube above a second cube in MuJoCo","MuJoCo 中，Panda 将方块移到另一方块上方"]},
    isaac: {id:"tower", frame:80, alt:["Two Panda grippers holding the same bar in Isaac Sim","Isaac Sim 中，两台 Panda 同时夹住一根工件"]}
  };
  const pair = [$("firstView"), $("nextView")], timeline = $("timeline");
  let heroKey = "mj", takeKey, take, pairVisible = false, frameNumber = 0;
  let wantsPlay = moving, pairPlaying = false, generation = 0, tick = null;
  function pairLabels() {
    $("product").alt = text(...takes[heroKey].alt);
    const names = Object.keys(take.views);
    $("firstLabel").textContent = labels[takeKey] + " · " + text(...angles[names[0]]);
    $("nextLabel").textContent = text(...angles[names[1]]);
    $("playPair").innerHTML = icon(pairPlaying ? "pause" : "play");
    $("playPair").setAttribute("aria-label",pairPlaying ? text("Pause both views","暂停两个视角") : text("Play both views","播放两个视角"));
    $("coverFrame").title = text("Go to frame ","定位至帧 ")+takes[takeKey].frame;
    readPair(frameNumber);
  }
  function readPair(index) {
    frameNumber = Math.max(0, Math.min(Number(timeline.max), index));
    timeline.value = String(frameNumber);
    const time = (frameNumber / take.rate).toFixed(2) + " s";
    timeline.setAttribute("aria-valuetext", text("Frame ","帧 ") + frameNumber + ", " + time);
    $("pairClock").textContent = time;
  }
  function seekPair(index) {
    readPair(index);
    for (const v of pair) if (v.readyState >= 1) v.currentTime = (frameNumber + .25) / take.rate;
  }
  function pausePair() {
    generation++;
    if (tick != null) cancelAnimationFrame(tick);
    tick = null;
    for (const v of pair) v.pause();
    if (pairPlaying) {
      pairPlaying = false;
      readPair(Math.floor(pair[0].currentTime * take.rate + .0001));
      seekPair(frameNumber);
      pairLabels();
    }
  }
  function followPair() {
    if (!pairPlaying) return;
    const [lead, other] = pair;
    const delta = other.currentTime - lead.currentTime;
    if (Math.abs(delta) > .85/take.rate && !other.seeking) other.currentTime = lead.currentTime;
    const index = Math.floor(lead.currentTime * take.rate + .0001);
    if (index !== frameNumber) readPair(index);
    tick = requestAnimationFrame(followPair);
  }
  function syncPair() {
    if (!take) return;
    if (!pairVisible || document.hidden || document.querySelector("dialog[open]")) {
      pausePair();
      return;
    }
    const files = Object.values(take.views);
    pair.forEach((v,i) => {
      if (v.dataset.clip === files[i]) return;
      const file = v.dataset.clip = files[i];
      v.onloadedmetadata = () => {
        if (v.dataset.clip !== file) return;
        if (Math.round(v.duration * take.rate) !== Number(timeline.max) + 1) {
          v.onerror();
          return;
        }
        v.currentTime = (frameNumber + .25) / take.rate;
      };
      v.oncanplay = syncPair;
      v.onerror = () => { wantsPlay = false; pausePair(); $("pairNote").hidden = false; };
      v.muted = true;
      v.src = media(file);
      v.load();
    });
    if (!wantsPlay || pairPlaying || pair.some(v => v.readyState < 3)) return;
    const seq = ++generation;
    pairPlaying = true;
    pairLabels();
    Promise.all(pair.map(v=>v.play())).then(() => {
      if (seq === generation) followPair();
    },() => {
      if (seq === generation) { wantsPlay = false; pausePair(); }
    });
  }
  function setTake(key, start = moving) {
    pausePair();
    takeKey = key;
    take = tasks.find(t=>t.id === takes[key].id);
    timeline.max = S2H_SERIES[take.id].values.length - 1;
    choose("take", key);
    $("pairNote").hidden = true;
    wantsPlay = start;
    frameNumber = takes[key].frame;
    pairLabels();
    syncPair();
    if (pair.every((v,i)=>v.dataset.clip === Object.values(take.views)[i])) seekPair(frameNumber);
  }
  function pairFrame(index) {
    wantsPlay = false;
    pausePair();
    seekPair(index);
  }
  timeline.oninput = () => pairFrame(Number(timeline.value));
  $("coverFrame").onclick = () => pairFrame(takes[takeKey].frame);
  $("playPair").onclick = () => {
    if (pairPlaying) pairFrame(frameNumber);
    else { wantsPlay = true; syncPair(); }
  };
  $("openTake").onclick = () => { pairFrame(frameNumber); openTask(take,undefined,frameNumber); };
  pair[0].onended = () => {
    if (!pairPlaying) return;
    pausePair();
    seekPair(0);
    syncPair();
  };
  all("[data-take]").forEach(b => b.onclick = () => setTake(b.dataset.take));
  new IntersectionObserver(([entry]) => {
    pairVisible = entry.isIntersecting;
    syncPair();
  },{threshold:0}).observe($("firstView"));
  function setSimulator(key) {
    heroKey = key;
    setTake(key);
    choose("sim", key);
    $("engine").textContent = labels[key];
    $("product").src = media("media/hero-" + (key === "mj" ? "mujoco" : "isaac") + ".webp");
    setInstall(key);
  }
  const starters = JSON.parse($("starterPresets").textContent);
  const trials = {mj:"studio",isaac:"studio",cpu:"studio",gym:"Reacher-v5",suite:"Stack",control:"ball_in_cup-catch"};
  function setInstall(key) {
    install = key;
    choose("install", key);
    const mac = $("platform").querySelector('[value="mac"]');
    mac.disabled = mac.hidden = key === "isaac";
    if (mac.disabled && $("platform").value === "mac") $("platform").value = "active";
    $("exampleField").hidden = !Object.hasOwn(trials,key);
    $("trial").replaceChildren();
    if (["mj","cpu","isaac"].includes(key)) $("trial").add(new Option("Studio","studio"));
    for (const [name, item] of Object.entries(starters)) {
      if (item.site === key) $("trial").add(new Option(text(item.en,item.zh).split(" · ").at(-1),name));
    }
    if (!$("exampleField").hidden) {
      for (const t of tasks.filter(t=>t.sim === key && key !== "isaac")) {
        $("trial").add(new Option(key === "mj" ? text(...t.name) : t.id,t.id));
      }
      $("trial").value = trials[key];
    }
    installCommands();
  }
  function installCommands() {
    const key = install;
    const preset = starters[trials[key]]?.recipe;
    const platform = $("platform").value;
    const t = tasks.find(t=>t.id === trials[key]);
    const lines = [];
    let python = "python", s2h = "s2h";
    if (!["active","uv"].includes(platform)) {
      const dir = ".venv-s2h-" + key, win = platform === "win";
      lines.push((win ? "py -3.11" : "python3.11") + " -m venv " + dir);
      python = win ? ".\\" + dir + "\\Scripts\\python.exe" : dir + "/bin/python";
      s2h = python + " -m sim2hand";
    }
    const deps = {
      mj:[".[mujoco]"], isaac:[".[isaac]"], cpu:["."],
      gym: t?.robot ? [".[mujoco]","gymnasium-robotics==1.4.3"] : [".[mujoco,gym]"],
      control:[".[mujoco]","dm-control==1.0.50"],
      suite:[".[images,video]","robosuite==1.5.1","mujoco==3.2.3","numpy<2"]
    }[key];
    if (platform === "uv") {
      const uv = "uv run --isolated --no-project --python 3.11 " +
        deps.map((d,i)=>(i ? '--with "' : '--with-editable "') + d + '"').join(" ");
      python = uv + " python";
      s2h = uv + " s2h";
    } else {
      lines.push(python + " -m pip install " + deps.map(d=>'"' + d + '"').join(" "));
    }
    const example = !!t;
    const mode = example ? $("runMode").value : "";
    $("launchField").hidden = !example;
    const useStudio = mode === "studio";
    recipeLink($("readyRecipe"),preset || (useStudio ? studioRecipe(t) : null));
    let resultHint = "";
    if (preset) {
      const root = "runs/" + preset.out;
      lines.push(s2h + " launch --preset " + preset.out);
      if (key === "mj" && preset.cameras?.length) {
        lines.push(s2h + " render " + root + " --preset auto --width 160 --out " + root + "-rgb");
        lines.push(s2h + " windows " + root + "-rgb --image-history --out " + root + "-train");
        resultHint = text("Find the camera views in " + root + "-rgb/ and the training windows in " + root + "-train/.",
          "在 " + root + "-rgb/ 查看多机位画面，在 " + root + "-train/ 读取训练窗口。");
      } else if (preset.out === "policy") {
        lines.push(s2h + " windows " + root + "/transitions.npz --frames " + root +
          "/rgb --image-history --holdout 3 --out " + root + "-train");
        resultHint = text("Open " + root + "-train/windows.npz for 120 training and 40 evaluation windows.",
          "打开 " + root + "-train/windows.npz，读取 120 个训练窗口和 40 个验证窗口。");
      } else if (preset.finish) {
        resultHint = text("Inspect all three views in " + root + "/rgb/.",
          "在 " + root + "/rgb/ 查看三路画面。");
      }
    } else if (example && !useStudio) {
      lines.push(s2h + " example " + t.id + (mode === "state" ? " --no-images" : ""));
    } else {
      lines.push(s2h + " ui");
    }
    // Keep path and option names together when the line wraps. Copy as plain text.
    $("commands").replaceChildren(...lines.join("\n").split(/(\s+)/).map(token => {
      if (!token.trim()) return token;
      const word = document.createElement("span");
      word.textContent = token;
      return word;
    }));
    const note = platform === "uv" ? text("Requires uv. ","需先安装 uv。") : "";
    const isaacHint = text("Install Isaac Sim separately. Set S2H_ISAAC_PYTHON to its python.bat or python.sh before you start. ","单独安装 Isaac Sim。启动前，将 S2H_ISAAC_PYTHON 设为对应的 python.bat 或 python.sh 路径。");
    $("setupHint").textContent = note + (preset ? (key === "isaac" ? isaacHint : "") +
      (resultHint || text("Files go to runs/" + preset.out + "/.", "结果保存在 runs/" + preset.out + "/。")) +
      text(" To edit the settings first, open the recipe in Studio.", "如需调整参数，先在 Studio 载入配置。") : useStudio ?
      text("Download the recipe, choose Import recipe in Studio and review the settings before starting the run.","下载任务配置，在 Studio 中选择「载入配置」，确认参数后开始运行。") :
      example ? text("In runs/"+t.id+"/ open report.html for the recording or path/index.html for the 3D path.","打开 runs/"+t.id+"/ 下的 report.html 查看录制数据，或打开 path/index.html 查看三维轨迹。") +
        (key==="mj" ? "" : text(" Load transitions.npz for actions, observations and rewards.","用 transitions.npz 读取动作、观测和奖励。")) : ({
      mj:text("In Studio, choose MuJoCo and open the puck example. Start capture, then render a camera from the recording.","在 Studio 选择 MuJoCo，打开推物入圈示例。开始采集后，即可从录制结果渲染相机画面。"),
      isaac:isaacHint,
      cpu:text("Select CPU quickstart for a synthetic example. You can inspect the trajectory and export tables without installing a simulator.","选择「CPU 快速体验」，用内置合成示例检查轨迹和导出数据表。无需安装仿真器。")
    })[key]);
    $("read").href = repo + (zh ? "/blob/main/README.zh-CN.md" : "#quick-start");
  }
  $("platform").onchange = installCommands;
  $("runMode").onchange = installCommands;
  $("trial").onchange = () => { trials[install] = $("trial").value; installCommands(); };
  all("[data-sim]").forEach(b => b.onclick = () => setSimulator(b.dataset.sim));
  all("[data-install]").forEach(b => b.onclick = () => setInstall(b.dataset.install));

  const visible = new Set();
  function play(video) { video.play().catch(() => {}); }
  function syncPreviews() {
    syncPair();
    $("motion").innerHTML = icon(moving ? "pause" : "play");
    const label = moving ? text("Pause previews","暂停预览") : text("Play previews","播放预览");
    $("motion").setAttribute("aria-label",label);
    $("motion").title = label;
    for (const {tile, video} of tasks) {
      const active = moving && !tile.hidden && visible.has(video) && !document.hidden && !document.querySelector("dialog[open]");
      if (active) {
        if (!video.hasAttribute("src")) video.src = media(video.dataset.src);
        if (video.paused) play(video);
      } else {
        if (!video.paused) video.pause();
        if ((tile.hidden || !visible.has(video)) && video.hasAttribute("src")) {
          video.removeAttribute("src");
          video.load();
        }
      }
    }
  }
  const observer = new IntersectionObserver(entries => {
    for (const {target, intersectionRatio} of entries) {
      if (intersectionRatio >= .12) visible.add(target);
      else visible.delete(target);
    }
    syncPreviews();
  },{threshold:0.12});
  document.addEventListener("visibilitychange",syncPreviews);
  reduce.addEventListener("change",() => {
    wantsPlay = moving = !reduce.matches;
    if (!moving) pausePair();
    syncPreviews();
  });
  $("motion").onclick = () => { moving = !moving; syncPreviews(); };
  for (const task of tasks) {
    const tile = task.tile = document.createElement("button");
    tile.className = "tile";
    tile.dataset.task = task.id;
    tile.setAttribute("aria-haspopup","dialog");
    tile.innerHTML = '<span class="frame"><video muted playsinline loop preload="none" aria-hidden="true"></video><span class="touch">'+icon("expand")+'</span></span><span class="caption"><span></span><small></small></span>';
    const video = task.video = tile.querySelector("video");
    video.muted = true;
    video.dataset.src = Object.values(task.views)[0];
    tile.onclick = () => openTask(task);
    $("gallery").append(tile);
    observer.observe(video);
  }
  const query=$("searchDemo");
  const normalize=s=>s.normalize("NFKC").toLowerCase().replace(/[-_/]+/g,"");
  const words=()=>normalize(query.value).trim().split(/\s+/).filter(Boolean);
  function matches() {
    const terms=words();
    return tasks.filter(t=>{
      if (filter!=="all" && t.sim!==filter) return false;
      const extra=typeof S2H_SERIES!=="undefined" && S2H_SERIES[t.id]?.search;
      const keys=normalize([t.id,...t.name,extra||"",...Object.keys(t.views)].join(" "));
      return terms.every(term=>keys.includes(term));
    });
  }
  function display() {
    const group = matches();
    const searching=words().length>0;
    const few = filter === "all" && !expanded && !searching;
    query.placeholder=text("Search tasks, robots or cameras","搜索任务、机器人或机位");
    $("findDemo").title=text("Search demos (/)","搜索演示 (/)");
    $("resultsCount").textContent=group.length ?
      text(group.length+(group.length===1?" task":" tasks"),group.length+" 个任务") :
      text("No matches. Try Panda, drone or wrist.","未找到匹配项。试试 Panda、无人机或 wrist。");
    for (const t of tasks) {
      t.tile.hidden = !group.includes(t) || (few && group.indexOf(t) >= 6);
      if (!t.tile.hidden && !t.video.poster) t.video.poster = media(local + t.id + ".jpg");
      t.tile.querySelector(".caption span").textContent = text(...t.name);
      t.tile.querySelector("small").textContent = t.robot || labels[t.sim].split(" · ").pop();
    }
    $("more").hidden = searching || filter !== "all" || group.length <= 6;
    $("more").setAttribute("aria-expanded", String(expanded));
    $("more").querySelector("span").textContent = expanded ? text("Show fewer tasks","收起任务") :
      text("Show all "+group.length+" tasks","查看全部 "+group.length+" 个任务");
    choose("filter",filter);
    syncPreviews();
  }
  $("more").onclick = () => {
    expanded = !expanded; display();
    if (!expanded) $("demos").scrollIntoView();
  };
  function filterBy(key) { filter = key; expanded = false; display(); }
  function searchMode(on) {
    $("demoQuery").hidden=!on;
    $("findDemo").setAttribute("aria-expanded",String(on));
    if (on) {
      query.focus({preventScroll:true});query.select();
    } else {
      query.value=""; display(); $("findDemo").focus({preventScroll:true});
    }
  }
  $("findDemo").onclick=()=>searchMode($("demoQuery").hidden);
  $("clearDemo").onclick=()=>{query.value="";filterBy("all");query.focus();};
  query.oninput=display;
  query.onkeydown=e=>{
    if (e.isComposing) return;
    if (e.key==="Escape") { e.preventDefault(); searchMode(false); }
    if (e.key==="Enter" && words().length) {
      e.preventDefault();
      matches()[0]?.tile.click();
    }
  };
  document.addEventListener("keydown",e=>{
    if (e.key!=="/" || e.metaKey || e.ctrlKey || e.altKey || e.isComposing ||
        e.target.matches("input,textarea,select,[contenteditable]") || document.querySelector("dialog[open]")) return;
    e.preventDefault();
    $("demos").scrollIntoView({behavior:"instant"});searchMode(true);
  });
  all("[data-filter]").forEach(b => b.onclick = () => filterBy(b.dataset.filter));
  document.querySelector(".watch").onclick = () => setTake(heroKey, !reduce.matches);
  all('nav a[href="#demos"]').forEach(a => a.onclick = () => filterBy("all"));

  // Offsets index the rendered frames, not the higher-rate control log.
  const moments = {
    "ball_in_cup-catch":[[24,"Lift","提拉"],[38,"Apex","最高点"],[49,"Catch","接住"]],
    "finger-spin":[[14,"First strike","首次接触"],[17,"Peak speed","转速峰值"],[57,"Another strike","再次拨动"]],
    "cheetah-run":[[14,"Start","起步"],[81,"Stride","迈步"],[117,"Flight","腾空"]],
    "fish-swim":[[35,"Turn","转向"],[131,"Approach","靠近"],[239,"Target","抵达目标"]],
    "HandReach-v3":[[15,"Approach","靠拢"],[39,"Hold","保持"],[78,"Other finger","换指"]],
    "FetchPickAndPlace-v4":[[16,"Grasp","夹紧"],[25,"Lift","抬升"],[42,"Target","对准"],[86,"Transfer","平移"]],
    "FetchSlide-v4":[[21,"Strike","击打"],[28,"Glide","滑行"],[95,"Finish","终点"]],
    "FetchPush-v4":[[17,"Approach","接近"],[26,"Contact","接触"],[89,"Finish","终点"]],
    "FetchReach-v4":[[16,"Approach","接近"],[39,"Target","对准"],[85,"Second","第二次"]],
    "Reacher-v5":[[24,"First","第一次"],[74,"Second","第二次"],[124,"Third","第三次"],[174,"Fourth","第四次"]],
    "Swimmer-v5":[[37,"Bend","转向"],[70,"Stroke","摆动"],[119,"Glide","滑行"]],
    "InvertedDoublePendulum-v5":[[39,"Right","右端"],[77,"Left","左端"],[98,"Settle","回稳"]],
    Handover: [[26,"Amber","橙色交接"],[76,"Teal","青色交接"]],
    tower: [[227,"Handover","交接"],[277,"Stack","叠放"],[294,"Release","松爪"]],
    flight: [[50,"First ring","第一环"],[71,"Second ring","第二环"],[121,"Landing","落地"]],
    slalom: [[20,"First turn","第一弯"],[58,"Middle post","中间桩"],[122,"Park","停车"]],
    crane: [[18,"Lift","起吊"],[49,"Crossing","越障"],[120,"Place","落箱"]],
    tilt: [[17,"First gap","第一道缺口"],[78,"Goal","终点"]],
    dial: [[35,"Turn","旋转"],[75,"Alignment","对准"]],
    insert: [[20,"Grasp","夹紧"],[43,"Rotate","转向"],[67,"Insert","入槽"]],
    catch: [[20,"Left","左侧"],[41,"Right","右侧"],[65,"Center","中间"]],
    relay: [[11,"First push","触发"],[28,"Cascade","连锁"],[76,"Finish","终点"]],
    flywheel: [[42,"Swing up","起摆"],[110,"Balance","稳摆"]],
    push: [[30,"Push","推送"],[76,"Target","目标"]],
    TwoArmLift: [[59,"Lift","抬升"]],
    desk: [[16,"Transfer","转移"],[33,"Placement","放置"]],
    orbit: [[56,"Half turn","半圈"],[118,"Return","回到起点"]],
    Stack: [[114,"Stack","叠放"]],
    reach: [[34,"Midpoint","弧线中点"],[77,"Target","目标"]],
    PickPlaceCan: [[151,"Sorted","分拣到位"]]
  };
  const player = $("player"), clip = $("clip");
  // Measurements use the video frame index. An episode reset starts a fresh line.
  const metrics = {
    "ball_in_cup-catch":["Ball height","绳球高度","mm"],
    "finger-spin":["Rotor speed","转子角速度","rad_s"],
    "cheetah-run":["Forward travel","向前位移","m"],
    "fish-swim":["Mouth to target","鱼嘴距目标","mm"],
    tower:["Top bar lift","最高工件抬升","mm"],
    Handover:["Bar height","工件高度","mm"],
    desk:["Block lift","方块抬升","mm"],
    Stack:["Cube lift","方块抬升","mm"],
    TwoArmLift:["Pot lift","锅体抬升","mm"],
    PickPlaceCan:["Can lift","罐体抬升","mm"],
    push:["Puck to goal","圆盘距目标","mm"],
    reach:["Tip to goal","末端距目标","mm"],
    insert:["Key height","工件高度","mm"],
    catch:["Tray X","料盘 X","mm"],
    dial:["Clockwise angle","顺时针转角","deg"],
    tilt:["Ball to goal","小球距目标","mm"],
    relay:["Tiles past 45°","倾斜超过 45°","count"],
    flight:["Altitude","飞行高度","mm"],
    slalom:["Rover Y","小车 Y","mm"],
    crane:["Sway angle","吊索摆角","deg"],
    flywheel:["From upright","偏离竖直角","deg"],
    orbit:["Tracking error","跟踪误差","mm"],
    "HandReach-v3":["Five-tip error (L2)","五指误差 (L2)","mm"],
    "FetchPickAndPlace-v4":["Cube to goal","方块距目标","mm"],
    "FetchPush-v4":["Cube to goal","方块距目标","mm"],
    "FetchSlide-v4":["Puck to goal","圆盘距目标","mm"],
    "FetchReach-v4":["Gripper to goal","夹爪距目标","mm"],
    "Reacher-v5":["Tip to goal","指尖距目标","mm"],
    "Swimmer-v5":["Forward travel","前进距离","mm"],
    "InvertedDoublePendulum-v5":["Cart X","滑台 X","mm"]
  };
  const scrub = $("scrub");
  let series, callback, lastIndex;
  function plotSeries(task) {
    series = null;
    $("signal").hidden = true;
    const data = typeof S2H_SERIES !== "undefined" && S2H_SERIES[task.id];
    if (!data || data.hz !== task.rate || !metrics[task.id]) return;
    const [en, cn, unit] = metrics[task.id];
    const {values, breaks, hz} = data;
    const count = values.length, last = count - 1;
    const low = Math.min(...values), high = Math.max(...values);
    const digits = unit === "count" ? 0 : high - low < 20 || task.id === "Reacher-v5" ? 2 : 1;
    const number = v => Number(v.toFixed(digits)).toFixed(digits);
    const y = values.map(v => high === low ? 28 : 56 * (high - v) / (high - low));
    const x = i => (600 * i / last).toFixed(2);
    const field = en.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/_$/, "");
    let segment = 0;
    const csv = ["frame,video_s,segment," + field + "_" + unit];
    const points = values.map((v,i) => {
      const reset = breaks.includes(i);
      if (reset) segment++;
      csv.push([i,(i/hz).toFixed(6),segment,v].join(","));
      return (i && !reset ? "L" : "M") + x(i) + " " + y[i].toFixed(2);
    });
    $("metric").textContent = text(en,cn);
    $("viewContacts").hidden = !data.contacts;
    $("high").textContent = number(high);
    $("low").textContent = number(low);
    $("curve").setAttribute("d",points.join(""));
    $("boundaries").setAttribute("d",breaks.map(i => "M"+x(i-.5)+" 0v56").join(""));
    $("samples").href = "data:text/csv;charset=utf-8," + encodeURIComponent(csv.join("\r\n")+"\r\n");
    $("samples").download = "s2h-"+task.id+".csv";
    scrub.max = last;
    lastIndex = -1;
    const suffix = {deg:"°",mm:" mm",m:" m",rad_s:" rad/s",count:""};
    series = {values, hz, last, y, format:v => number(v) + (suffix[unit] || "")};
  }
  function readSample(time) {
    if (!series || $("signal").hidden) return;
    const i = Math.max(0,Math.min(series.last,Math.floor(time * series.hz + .0001)));
    if (lastIndex === i) return;
    lastIndex = i;
    scrub.value = i;
    $("reading").textContent = series.format(series.values[i]);
    $("elapsed").textContent = (i/series.hz).toFixed(2) + " s";
    $("cursor").style.left = (100 * i / series.last) + "%";
    $("cursor").style.setProperty("--point",(series.y[i]+4)+"px");
    scrub.setAttribute("aria-valuetext",[$("metric").textContent,$("reading").textContent,$("elapsed").textContent].join(" "));
  }
  function stopTracking() {
    if (callback != null) clip.cancelVideoFrameCallback(callback);
    callback = null;
  }
  function trackFrame(_, frame) {
    callback = null;
    if (clip.paused || !player.open) return;
    readSample(frame.mediaTime);
    callback = clip.requestVideoFrameCallback(trackFrame);
  }
  clip.addEventListener("playing",() => {
    if (clip.requestVideoFrameCallback && callback == null && series)
      callback = clip.requestVideoFrameCallback(trackFrame);
  });
  clip.addEventListener("timeupdate",() => { if (callback == null) readSample(clip.currentTime); });
  clip.addEventListener("pause",() => { stopTracking(); readSample(clip.currentTime); });
  clip.addEventListener("seeked",() => readSample(clip.currentTime));
  scrub.oninput = () => seekFrame(scrub.valueAsNumber);
  function seekFrame(index) {
    if (!player.open || !Number.isFinite(clip.duration)) return;
    clip.pause();
    const last = Math.round(clip.duration * selected.rate) - 1;
    clip.currentTime = (Math.max(0,Math.min(last,index)) + 0.01) / selected.rate;
    readSample(clip.currentTime);
  }
  function stepFrame(delta) {
    seekFrame(Math.floor(clip.currentTime * selected.rate + 0.0001) + delta);
  }
  $("backFrame").onclick = () => stepFrame(-1);
  $("nextFrame").onclick = () => stepFrame(1);
  function showMoments(task) {
    $("moments").replaceChildren();
    for (const [frame,en,cn] of moments[task.id]) {
      const button = document.createElement("button"), time = document.createElement("time");
      time.textContent = (frame/task.rate).toFixed(2) + " s";
      time.dateTime = "PT" + (frame/task.rate).toFixed(3) + "S";
      button.append(time,text(en,cn));
      button.disabled = true;
      button.onclick = () => seekFrame(frame);
      $("moments").append(button);
    }
  }
  let angle;
  // Store an explicit pause in video-frame units. The source files stay relative.
  function bookmark(frame) {
    if (!player.open) return;
    const suffix = frame == null ? "" : "/" + frame;
    const hash = "#demo/" + selected.id + "/" + angle + suffix;
    if (location.hash !== hash) {
      try { history.replaceState(null,"",hash); } catch {}
    }
  }
  function bookmarkPause() {
    if (clip.paused && !clip.seeking && clip.readyState >= 2 && player.open) {
      const end = Math.round(clip.duration * selected.rate) - 1;
      bookmark(Math.min(end, Math.floor(clip.currentTime * selected.rate + 0.0001)));
    }
  }
  clip.addEventListener("pause",bookmarkPause);
  clip.addEventListener("seeked",bookmarkPause);
  clip.addEventListener("playing",() => bookmark());
  function switchCamera(id, start = false, frame = null) {
    if (!start && id === angle) return;
    const elapsed = frame != null ? (frame + 0.01) / selected.rate : start ? 0 : clip.currentTime;
    const resume = frame == null && (start || !clip.paused);
    const speed = clip.playbackRate;
    angle = id;
    choose("view", id);
    stopTracking();
    scrub.disabled = true;
    for (const b of all("#moments button, .frames button")) b.disabled = true;
    clip.pause();
    clip.src = media(selected.views[id]);
    clip.setAttribute("aria-label",text(...selected.name)+" · "+text(...angles[id]));
    clip.onloadedmetadata = () => {
      const last = Math.round(clip.duration * selected.rate) - 1;
      clip.currentTime = Math.min(elapsed, (last + 0.01) / selected.rate);
      $("signal").hidden = !series || last !== series.last;
      scrub.disabled = $("signal").hidden;
      readSample(clip.currentTime);
      for (const b of all("#moments button, .frames button")) b.disabled = false;
      clip.playbackRate = speed;
      bookmark(resume ? null : Math.min(last,Math.floor(elapsed * selected.rate + 0.0001)));
      if (resume && player.open) play(clip);
    };
    clip.load();
  }
  // A recipe only selects a built-in task. Importing it in Studio opens the
  // editable controls, with no shell command or local file binding.
  function studioRecipe(task) {
    const {sim,id,rate} = task;
    const setup = {schema:"s2h.recipe.v1",operation:"collect",out:id.toLowerCase(),width:320};
    if (sim === "mj") {
      return {...setup, backend:"mujoco", task:id, steps:rate === 25 ? 250 : 80, record_hz:rate};
    }
    if (["gym","control","suite"].includes(sim)) {
      return {...setup, operation:"example", backend:"mujoco", task:id, seed:1, images:true};
    }
    if (sim === "isaac") {
      if (id === "tower") {
        return {...setup, operation:"controls", backend:"isaac", variant:"tower", record_hz:rate};
      }
      return {...setup, backend:"isaac", variant:id === "Handover" ? "panda" : "desk",
        steps:id === "Handover" ? 1200 : 420, config:{preset:"minimal",record_hz:rate}};
    }
    return null;
  }
  function recipeLink(link,recipe) {
    link.hidden = !recipe;
    if (recipe) {
      link.download = "s2h-" + recipe.out + ".json";
      link.href = "data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(recipe,null,2)+"\n");
    } else {
      link.removeAttribute("href");
      link.removeAttribute("download");
    }
  }
  function showCommands(detail) {
    const native = selected.sim === "mj";
    const quick = native || ["gym","control","suite"].includes(selected.sim);
    $("stepsMode").hidden = !quick;
    $("stepsMode").textContent = detail ? text("Quick run","快速运行") :
      native ? text("Step by step · 960 px","分步命令 · 960 px") : text("Run Python script","运行 Python 脚本");
    $("stepsMode").setAttribute("aria-pressed", String(detail));
    $("run").textContent = quick && !detail
      ? "s2h example " + selected.id + " --out runs/" + selected.id
      : selected.run;
  }
  $("stepsMode").onclick = () => showCommands($("stepsMode").getAttribute("aria-pressed") !== "true");
  $("recipe").onclick = () => {
    $("recipeHint").hidden = false;
    $("recipeHint").textContent = text("Run s2h ui and choose Import recipe. Review the settings before starting the run.",
      "运行 s2h ui，选择「载入配置」，检查参数后再开始运行。");
  };
  function openTask(task, camera = Object.keys(task.views)[0], frame = null) {
    selected = task;
    $("taskName").textContent = text(...task.name);
    $("taskSim").textContent = task.robot ? "Gymnasium Robotics · " + task.robot : labels[task.sim];
    $("goal").textContent = text(...task.goal);
    showCommands(false);
    const recipe = studioRecipe(task);
    $("recipeHint").hidden = true;
    recipeLink($("recipe"),recipe);
    $("fps").textContent = task.rate + " Hz";
    showMoments(task);
    plotSeries(task);
    $("angles").replaceChildren();
    for (const id of Object.keys(task.views)) {
      const b = document.createElement("button");
      b.textContent = text(...angles[id]);
      b.dataset.view = id;
      b.onclick = () => switchCamera(id);
      $("angles").append(b);
    }
    if (!player.open) player.showModal();
    syncPreviews();
    player.scrollTop = 0;
    switchCamera(camera, true, frame);
  }
  function followBookmark() {
    const match = /^#demo\/([\w-]+)(?:\/([\w-]+)(?:\/(\d{1,7}))?)?$/.exec(location.hash);
    if (!match) {
      if (player.open) player.close();
      return;
    }
    const task = tasks.find(t => t.id === match[1]);
    if (!task || (match[2] && !Object.hasOwn(task.views,match[2]))) return;
    if (task.tile.hidden) {
      query.value="";
      filter = "all"; expanded = true;
      display();
    }
    if (!player.open) task.tile.scrollIntoView({block:"center",behavior:"instant"});
    const frame = match[3] == null ? (reduce.matches ? 0 : null) : Number(match[3]);
    openTask(task,match[2],frame);
  }
  function advance(n) {
    const filtered = matches();
    const group = filtered.includes(selected) ? filtered : tasks;
    openTask(group[(group.indexOf(selected) + n + group.length) % group.length]);
  }
  $("previous").onclick = () => advance(-1);
  $("next").onclick = () => advance(1);
  player.addEventListener("keydown", e => {
    if ((e.key === "," || e.key === ".") && !e.altKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      stepFrame(e.key === "." ? 1 : -1);
      return;
    }
    if (e.target === clip || e.target === scrub || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      advance(e.key === "ArrowRight" ? 1 : -1);
    }
  });
  $("setup").onclick = () => {
    if (selected.sim === "isaac") {
      trials.isaac = ({Handover:"panda-light",desk:"desk-batch"})[selected.id] || "studio";
    } else if (Object.hasOwn(trials,selected.sim)) trials[selected.sim] = selected.id;
    setInstall(selected.sim);
    player.close();
  };
  for (const dialog of all("dialog")) {
    dialog.querySelector(".dismiss").onclick = () => dialog.close();
    dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
    dialog.onclose = () => {
      if (dialog.open) return;
      if (dialog === player) {
        if (location.hash.startsWith("#demo/")) {
          try { history.replaceState(null,"","#demos"); } catch {}
        }
        stopTracking(); series = null;
        clip.pause(); clip.onloadedmetadata = null;
        clip.removeAttribute("src"); clip.load();
      }
      if (dialog === $("lab")) $("studyFrame").replaceChildren();
      if (dialog === $("sensor")) {
        // Let the triggering key or pointer event finish before unloading its frame.
        const old = $("measurement").firstElementChild;
        if (old) setTimeout(() => old.remove(), 150);
      }
      syncPreviews();
    };
  }
  function showShot(key) {
    shot = key;
    choose("shot", key);
    $("screen").src = media("media/"+key+(zh?".zh-CN":"")+".png");
    $("screen").alt = document.querySelector("#steps [aria-pressed=true]").textContent.trim();
  }
  all("[data-shot]").forEach(b => b.onclick = () => showShot(b.dataset.shot));
  $("zoom").onclick = () => {
    $("zoomed").src = $("screen").src;
    $("zoomed").alt = $("screen").alt;
    $("large").showModal(); syncPreviews();
  };
  function openInspector(title, asset, cursor, downloads=false, preview=null) {
    const frame=document.createElement("iframe");
    if (preview) frame.dataset.preview=preview;
    frame.setAttribute("sandbox",downloads?"allow-scripts allow-downloads":"allow-scripts");
    frame.title=$("sensorTitle").textContent=title;
    frame.src=media(local+asset)+text("#en/","#zh/")+cursor;
    $("measurement").replaceChildren(frame);
    $("sensor").showModal();
    syncPreviews();
  }
  for (const button of all("[data-measure]")) {
    button.onclick=()=>openInspector(text("Quarter-turn insertion · Frame 43","转向插装 · 第 43 帧"),
      "measure.html",button.dataset.measure);
  }
  function inspectRecording(asset,label) {
    if (!player.open || !series || scrub.disabled) return;
    clip.pause();
    readSample(clip.currentTime);
    openInspector(text(...selected.name)+" · "+label,asset,scrub.value+"/"+selected.id,true);
  }
  $("viewPath").onclick=()=>inspectRecording("paths.html",text("Motion path","运动轨迹"));
  $("viewContacts").onclick=()=>inspectRecording("contacts.html",text("Contact timeline","接触时间线"));
  const previews={
    "Reacher-v5":{tool:"paths.html",event:"s2h-path-seek",camera:"top",start:"18/Reacher-v5/1"},
    tower:{tool:"contacts.html",event:"s2h-contact-seek",camera:"detail",start:"80/tower"}
  };
  function preview(id,button) {
    const {tool,start}=previews[id];
    openInspector($(button).textContent.trim(),tool,start,true,id);
  }
  $("tryPaths").onclick=()=>preview("Reacher-v5","tryPaths");
  $("tryContacts").onclick=()=>preview("tower","tryContacts");
  window.addEventListener("message",e=>{
    const child=$("measurement").firstElementChild;
    const msg=e.data;
    if (!$("sensor").open || !child || child.contentWindow!==e.source ||
        !["s2h-path-seek","s2h-contact-seek"].includes(msg?.event) ||
        !Number.isInteger(msg.sample) || msg.sample<0) return;
    const id=child.dataset.preview;
    if (id) {
      const spec=previews[id];
      if (player.open || msg.task!==id || msg.event!==spec.event ||
          typeof S2H_SERIES==="undefined" || msg.sample>=S2H_SERIES[id].values.length) return;
      $("sensor").close();
      openTask(tasks.find(t=>t.id===id),spec.camera,msg.sample);
      return;
    }
    if (!player.open || msg.task!==selected.id || !series || msg.sample>series.last) return;
    $("sensor").close();
    seekFrame(msg.sample);
    scrub.focus({preventScroll:true});
  });
  $("studyOpen").onclick = () => {
    const frame = document.createElement("iframe");
    frame.title = $("lab").getAttribute("aria-label");
    if (bundle.study) {
      frame.setAttribute("sandbox","allow-scripts allow-popups allow-popups-to-escape-sandbox");
      const content = new TextDecoder().decode(Uint8Array.from(atob(media("study")), c => c.charCodeAt(0)));
      frame.srcdoc = content.replace("<html ", '<html data-initial="'+text("en","zh")+'" ')
        .replace(/src="(media\/[\w/-]+\.mp4)"/g, (_,name) => 'src="'+media(name)+'"')
        .replace("__EPISODE__",media("episode"));
    } else {
      // The adjacent page needs file: access to its local films. Its
      // optional episode player always runs in a separate sandbox.
      frame.src = "demo.html" + (zh ? "#zh" : "#en");
    }
    $("studyFrame").replaceChildren(frame);
    $("lab").showModal();
    syncPreviews();
  };
  const measurements = JSON.parse($("benchData").textContent);
  let resolution = "1280", protocol = "preview";
  function plot() {
    choose("size",resolution);
    choose("protocol",protocol);
    const row = measurements[protocol][resolution];
    const preview = protocol === "preview";
    const high = resolution === "1280";
    const duration = preview ? 60 : 20;
    $("studyWorkload").textContent = text(
      `Dual Panda handover · ${duration} s simulated · 3 views · ${duration*15} images · ${row.pairs} pairs`,
      `双 Panda 交接 · ${duration} 秒仿真 · 3 个视角 · ${duration*15} 张图像 · ${row.pairs} 组配对`);
    $("studyMethod").href = repo+"/blob/main/docs/benchmarks.md#"+text(protocol,preview?"交互预览":"无窗口");
    $("deferredLabel").textContent = preview && high ? text("Serial workers","分进程逐路补图")
      : !preview && !high ? text("In-session render","同进程逐路补图")
      : text("One render worker","单工作进程补图");
    for (const [key,values,digits,unit,delta] of [
      ["mem",row.memory,0,"MiB","vdelta"],["time",row.time,1,"s","tdelta"],
      ["control",row.control,2,"ms","cdelta"]
    ]) {
      const [a,b,change] = values;
      $(delta).textContent = (change < 0 ? "−" : change > 0 ? "+" : "") + Math.abs(change).toFixed(2)+"%";
      $(delta).classList.toggle("increase",change>0);
      const opts = {minimumFractionDigits:digits,maximumFractionDigits:digits};
      for (const [suffix,val] of [["A",a],["B",b]]) {
        const label = $(key+suffix);
        label.textContent = val.toLocaleString("en-US",opts)+" "+unit;
        label.previousElementSibling.style.setProperty("--fraction",String(val/Math.max(a,b)));
        const mode = suffix === "A" ? text("Three live cameras","三路实时渲染") : $("deferredLabel").textContent;
        label.parentElement.setAttribute("role","img");
        label.parentElement.setAttribute("aria-label",mode+" · "+label.textContent);
      }
    }
  }
  all("[data-size]").forEach(b => b.onclick = () => { resolution = b.dataset.size; plot(); });
  all("[data-protocol]").forEach(b => b.onclick = () => { protocol = b.dataset.protocol; plot(); });

  function closeMenu() {
    $("menu").setAttribute("aria-expanded","false");
    $("nav").classList.remove("open");
  }
  $("menu").onclick = () => $("menu").setAttribute("aria-expanded",String($("nav").classList.toggle("open")));
  document.addEventListener("click",e => { if (!e.target.closest("#menu")) closeMenu(); });
  document.addEventListener("keydown",e => {
    if (e.key === "Escape" && $("nav").classList.contains("open")) { closeMenu(); $("menu").focus(); }
  });
  const links = all("nav a");
  function markSection() {
    const bottom = window.innerHeight + scrollY >= document.documentElement.scrollHeight - 3;
    const active = bottom ? links[links.length-1] :
      links.filter(a => $(a.hash.slice(1)).getBoundingClientRect().top <= innerHeight*.3).pop() || links[0];
    for (const a of links) {
      if (a === active) a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    }
  }
  addEventListener("scroll",markSection,{passive:true});
  addEventListener("resize",markSection);
  for (const b of all("[data-copy]")) {
    b.onclick = async () => {
      const source = $(b.dataset.copy);
      const value = source.textContent;
      let copied = false;
      try { await navigator.clipboard.writeText(value); copied = true; }
      catch {
        const range = document.createRange(); range.selectNodeContents(source);
        const s = getSelection(); s.removeAllRanges(); s.addRange(range);
        try { copied = document.execCommand("copy"); } catch {}
        if (copied) s.removeAllRanges();
      }
      const message = copied ? text("Copied","已复制") : text("Select and copy the command","请选择并复制命令");
      b.innerHTML = icon(copied?"check":"copy");
      b.setAttribute("title", message);
      (b.closest("dialog") || document.body).append($("notice"));
      $("notice").textContent = message;
      setTimeout(() => { b.innerHTML=icon("copy"); $("notice").textContent=""; b.removeAttribute("title"); },1600);
    };
  }
  for (const el of all("[data-zh]")) el.dataset.en = el.textContent;
  for (const el of all("[data-label]")) el.dataset.aria = el.getAttribute("aria-label");
  function language(cn) {
    zh = cn;
    document.documentElement.lang = zh ? "zh-CN" : "en";
    $("locale").querySelector("span").textContent = text("中文","English");
    document.title = text("Sim2Hand — Robot simulation tools for MuJoCo and Isaac Sim","Sim2Hand — MuJoCo 与 Isaac Sim 机器人仿真工具箱");
    for (const el of all("[data-zh]")) el.textContent = text(el.dataset.en,el.dataset.zh);
    for (const el of all("[data-label]")) el.setAttribute("aria-label",text(el.dataset.aria,el.dataset.label));
    if (take) pairLabels();
    else setTake(heroKey);
    setInstall(install); display(); showShot(shot); plot(); markSection();
  }
  $("locale").onclick = () => {
    language(!zh);
    try { localStorage.setItem("s2h.language",zh?"zh":"en"); } catch {}
  };
  let preference;
  try { preference = localStorage.getItem("s2h.language"); } catch {}
  const param = new URL(location.href).searchParams.get("lang");
  language((param || preference || navigator.language).toLowerCase().startsWith("zh"));
  addEventListener("hashchange",followBookmark);
  followBookmark();
})();
