(() => {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const {cameras, clips, samples, fps} = data;
  const video = $("clip"), camera = $("camera"), episode = $("segment");
  const scrub = $("scrub"), sample = $("sample");
  let part, frame = 0, ready = false, pendingPlay = false, problem = "", raf = 0;
  $("task").textContent = data.task || "Sim2Hand";
  $("episodes").hidden = clips.length === 1;
  clips.forEach((p,i) => episode.add(new Option(String(p.segment), String(i))));
  cameras.forEach((name,i) => camera.add(new Option(name, String(i))));
  sample.max = samples - 1;
  const seconds = n => (n / fps).toFixed(3) + " s";

  function labels() {
    const playing = !video.paused && !video.ended;
    $("play").setAttribute("aria-label",tr(playing ? "暂停" : "播放"));
    $("start").hidden = playing;
    $("stop").hidden = !playing;
    $("warning").hidden = !problem;
    $("warning").textContent = tr(problem);
  }
  function read(i) {
    frame = Math.max(0, Math.min(part.samples - 1, i));
    scrub.value = frame;
    sample.value = part.start + frame;
    $("clock").value = seconds(frame) + " / " + seconds(part.samples);
    $("prev").disabled = !ready || frame === 0;
    $("next").disabled = !ready || frame === part.samples - 1;
    scrub.disabled = $("play").disabled = !ready;
  }
  function follow() {
    if (!ready || video.paused || video.ended) return;
    read(Math.floor(video.currentTime * fps + 1e-6));
    raf = requestAnimationFrame(follow);
  }
  function seek(i) {
    video.pause();
    pendingPlay = false;
    read(i);
    // Seek inside the displayed frame, including the first frame after a reset.
    if (ready) video.currentTime = (frame + .1) / fps;
  }
  function toggle() {
    if (!ready) return;
    if (!video.paused) return video.pause();
    if (video.ended || frame === part.samples - 1) seek(0);
    video.play().catch(labels);
  }
  function load(index, at, play=false) {
    video.pause();
    ready = false; pendingPlay = play;
    episode.value = index;
    part = clips[index];
    const name = part.files[Number(camera.value)];
    // Only generated sibling filenames are used. A task label never becomes a URL.
    if (!/^[\w-]+(?:\.part-\d+)?\.mp4$/.test(name)) throw new Error("Invalid clip name");
    $("file").textContent = $("file").href = name;
    scrub.max = part.samples - 1;
    read(at);
    problem = "";
    $("rate").textContent = "";
    labels();
    video.src = name;
  }
  function go(index) {
    const n = Math.min(samples - 1, Math.max(0,index));
    const k = clips.findIndex(p => n < p.start + p.samples);
    const i = n - clips[k].start;
    if (part === clips[k]) seek(i);
    else load(k, i);
  }

  video.onloadedmetadata = () => {
    if (!video.readyState) return;
    if (!Number.isFinite(video.duration) || Math.abs(video.duration * fps - part.samples) > .25) {
      problem = "视频长度与录制不符，请检查文件。";
      labels();
      return;
    }
    ready = true;
    video.playbackRate = Number($("speed").value);
    $("rate").textContent = video.videoWidth + " × " + video.videoHeight + " · " + Number(fps.toFixed(4)) + " fps";
    const resume = pendingPlay;
    seek(frame);
    if (resume) video.play().catch(labels);
  };
  video.onerror = () => {
    problem = "无法播放此机位。请将原始 MP4 和此页面放在同一个文件夹中，用支持 H.264 的浏览器打开。";
    ready = pendingPlay = false;
    read(frame);
    labels();
  };
  video.onplay = () => { cancelAnimationFrame(raf); labels(); follow(); };
  video.onpause = () => { cancelAnimationFrame(raf); labels(); };
  video.onended = () => { read(part.samples - 1); labels(); };
  $("speed").onchange = e => { video.playbackRate = Number(e.target.value); };
  $("play").onclick = video.onclick = toggle;
  $("prev").onclick = () => seek(frame - 1);
  $("next").onclick = () => seek(frame + 1);
  scrub.oninput = () => seek(Number(scrub.value));
  camera.onchange = () => load(Number(episode.value),frame,pendingPlay || !video.paused);
  episode.onchange = () => load(Number(episode.value),0);
  sample.onfocus = () => video.pause();
  $("jump").onsubmit = e => { e.preventDefault(); go(sample.valueAsNumber); };
  document.addEventListener("s2h-language", labels);
  document.onkeydown = e => {
    if (e.ctrlKey || e.altKey || e.metaKey || e.target.matches("select,input,button,a")) return;
    if (e.key === " ") { e.preventDefault(); toggle(); }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(frame + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
    }
  };
  go(Number(fragment?.[2] || 0));
})();
