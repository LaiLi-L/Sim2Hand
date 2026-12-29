/* In a sandboxed offline viewer, switch language without reloading data. */
const messages = __STRINGS__;
const fragment = location.hash.match(/^#(en|zh)(?:\/(\d+))?__TASK_SUFFIX__$/);
let lang = fragment ? fragment[1] : navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
let english = lang === "en";
const tr = (key) => (english && Object.hasOwn(messages, key) ? messages[key] : key);
const langButton = document.getElementById("language");
const liveLabels = [];

// Collect labels before inserting any user data.
const walk = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
for (let node = walk.nextNode(); node; node = walk.nextNode()) {
  if (["SCRIPT", "STYLE"].includes(node.parentElement.tagName)) continue;
  const original = node.nodeValue;
  const label = original.trim();
  const key = Object.hasOwn(messages, label) ? label : label.replace(/\s+/g, " ");
  if (!Object.hasOwn(messages, key)) continue;
  const translated = original.replace(label, messages[key]);
  liveLabels.push(() => { node.nodeValue = english ? translated : original; });
}
for (const attr of ["alt", "placeholder", "aria-label", "title"]) {
  for (const el of document.querySelectorAll("[" + attr + "]")) {
    const source = el.getAttribute(attr);
    if (Object.hasOwn(messages, source)) liveLabels.push(() => el.setAttribute(attr, tr(source)));
  }
}
function refreshLabels() {
  document.documentElement.lang = english ? "en" : "zh-CN";
  langButton.textContent = english ? "中文" : "EN";
  langButton.lang = english ? "zh-CN" : "en";
  for (const refresh of liveLabels) refresh();
}
refreshLabels();
langButton.onclick = () => {
  lang = english ? "zh" : "en";
  english = !english;
  refreshLabels();
  document.dispatchEvent(new Event("s2h-language"));
};
