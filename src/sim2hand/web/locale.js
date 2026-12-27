/* Translate the built-in interface only, before any episode data is inserted. */
const messages = __STRINGS__;
const fragment = location.hash.match(/^#(en|zh)(?:\/(\d+))?$/);
const lang = fragment ? fragment[1] : navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
const english = lang === "en";
const tr = (key) => (english && Object.hasOwn(messages, key) ? messages[key] : key);
document.documentElement.lang = english ? "en" : "zh-CN";
if (english) {
  const walk = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    if (["SCRIPT", "STYLE"].includes(node.parentElement.tagName)) continue;
    const label = node.nodeValue.trim(),
      key = Object.hasOwn(messages, label) ? label : label.replace(/\s+/g, " ");
    if (Object.hasOwn(messages, key)) node.nodeValue = node.nodeValue.replace(label, messages[key]);
  }
  for (const attr of ["alt", "placeholder", "aria-label", "title"]) {
    for (const el of document.querySelectorAll("[" + attr + "]")) {
      el.setAttribute(attr, tr(el.getAttribute(attr)));
    }
  }
}
let languageState = () => "";
const langButton = document.getElementById("language");
langButton.textContent = english ? "中文" : "EN";
langButton.lang = english ? "zh-CN" : "en";
langButton.onclick = () => {
  const state = languageState();
  location.hash = (english ? "zh" : "en") + (state === "" ? "" : "/" + state);
  location.reload();
};
