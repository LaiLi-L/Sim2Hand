const choices = [...document.querySelectorAll("[data-base]")];
function selectBaseline(base) {
  for (const option of choices) {
    option.setAttribute("aria-pressed", String(option.dataset.base === base));
  }
  for (const cell of document.querySelectorAll("b[data-a]")) {
    cell.textContent = cell.dataset[base];
    cell.dataset.increase = String(parseFloat(cell.textContent) < 0);
  }
  for (const comparison of document.querySelectorAll("[data-comparison]")) {
    comparison.hidden = comparison.dataset.comparison !== base;
  }
  languageState = () => base === "b" ? "1" : "0";
}
for (const option of choices) {
  option.addEventListener("click", () => selectBaseline(option.dataset.base));
}
selectBaseline(fragment?.[2] === "1" ? "b" : "a");
