const menu = document.querySelector("#menu");
document.addEventListener("click", (e) => {
  if (!menu.contains(e.target) || e.target.closest("a")) menu.open = false;
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && menu.open) {
    menu.open = false;
    menu.querySelector("summary").focus();
  }
});
menu.addEventListener("focusout", (e) => {
  if (e.relatedTarget && !menu.contains(e.relatedTarget)) menu.open = false;
});
const theme = document.querySelector("#theme");
function setDark(dark) {
  document.documentElement.classList.toggle("dark", dark);
  theme.setAttribute("aria-pressed", dark);
}
try {
  setDark(localStorage.theme === "dark");
} catch {}
theme.onclick = () => {
  setDark(!document.documentElement.classList.contains("dark"));
  try {
    localStorage.theme = document.documentElement.classList.contains("dark")
      ? "dark"
      : "light";
  } catch {}
};
