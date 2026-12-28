const form = document.querySelector("form");
const steps = [...form.querySelectorAll("section")];
const next = form.querySelector("[type=submit]");
const prev = document.querySelector("#prev");
const panel = document.querySelector(".paper");
const results = document.querySelector("#results");
const report = document.querySelector("#report");
const error = form.querySelector("[role=alert]");
const progress = form.querySelector("progress");
const actions = {
  predict: "Estimate score",
  disparity: "Calculate disparity",
  profiling: "View profile",
};
let index = 0;
function updateSlider(input) {
  const wrapper = input.closest(".slider");
  wrapper.querySelector("output").value = input.value;
  input.style.setProperty(
    "--fill",
    (100 * (input.value - input.min)) / (input.max - input.min) + "%",
  );
  if (input.name.startsWith("desired_")) {
    const current = form.elements[input.name.replace("desired_", "current_")];
    wrapper.querySelector("small").innerHTML =
      "<span>1</span>Current rating · " + current.value + "<span>7</span>";
  }
}
function show(i, focus = true) {
  index = i;
  form.hidden = false;
  results.hidden = true;
  steps.forEach((step, n) => (step.hidden = n !== i));
  form.querySelector(".kicker").textContent =
    "Step " + (i + 1) + " of " + steps.length;
  progress.max = steps.length;
  progress.value = i + 1;
  error.textContent = "";
  prev.hidden = !i;
  next.textContent = i === steps.length - 1 ? actions[form.id] : "Continue →";
  steps[i].querySelectorAll("[type=range]").forEach(updateSlider);
  if (focus) focusPanel();
}
function focusPanel() {
  panel.focus({ preventScroll: true });
  panel.scrollIntoView({ block: "start" });
}
form.oninput = (e) => {
  if (e.target.type === "range") updateSlider(e.target);
};
prev.onclick = () => show(index - 1);
document.querySelector("#edit").onclick = () => show(0);
document.querySelector("#reset").onclick = () => {
  form.reset();
  report.replaceChildren();
  show(0);
};
show(0, false);
form.onsubmit = async (e) => {
  e.preventDefault();
  if (next.disabled) return;
  if (index < steps.length - 1) return show(index + 1);
  const data = Object.fromEntries(new FormData(form));
  error.textContent = "";
  next.disabled = prev.disabled = true;
  steps[index].inert = true;
  next.textContent = "Calculating…";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch(form.action, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(String(response.status));
    const result = await response.json();
    report.replaceChildren();
    const render = {
      predict: prediction,
      profiling: profile,
      disparity: disparity,
    };
    render[form.id](result);
    results.hidden = false;
    form.hidden = true;
    focusPanel();
  } catch (err) {
    error.textContent =
      err.message === "503"
        ? "The prediction models are unavailable. Please try again later."
        : "We couldn’t calculate this result. Your answers are still here. Check your connection and try again.";
  } finally {
    clearTimeout(timer);
    next.disabled = prev.disabled = false;
    steps[index].inert = false;
    next.textContent = actions[form.id];
  }
};
function add(tag, text, parent = report) {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}
function list(title, items) {
  if (!items.length) return;
  add("h3", title);
  const ul = add("ul", "");
  items.forEach((item) => add("li", item, ul));
}
function bar(label, value, percent) {
  const row = add("div", label[0].toUpperCase() + label.slice(1));
  row.className = "barlabel";
  add("b", value, row);
  const track = add("div", "");
  track.className = "track";
  add("div", "", track).style.width = percent + "%";
}
function prediction(r) {
  add("h2", r.category + " range");
  add("strong", r.prediction + " / 10");
  const model = form.querySelector(":checked[type=radio]").nextElementSibling
    .firstChild.textContent;
  add("p", model + " estimate · trained on scores from 1 to 10");
  if (r.confidence != null) add("p", "Model confidence " + r.confidence + "%");
  add(
    "p",
    "The app labels scores up to 3 low, above 3 through 6 moderate, and above 6 high. It applies these thresholds before rounding.",
  );
  add(
    "p",
    "The score reflects patterns in the training data. It cannot determine whether you have anxiety.",
  );
}
function disparity(r) {
  add("h2", r.interpretation);
  add("strong", r.disparity_coefficient + " points");
  add(
    "p",
    "Average gap on a 1–7 scale. A negative gap means the current rating exceeds the desired rating.",
  );
  bar(
    "Current average",
    r.current_average + " / 7",
    (100 * r.current_average) / 7,
  );
  bar(
    "Desired average",
    r.desired_average + " / 7",
    (100 * r.desired_average) / 7,
  );
  list(
    "Largest positive gaps",
    r.top_areas.map(
      (a) =>
        a.name + " · " + a.current + " → " + a.desired + " (+" + a.gap + ")",
    ),
  );
  list(
    "At or above target",
    r.strong_areas.map((a) => a.name + " · " + a.current + " → " + a.desired),
  );
  add("h3", "Gaps by area");
  const table = add("table", "");
  const head = table.insertRow();
  for (const name of ["Area", "Now", "Goal", "Gap"]) add("th", name, head);
  for (const input of form.querySelectorAll("[name^=current_]")) {
    const row = table.insertRow();
    const key = input.name.slice(8);
    const gap =
      r.individual_disparities[
        key
          .split("_")
          .map((s) => s[0].toUpperCase() + s.slice(1))
          .join(" ")
      ];
    add("th", input.labels[0].textContent, row);
    add("td", input.value, row);
    add("td", form.elements["desired_" + key].value, row);
    add("td", gap > 0 ? "+" + gap : gap, row);
  }
  add("h3", "Reflection");
  add("p", r.advice);
}
function profile(r) {
  const top = r.dominant.profile;
  const tied = r.dominant.score === r.secondary.score;
  add("h2", tied ? "Shared top score" : top.name);
  add(
    "p",
    "Each bar shows a share of all rating points. Each trait group has 20 ratings worth up to 9 points each.",
  );
  for (const group of [r.dominant, r.secondary, r.weakest])
    bar(
      group.type,
      group.score + " pts · " + group.percentage + "%",
      group.percentage,
    );
  add("h3", "Balance · " + r.balance_score + "%");
  add(
    "p",
    "The closer your highest and lowest totals, the nearer this score is to 100%.",
  );
  if (tied)
    add(
      "p",
      "The first tied group in survey order is shown below. It has no lead over the other top score.",
    );
  if (tied) add("h3", top.name);
  add(
    "p",
    "In Sheldon’s framework, this pattern has the following interpretation.",
  );
  add("p", top.description);
  list("Possible strengths", top.strengths);
  list("Growth areas", top.weaknesses);
  list("Ideas to explore", r.recommendations);
  add("h3", "Communication and persuasion");
  add("p", top.persuasion);
  add("h3", "Stress management");
  add("p", r.stress_management);
}
