function draw(canvas, t = 0, x = 0, y = 0) {
  const c = canvas.getContext("2d"),
    { sin, cos, PI } = Math,
    tau = PI * 2;
  c.clearRect(0, 0, canvas.width, canvas.height);
  const s = canvas.width / 700;
  c.setTransform(s, 0, 0, s, canvas.width / 2, canvas.height / 2);
  const tilt = 0.57 + 0.08 * sin(t) + y * 0.2;
  // Each section is an ellipse in the ring's radial/vertical plane.
  // Project its two axes directly, avoiding per-vertex trigonometry.
  c.rotate(-Math.PI / 12);
  const n = 560;
  const ct = cos(tilt),
    st = sin(tilt);
  for (let i = 0; i < n; i++) {
    const u = (tau * i) / n;
    const angle = u - 0.6 + 0.09 * sin(t * 0.6) + x * 0.18;
    const twist = 2.5 * u + 0.52 + 0.23 * sin(t * 0.7);
    const a = cos(twist),
      b = sin(twist);
    const r = 165 + 18 * cos(3 * u + 0.7) + 10 * sin(2 * u);
    const warm = (1 + sin(angle + 2.8)) * 0.5;
    c.strokeStyle =
      "hsla(" +
      (247 + 139 * warm) +
      "," +
      (31 + 39 * warm) +
      "%," +
      (35 + 24 * warm + 6 * sin(3 * u)) +
      "%,.61)";
    c.lineWidth = 0.81;
    c.beginPath();
    const dx = cos(angle),
      dy = sin(angle) * ct;
    const height = 71 * sin(4 * u + 0.7);
    c.save();
    c.transform(
      a * dx,
      a * dy - b * st,
      -b * dx,
      -b * dy - a * st,
      r * dx,
      r * dy - height * st,
    );
    c.ellipse(0, 0, 132, 51, 0, 0, tau);
    c.restore();
    c.closePath();
    c.stroke();
  }
  c.resetTransform();
}

const canvas = document.querySelector("canvas");

const pause = document.querySelector("#pause");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
let paused = motion.matches,
  visible = false,
  frame,
  last = 0,
  time = 0,
  x = 0,
  y = 0,
  targetX = 0,
  targetY = 0;
function tick(now) {
  frame = requestAnimationFrame(tick);
  if (now - last < 49) return;
  time += Math.min(80, now - last) * 0.00035;
  last = now;
  x += (targetX - x) * 0.14;
  y += (targetY - y) * 0.14;
  draw(canvas, time, x, y + Math.min(1, scrollY / 600) * 0.6);
}
function sync() {
  cancelAnimationFrame(frame);
  pause.setAttribute(
    "aria-label",
    paused ? "Play animation" : "Pause animation",
  );
  if (visible && !paused && !document.hidden)
    frame = requestAnimationFrame(tick);
}
if (canvas.getContext("2d")) {
  if (innerWidth < 620) {
    canvas.width = 840;
    canvas.height = 720;
  }
  draw(canvas);
  pause.hidden = false;
  pause.onclick = () => {
    paused = !paused;
    sync();
  };
  motion.onchange = () => {
    paused = motion.matches;
    sync();
  };
  document.addEventListener("visibilitychange", sync);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(canvas.parentElement);
  canvas.onpointermove = (e) => {
    targetX = e.offsetX / canvas.clientWidth - 0.5;
    targetY = e.offsetY / canvas.clientHeight - 0.5;
  };
  canvas.onpointerleave = () => {
    targetX = targetY = 0;
  };
} else {
  const still = new Image();
  still.alt = "";
  still.src = "/static/reflection.webp";
  canvas.replaceWith(still);
}
