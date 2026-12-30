// Animate a local transcript. Commands are never executed.
const rows = [...document.querySelectorAll(".session li")];
const steps = [...document.querySelectorAll(".steps button")];
const play = document.querySelector("#play");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const commands = rows.map(row => row.querySelector("code").textContent);
let step = 0, length = 0, running = !motion.matches, timer;

function render() {
  clearTimeout(timer);
  const command = commands[step];
  const typing = length < command.length;
  const ended = !typing && step === rows.length - 1;
  if (ended) running = false;
  rows.forEach((row, i) => {
    row.classList.toggle("future", i > step);
    row.classList.toggle("typing", i === step && typing);
    steps[i].toggleAttribute("aria-current", i === step);
    if (i === step) steps[i].setAttribute("aria-current", "step");
    const code = row.querySelector("code");
    if (i === step && typing) {
      const front = document.createElement("span");
      const rest = document.createElement("span");
      front.className = "typed";
      rest.className = "tail";
      front.textContent = command.slice(0, length);
      rest.textContent = command.slice(length);
      code.replaceChildren(front, rest);
    } else if (code.firstElementChild) {
      code.textContent = commands[i];
    }
  });
  play.textContent = running ? "Pause" : ended ? "Replay" : "Play";
  play.classList.toggle("playing", running);
  if (running) timer = setTimeout(() => {
    if (typing) length++;
    else { step++; length = 0; }
    render();
  }, typing ? 32 : 1550);
}

steps.forEach((button, i) => button.onclick = () => {
  running = false;
  step = i;
  length = commands[i].length;
  render();
});
play.onclick = () => {
  if (step === rows.length - 1 && length === commands[step].length) {
    step = length = 0;
  }
  running = !running;
  render();
};
motion.onchange = () => { if (motion.matches) steps.at(-1).click(); };
document.querySelector(".controls").hidden = false;
if (motion.matches) steps.at(-1).click();
else render();
