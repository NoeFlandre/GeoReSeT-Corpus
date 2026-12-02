// Runs once when the page loads: dark mode, then a three-step tour on the first visit (remembered locally).
() => {
  document.body.classList.add("dark");
  const STEPS = [
    ["#gx-world", "Each hexagon is a place. The brighter it glows, the more its sentences describe the land. Click one to read them."],
    ["#gx-search", "Describe a landscape in any language. The closest sentences light up in pink on the map, best first in the panel."],
    ["#gx-surprise", "Or jump to a random place. Filters, citation and downloads are below the map."],
  ];
  if (localStorage.getItem("gx-toured")) return;
  let box;
  const end = () => {
    localStorage.setItem("gx-toured", "1");
    document.querySelectorAll(".gx-spot").forEach((e) => e.classList.remove("gx-spot"));
    box?.remove();
  };
  const show = (i) => {
    document.querySelectorAll(".gx-spot").forEach((e) => e.classList.remove("gx-spot"));
    box?.remove();
    if (i >= STEPS.length) return end();
    const target = document.querySelector(STEPS[i][0]);
    if (!target) return end();
    target.classList.add("gx-spot");
    const r = target.getBoundingClientRect();
    box = document.createElement("div");
    box.className = "gx-tour";
    box.innerHTML = `<p></p><button class="gx-next">${i + 1 < STEPS.length ? "Next" : "Start exploring"}</button>` +
      `<button class="gx-skip">Skip</button>`;
    box.querySelector("p").textContent = STEPS[i][1];
    box.style.top = `${Math.min(window.innerHeight - 180, Math.max(12, r.top + 16))}px`;
    box.style.left = `${Math.min(window.innerWidth - 340, Math.max(12, r.left + 16))}px`;
    box.querySelector(".gx-next").onclick = () => show(i + 1);
    box.querySelector(".gx-skip").onclick = end;
    document.body.appendChild(box);
  };
  setTimeout(() => show(0), 1200);
}
