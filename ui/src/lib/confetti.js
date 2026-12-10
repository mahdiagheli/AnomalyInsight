export function burstConfetti(x, y, tint) {
  const colors = ["#0f0f12", "#ffffff", tint || "#f4d0dc", "#e7b4c4", "#f3e2b0", "#d5e3f8"];
  const bits = [];
  for (let i = 0; i < 34; i += 1) {
    const bit = document.createElement("i");
    bit.className = "confetti-bit";
    bit.style.left = `${x}px`;
    bit.style.top = `${y}px`;
    bit.style.background = colors[i % colors.length];
    bit.style.setProperty("--dx", `${(Math.random() * 200 - 100).toFixed(0)}px`);
    bit.style.setProperty("--dy", `${(-30 - Math.random() * 140).toFixed(0)}px`);
    bit.style.setProperty("--rot", `${(Math.random() * 520 - 180).toFixed(0)}deg`);
    document.body.appendChild(bit);
    bits.push(bit);
  }
  window.setTimeout(() => bits.forEach((bit) => bit.remove()), 860);
}
