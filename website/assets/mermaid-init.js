// Draws the ```mermaid diagrams (dependency diagrams in docs/methods.md).
// pymdownx.superfences writes each as <pre class="mermaid"><code>...</code></pre>;
// mermaid reads the element's HTML, so the <code> wrapper is removed first.
mermaid.initialize({ startOnLoad: false, theme: "neutral" });
window.addEventListener("load", function () {
  document.querySelectorAll("pre.mermaid").forEach(function (el) {
    el.textContent = el.textContent;
  });
  mermaid.run({ querySelector: "pre.mermaid" });
});
