"use strict";

/* The "View nn.c" dialog both pages share. It fetches the canonical source
 * once, highlights it with c_highlighter.js, and marks the dialog with
 * data-source="loaded" when done. */
(() => {
  const SOURCE_URL = "assets/nn.c";
  const button = document.querySelector("#source-button");
  const dialog = document.querySelector("#source-dialog");
  const closeButton = document.querySelector("#source-close-button");
  const code = document.querySelector("#source-code");
  const status = document.querySelector("#source-status");
  let loading = false;

  async function loadSource() {
    if (loading || dialog.dataset.source === "loaded") return;
    loading = true;
    status.textContent = "Loading the canonical nn.c implementation…";
    try {
      const response = await fetch(SOURCE_URL, {
        cache: "no-store",
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error(`${SOURCE_URL} returned ${response.status}`);
      const source = await response.text();
      code.replaceChildren(highlightCSource(source));
      const lines = source.endsWith("\n")
        ? source.slice(0, -1).split("\n").length
        : source.split("\n").length;
      status.textContent = `nn.c · ${lines.toLocaleString()} lines · shown in full`;
      dialog.dataset.source = "loaded";
    } catch (error) {
      console.error(error);
      code.textContent = "Could not load nn.c.";
      status.textContent = error.message;
    } finally {
      loading = false;
    }
  }

  button.addEventListener("click", () => {
    if (!dialog.open) dialog.showModal();
    void loadSource();
  });
  closeButton.addEventListener("click", () => dialog.close());
})();
