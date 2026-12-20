(() => {
  function revealSection() {
    const id = location.hash.slice(1);
    const target = document.getElementById(id);
    if (!target) return;
    if (id === "real-data") document.getElementById("real-results").open = true;
    for (let node = target; node; node = node.parentElement) {
      if (node.tagName === "DETAILS") node.open = true;
    }
  }
  window.addEventListener("hashchange", revealSection);
  revealSection();
})();
