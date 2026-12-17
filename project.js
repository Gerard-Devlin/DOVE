const sectionLinks = [...document.querySelectorAll(".section-index a")];
const sections = sectionLinks.map(link => document.getElementById(link.hash.slice(1)));
const header = document.querySelector(".site-header");

function updateSection() {
  if (!sections.length || !header) return;
  const top = header.getBoundingClientRect().bottom + 48;
  let current = sections[0];
  for (const section of sections) {
    if (section.getBoundingClientRect().top <= top) current = section;
  }
  const documentBottom = document.documentElement.scrollHeight;
  if (window.scrollY + window.innerHeight >= documentBottom - 3) {
    current = sections[sections.length - 1];
  }
  for (const link of sectionLinks) {
    if (link.hash === "#" + current.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

let scheduled = false;
window.addEventListener("scroll", () => {
  if (!scheduled) {
    scheduled = true;
    window.requestAnimationFrame(() => {
      updateSection();
      scheduled = false;
    });
  }
}, { passive: true });
updateSection();

const copy = document.querySelector("#copy-citation");
const bibtex = document.querySelector("#bibtex");
const status = document.querySelector("#copy-status");

if (navigator.clipboard && copy && bibtex && status) {
  let confirmationTimer;
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtex.innerText.trim());
      copy.setAttribute("data-copied", "");
      status.textContent = "BibTeX copied to clipboard.";
      window.clearTimeout(confirmationTimer);
      confirmationTimer = window.setTimeout(() => {
        copy.removeAttribute("data-copied");
        status.textContent = "";
      }, 1600);
    } catch {
      bibtex.focus();
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "BibTeX selected. Use your keyboard to copy.";
    }
  });
}

const menu = document.querySelector(".menu-toggle");
const navigation = document.querySelector("#header-navigation");
const mobile = window.matchMedia("(max-width: 51rem)");

function setMenu(open) {
  menu.hidden = !mobile.matches;
  navigation.inert = mobile.matches && !open;
  menu.setAttribute("aria-expanded", String(mobile.matches && open));
  menu.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
}

menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") !== "true"));
navigation.addEventListener("click", event => {
  if (mobile.matches && event.target.closest("a")) setMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    setMenu(false);
    menu.focus();
  }
});
mobile.addEventListener("change", () => setMenu(false));
setMenu(false);

function updateHeader() {
  header.toggleAttribute("data-scrolled", window.scrollY > 12);
}
window.addEventListener("scroll", updateHeader, { passive: true });
updateHeader();

const figureDialog = document.querySelector(".figure-dialog");
const enlargedFigure = figureDialog.querySelector("img");
const figureTitle = figureDialog.querySelector("h2");
const figureCaption = figureDialog.querySelector(".figure-dialog-caption");
const paperFigures = document.querySelectorAll(".paper-figure a");

for (const link of paperFigures) {
  link.addEventListener("click", event => {
    if (!figureDialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const image = link.querySelector("img");
    figureTitle.textContent = link.closest("section").querySelector("h2").textContent;
    figureCaption.textContent = link.closest("figure").querySelector("figcaption").textContent;
    enlargedFigure.src = link.href;
    enlargedFigure.alt = image.alt;
    figureDialog.showModal();
  });
}
figureDialog.addEventListener("click", event => {
  if (event.target === figureDialog) figureDialog.close();
});

const revealTargets = document.querySelectorAll(
  ".article-content section > h2, .paper-figure, .chart-tabs, .citation-box",
);
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const revealObserver = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      revealObserver.unobserve(target);
      target.setAttribute("data-scroll-reveal", "");
    }
  }, { rootMargin: "0px 0px -36px", threshold: .08 });
  revealTargets.forEach(target => revealObserver.observe(target));
}
