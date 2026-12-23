"use strict";

const $ = (id) => document.getElementById(id);
const capability = location.pathname.split("/").filter(Boolean)[0];
const base = `${location.origin}/${encodeURIComponent(capability)}/`;
const jobsUrl = `${base}api/jobs`;
const state = {
  file: null, id: null, pages: 0, page: 1, revision: 0,
  boxes: new Map(), matches: [], searched: null, drawing: null, busy: false,
};
let searchSequence = 0;

function toast(message, error = false) {
  const element = $("toast");
  element.textContent = message;
  element.classList.toggle("error", error);
  element.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.add("hidden"), 5000);
}

async function request(url, options = {}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}

function show(section) {
  for (const id of ["setup", "processing", "review"]) $(id).classList.toggle("hidden", id !== section);
}

function workflow() {
  return document.querySelector('input[name="kind"]:checked').value;
}

function setFile(file) {
  if (file && (!file.name.toLowerCase().endsWith(".pdf") || file.size > 100 * 1024 * 1024 || !file.size)) {
    toast("Choose a non-empty PDF under 100 MB.", true);
    return;
  }
  state.file = file;
  $("file-info").classList.toggle("hidden", !file);
  if (file) {
    $("file-name").textContent = file.name;
    $("file-size").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready to process`;
  } else {
    $("file-input").value = "";
  }
  updateStart();
}

function updateStart() {
  $("start").disabled = !state.file || (workflow() === "specification" && !$("azure-consent").checked);
}

document.querySelectorAll('input[name="kind"]').forEach((input) => {
  input.addEventListener("change", () => {
    document.querySelectorAll(".workflow").forEach((label) => {
      label.classList.toggle("selected", label.querySelector("input").checked);
    });
    $("spec-options").classList.toggle("hidden", workflow() !== "specification");
    updateStart();
  });
});
$("azure-consent").addEventListener("change", updateStart);
$("file-input").addEventListener("change", (event) => setFile(event.target.files[0] || null));
$("remove-file").addEventListener("click", () => setFile(null));
const drop = $("drop-zone");
for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (event) => {
  event.preventDefault();
  drop.classList.add("dragging");
});
for (const name of ["dragleave", "drop"]) drop.addEventListener(name, (event) => {
  event.preventDefault();
  drop.classList.remove("dragging");
});
drop.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0] || null));

$("start").addEventListener("click", async () => {
  if (!state.file) return;
  state.id = null;
  const file = state.file;
  const params = new URLSearchParams({
    kind: workflow(), name: file.name,
    consent: $("azure-consent").checked ? "yes" : "no",
    visual: $("visual-llm").checked ? "yes" : "no",
  });
  show("processing");
  $("processing-name").textContent = file.name;
  $("process-title").textContent = "Working on it.";
  $("process-message").textContent = "Uploading and processing your document. This can take a few minutes.";
  $("process-spinner").classList.remove("hidden");
  $("back-setup").classList.add("hidden");
  $("process-log").classList.add("hidden");
  try {
    const result = await request(`${jobsUrl}?${params}`, {
      method: "POST", headers: { "Content-Type": "application/pdf", "X-Redaction-Request": capability },
      body: file,
    });
    state.id = result.id;
    poll(result.id);
  } catch (error) {
    failed(error.message);
  }
});

function failed(message) {
  $("process-spinner").classList.add("hidden");
  $("process-title").textContent = "Processing stopped.";
  $("process-message").textContent = message;
  $("back-setup").classList.remove("hidden");
}

async function poll(id) {
  if (state.id !== id) return;
  try {
    const job = await request(`${jobsUrl}/${id}`);
    if (job.status === "ready") {
      state.pages = job.pages;
      state.page = 1;
      state.revision = job.revision;
      state.boxes.clear();
      state.matches = [];
      state.searched = null;
      $("search-term").value = "";
      $("search-status").textContent = "Search results will be highlighted on the page.";
      $("review-name").textContent = `${job.name} · ${job.kind === "drawing" ? "Drawing" : "Specification"} · ${job.pages} page${job.pages === 1 ? "" : "s"}`;
      $("manual-notice").classList.toggle("hidden", !job.manual_edits);
      show("review");
      renderPage();
    } else if (job.status === "failed") {
      failed(job.message);
    } else {
      $("process-message").textContent = job.message;
      setTimeout(() => poll(id), 1200);
    }
  } catch (error) {
    failed(error.message);
  }
}

$("show-log").addEventListener("click", async () => {
  if (!state.id) return;
  try {
    const result = await request(`${jobsUrl}/${state.id}/log`);
    $("process-log").textContent = result.log || "Processing log is not yet available.";
    $("process-log").classList.toggle("hidden");
  } catch (error) { toast(error.message, true); }
});
$("back-setup").addEventListener("click", () => { state.id = null; show("setup"); });
$("new-document").addEventListener("click", () => {
  if (state.busy) return;
  state.id = null;
  setFile(null);
  show("setup");
});
$("download").addEventListener("click", () => {
  if (!state.busy && state.id) location.href = `${jobsUrl}/${state.id}/download`;
});

function currentBoxes() {
  if (!state.boxes.has(state.page)) state.boxes.set(state.page, []);
  return state.boxes.get(state.page);
}

function renderPage() {
  $("page-input").value = state.page;
  $("page-input").max = state.pages;
  $("page-total").textContent = `/ ${state.pages}`;
  $("prev").disabled = state.page <= 1 || state.busy;
  $("next").disabled = state.page >= state.pages || state.busy;
  const url = `${jobsUrl}/${state.id}/image?page=${state.page}&revision=${state.revision}`;
  $("original-image").src = `${url}&source=original`;
  $("redacted-image").src = `${url}&source=redacted`;
  $("revision-label").textContent = state.revision ? "MANUALLY EDITED" : "ENGINE OUTPUT";
  renderOverlay();
}

function renderOverlay() {
  const overlay = $("overlay");
  overlay.replaceChildren();
  const add = (rect, className) => {
    const element = document.createElement("div");
    element.className = className;
    element.style.left = `${rect[0] * 100}%`;
    element.style.top = `${rect[1] * 100}%`;
    element.style.width = `${(rect[2] - rect[0]) * 100}%`;
    element.style.height = `${(rect[3] - rect[1]) * 100}%`;
    overlay.append(element);
  };
  state.matches.filter((match) => match.page === state.page).forEach((match) => add(match.rect, "match"));
  currentBoxes().forEach((box) => add(box, "mark"));
  if (state.drawing) add(state.drawing.rect, "mark");
  const count = currentBoxes().length;
  $("box-count").textContent = String(count).padStart(2, "0");
  $("clear-boxes").disabled = !count || state.busy;
  $("apply-boxes").disabled = !count || state.busy;
  $("redact-matches").disabled = !state.searched || !state.matches.length || state.busy;
}

function changePage(page) {
  if (state.busy || !Number.isInteger(page) || page < 1 || page > state.pages) {
    $("page-input").value = state.page;
    return;
  }
  if (page !== state.page) searchSequence++;
  if (state.searched && state.searched.scope === "page" && page !== state.page) {
    state.matches = [];
    state.searched = null;
    $("search-status").textContent = "Search again to find text on this page.";
  }
  state.page = page;
  renderPage();
}
$("prev").addEventListener("click", () => changePage(state.page - 1));
$("next").addEventListener("click", () => changePage(state.page + 1));
$("page-input").addEventListener("change", (event) => changePage(Number(event.target.value)));
$("zoom").addEventListener("change", (event) => {
  document.querySelectorAll(".paper-area").forEach((area) => {
    area.style.setProperty("--zoom", `${event.target.value}%`);
  });
});
const paperAreas = document.querySelectorAll(".paper-area");
let syncingScroll = false;
paperAreas.forEach((area, index) => area.addEventListener("scroll", () => {
  if (syncingScroll) return;
  const other = paperAreas[1 - index];
  syncingScroll = true;
  other.scrollTop = area.scrollTop;
  other.scrollLeft = area.scrollLeft;
  requestAnimationFrame(() => { syncingScroll = false; });
}));

function point(event) {
  const rect = $("overlay").getBoundingClientRect();
  return [
    Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
    Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
  ];
}
function boxFrom(start, end) {
  return [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
    Math.max(start[0], end[0]), Math.max(start[1], end[1])];
}
$("overlay").addEventListener("pointerdown", (event) => {
  if (state.busy || event.button !== 0 || !$("redacted-image").complete) return;
  event.preventDefault();
  const start = point(event);
  state.drawing = { start, rect: [...start, ...start], pointer: event.pointerId };
  event.currentTarget.setPointerCapture(event.pointerId);
});
$("overlay").addEventListener("pointermove", (event) => {
  if (!state.drawing || state.drawing.pointer !== event.pointerId) return;
  state.drawing.rect = boxFrom(state.drawing.start, point(event));
  renderOverlay();
});
function finishBox(event, cancelled) {
  if (!state.drawing || state.drawing.pointer !== event.pointerId) return;
  const rect = state.drawing.rect;
  if (!cancelled && rect[2] - rect[0] > 0.003 && rect[3] - rect[1] > 0.003) currentBoxes().push(rect);
  state.drawing = null;
  renderOverlay();
}
$("overlay").addEventListener("pointerup", (event) => finishBox(event, false));
$("overlay").addEventListener("pointercancel", (event) => finishBox(event, true));
$("clear-boxes").addEventListener("click", () => { state.boxes.set(state.page, []); renderOverlay(); });

function clearSearch() {
  searchSequence++;
  state.matches = [];
  state.searched = null;
  $("search-status").textContent = "Search results will be highlighted on the page.";
  renderOverlay();
}
$("search-term").addEventListener("input", clearSearch);
document.querySelectorAll('input[name="scope"]').forEach((input) => input.addEventListener("change", clearSearch));
async function search() {
  const term = $("search-term").value.trim();
  if (!term) return toast("Enter a word or phrase to search.", true);
  const scope = document.querySelector('input[name="scope"]:checked').value;
  const searchPage = state.page;
  const sequence = ++searchSequence;
  try {
    const params = new URLSearchParams({ term, scope, page: String(state.page) });
    const result = await request(`${jobsUrl}/${state.id}/search?${params}`);
    if (sequence !== searchSequence) return;
    if (result.revision !== state.revision) throw new Error("The document changed. Refresh and search again.");
    state.matches = result.matches;
    state.searched = { term, scope, page: searchPage };
    const pages = new Set(result.matches.map((item) => item.page)).size;
    $("search-status").textContent = `${result.matches.length} match${result.matches.length === 1 ? "" : "es"} across ${pages} page${pages === 1 ? "" : "s"}.`;
    renderOverlay();
  } catch (error) { toast(error.message, true); }
}
$("search-button").addEventListener("click", search);
$("search-term").addEventListener("keydown", (event) => { if (event.key === "Enter") search(); });

async function apply(kind) {
  if (state.busy) return;
  const search = kind === "search" ? state.searched : null;
  const boxes = kind === "boxes" ? currentBoxes() : [];
  if ((!search || !state.matches.length) && !boxes.length) return;
  if (search && search.scope === "page" && search.page !== state.page) {
    return toast("Search again on the current page.", true);
  }
  if (!confirm("Permanently remove the selected content? Touched drawing lines may also be removed.")) return;
  state.busy = true;
  renderOverlay();
  $("download").disabled = true;
  try {
    const result = await request(`${jobsUrl}/${state.id}/apply`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Redaction-Request": capability },
      body: JSON.stringify({
        page: state.page, boxes, term: search ? search.term : "",
        scope: search ? search.scope : "page", revision: state.revision,
      }),
    });
    state.revision = result.revision;
    state.boxes.clear();
    searchSequence++;
    state.matches = [];
    state.searched = null;
    $("search-status").textContent = "Search results will be highlighted on the page.";
    $("manual-notice").classList.remove("hidden");
    toast(`Applied ${result.count} redaction${result.count === 1 ? "" : "s"}. Review the result.`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    state.busy = false;
    $("download").disabled = false;
    renderPage();
  }
}
$("apply-boxes").addEventListener("click", () => apply("boxes"));
$("redact-matches").addEventListener("click", () => apply("search"));
