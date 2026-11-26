const dropZone = document.getElementById("dropZone");
const browseTrigger = document.getElementById("browseTrigger");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const modeSelect = document.getElementById("modeSelect");
const dropHint = document.getElementById("dropHint");
const resetBtn = document.getElementById("resetBtn");
const logoutBtn = document.getElementById("logoutBtn");
const downloadBtn = document.getElementById("downloadBtn");
const progressWrap = document.getElementById("progressWrap");
const progressText = document.getElementById("progressText");
const totalDocsPill = document.getElementById("totalDocsPill");
const totalFoldersPill = document.getElementById("totalFoldersPill");
const statusBadgeEl = document.getElementById("statusBadge");
const filterTabs = document.getElementById("filterTabs");
const emptyState = document.getElementById("emptyState");
const foldersGrid = document.getElementById("foldersGrid");

const docDialog = document.getElementById("docDialog");
const dialogFilename = document.getElementById("dialogFilename");
const dialogMeta = document.getElementById("dialogMeta");
const dialogKeywords = document.getElementById("dialogKeywords");
const dialogPreview = document.getElementById("dialogPreview");
const folderSelect = document.getElementById("folderSelect");
const customFolderInput = document.getElementById("customFolderInput");
const moveBtn = document.getElementById("moveBtn");

let currentState = { total_documents: 0, total_folders: 0, known_categories: [], folders: [] };
let activeFilter = "ALL";
let activeDoc = null;
let pendingFiles = null;

function createSvgIcon(type, className) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.75");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  if (className) svg.setAttribute("class", className);

  if (type === "folder") {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z");
    svg.appendChild(p);
  } else if (type === "file") {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z");
    const poly = document.createElementNS(ns, "polyline");
    poly.setAttribute("points", "14 2 14 8 20 8");
    svg.append(p, poly);
  } else if (type === "star") {
    const poly = document.createElementNS(ns, "polygon");
    poly.setAttribute("points", "12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2");
    poly.setAttribute("fill", "currentColor");
    svg.setAttribute("width", "11");
    svg.setAttribute("height", "11");
    svg.appendChild(poly);
  }
  return svg;
}

function setLoading(isLoading, message = "Analyzing & sorting documents with ML...") {
  progressWrap.hidden = !isLoading;
  progressText.textContent = message;
  statusBadgeEl.textContent = isLoading ? "Sorting..." : "ML Ready";
}

function renderFilterTabs(folders) {
  filterTabs.innerHTML = "";
  if (folders.length === 0) return;

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = `filter-tab${activeFilter === "ALL" ? " active" : ""}`;
  allBtn.textContent = "All Folders";
  allBtn.addEventListener("click", () => {
    activeFilter = "ALL";
    renderState(currentState);
  });
  filterTabs.appendChild(allBtn);

  for (const folder of folders) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `filter-tab${activeFilter === folder.name ? " active" : ""}`;
    btn.textContent = folder.name;
    btn.addEventListener("click", () => {
      activeFilter = folder.name;
      renderState(currentState);
    });
    filterTabs.appendChild(btn);
  }
}

function renderState(state) {
  currentState = state;
  totalDocsPill.textContent = `${state.total_documents} ${state.total_documents === 1 ? "file" : "files"}`;
  totalFoldersPill.textContent = `${state.total_folders} ${state.total_folders === 1 ? "folder" : "folders"}`;

  const hasDocs = state.total_documents > 0;
  emptyState.hidden = hasDocs;
  downloadBtn.setAttribute("aria-disabled", hasDocs ? "false" : "true");

  if (activeFilter !== "ALL" && !state.folders.some((f) => f.name === activeFilter)) {
    activeFilter = "ALL";
  }

  renderFilterTabs(state.folders);

  const visibleFolders =
    activeFilter === "ALL"
      ? state.folders
      : state.folders.filter((f) => f.name === activeFilter);

  foldersGrid.innerHTML = "";
  for (const folder of visibleFolders) {
    const card = document.createElement("article");
    card.className = "folder-card";

    const header = document.createElement("div");
    header.className = "folder-header";

    const title = document.createElement("div");
    title.className = "folder-title";
    title.append(createSvgIcon("folder", "folder-svg"), document.createTextNode(folder.name));

    const count = document.createElement("span");
    count.className = "folder-count";
    count.textContent = `${folder.count} ${folder.count === 1 ? "file" : "files"}`;

    header.append(title, count);

    const list = document.createElement("ul");
    list.className = "doc-list";

    for (const doc of folder.documents) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "doc-item";
      btn.addEventListener("click", () => openDocDialog(doc));

      const top = document.createElement("div");
      top.className = "doc-item-top";

      const nameWrap = document.createElement("div");
      nameWrap.className = "doc-name-wrap";

      const name = document.createElement("span");
      name.className = "doc-name";
      name.textContent = doc.filename;

      nameWrap.append(createSvgIcon("file", "doc-svg"), name);

      const conf = document.createElement("span");
      conf.className = "doc-conf";
      conf.append(
        createSvgIcon("star"),
        document.createTextNode(`${Math.round((doc.confidence || 0) * 100)}%`)
      );

      top.append(nameWrap, conf);

      const kws = document.createElement("div");
      kws.className = "doc-kws";
      kws.textContent =
        doc.keywords && doc.keywords.length > 0
          ? `Keywords: ${doc.keywords.join(", ")}`
          : doc.method;

      btn.append(top, kws);
      li.appendChild(btn);
      list.appendChild(li);
    }

    card.append(header, list);
    foldersGrid.appendChild(card);
  }
}

function openDocDialog(doc) {
  activeDoc = doc;
  dialogFilename.textContent = doc.filename;
  dialogMeta.textContent = `Folder: ${doc.folder} • ${doc.method} • Confidence: ${Math.round(
    (doc.confidence || 0) * 100
  )}%`;

  dialogKeywords.innerHTML = "";
  for (const kw of doc.keywords || []) {
    const chip = document.createElement("span");
    chip.className = "kw-chip";
    chip.textContent = kw;
    dialogKeywords.appendChild(chip);
  }

  const allFolders = new Set([
    ...(currentState.known_categories || []),
    ...(currentState.folders || []).map((f) => f.name),
  ]);
  folderSelect.innerHTML = "";
  for (const name of Array.from(allFolders).sort()) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    if (name === doc.folder) opt.selected = true;
    folderSelect.appendChild(opt);
  }

  customFolderInput.value = "";
  dialogPreview.textContent = doc.preview || "(No text preview available)";
  docDialog.showModal();
}

async function fetchDocuments() {
  const res = await fetch("/api/documents");
  if (res.status === 401) {
    window.location.href = "/login";
    return;
  }
  if (res.ok) {
    renderState(await res.json());
  }
}

async function uploadFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }
  formData.append("mode", modeSelect.value || "cluster");

  setLoading(true, `Sorting ${fileList.length} document(s) with Machine Learning...`);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    if (res.status === 401) {
      window.location.href = "/login";
      return;
    }
    if (!res.ok) throw new Error("Upload failed");
    renderState(await res.json());
  } catch (err) {
    alert("Error sorting documents: " + err.message);
  } finally {
    setLoading(false);
    fileInput.value = "";
    pendingFiles = null;
    dropHint.textContent = "Drop files here or click to browse";
  }
}

browseTrigger.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

uploadBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  if (pendingFiles && pendingFiles.length > 0) {
    uploadFiles(pendingFiles);
  } else {
    fileInput.click();
  }
});

dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files.length > 0) {
    uploadFiles(e.target.files);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  uploadFiles(e.dataTransfer.files);
});

resetBtn.addEventListener("click", async () => {
  setLoading(true, "Clearing all sorted documents...");
  try {
    const res = await fetch("/api/reset", { method: "POST" });
    if (res.status === 401) {
      window.location.href = "/login";
      return;
    }
    if (!res.ok) throw new Error("Failed to clear documents");
    activeFilter = "ALL";
    renderState(await res.json());
  } catch (err) {
    alert("Error clearing documents: " + err.message);
  } finally {
    setLoading(false);
  }
});

if (logoutBtn) {
  logoutBtn.addEventListener("click", async () => {
    await fetch("/api/logout", { method: "POST" });
    window.location.href = "/login";
  });
}

moveBtn.addEventListener("click", async () => {
  if (!activeDoc) return;
  const targetFolder = customFolderInput.value.trim() || folderSelect.value;
  if (!targetFolder) return;

  const res = await fetch("/api/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ doc_id: activeDoc.id, target_folder: targetFolder }),
  });
  if (res.ok) {
    renderState(await res.json());
    docDialog.close();
  }
});

docDialog.addEventListener("click", (e) => {
  if (e.target === docDialog) docDialog.close();
});

fetchDocuments();
