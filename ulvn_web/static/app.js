const STAGES = ["ingest", "encode", "index", "analyze", "matrix", "prune", "package"];

let selectedFiles = [];
const eventSources = new Map();
const jobLogs = new Map();

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse-btn");
const fileSummary = document.getElementById("file-summary");
const submitBtn = document.getElementById("submit-btn");
const videoOptions = document.getElementById("video-options");
const indexTypeEl = document.getElementById("index_type");
const numThreadsEl = document.getElementById("num_threads");
const warnIndexType = document.getElementById("warn-index-type");
const warnNumThreads = document.getElementById("warn-num-threads");
const jobForm = document.getElementById("job-form");
const uploadProgressWrap = document.getElementById("upload-progress-wrap");
const uploadFill = document.getElementById("upload-fill");
const uploadPct = document.getElementById("upload-pct");
const jobsList = document.getElementById("jobs-list");

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function updateSelectedFiles(files) {
  selectedFiles = Array.from(files || []);
  if (selectedFiles.length === 0) {
    fileSummary.classList.add("hidden");
    videoOptions.classList.add("hidden");
    submitBtn.disabled = true;
    return;
  }
  const totalBytes = selectedFiles.reduce((acc, f) => acc + f.size, 0);
  fileSummary.textContent = `${selectedFiles.length} file(s) selected (${formatBytes(totalBytes)})`;
  fileSummary.classList.remove("hidden");
  const hasVideo = selectedFiles.some((f) => f.name.toLowerCase().endsWith(".mp4"));
  videoOptions.classList.toggle("hidden", !hasVideo);
  submitBtn.disabled = false;
}

browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});
dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => updateSelectedFiles(fileInput.files));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  updateSelectedFiles(e.dataTransfer.files);
});

indexTypeEl.addEventListener("change", () => {
  warnIndexType.classList.toggle("hidden", indexTypeEl.value !== "hnsw");
});
numThreadsEl.addEventListener("input", () => {
  warnNumThreads.classList.toggle("hidden", Number(numThreadsEl.value) <= 1);
});

async function loadDefaults() {
  try {
    const res = await fetch("/api/defaults");
    const data = await res.json();
    const badge = document.getElementById("device-badge");
    const dev = data.device_info || {};
    badge.textContent = dev.cuda_available
      ? `GPU: ${dev.device_name}`
      : `CPU Mode (${dev.device_name || "no CUDA"})`;
  } catch (err) {
    console.error("Failed to load defaults", err);
  }
}

jobForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (selectedFiles.length === 0) return;

  const fd = new FormData();
  for (const f of selectedFiles) {
    fd.append("files", f, f.name);
  }
  const fields = [
    "output_name", "arch", "img_width", "img_height", "batch_size",
    "device", "index_type", "num_threads", "add_back_threshold",
    "video_fps", "video_frame_step", "video_max_frames",
  ];
  for (const name of fields) {
    const el = document.getElementById(name);
    if (el) fd.append(name, el.value);
  }
  fd.append("binary_matrix", document.getElementById("binary_matrix").checked ? "true" : "false");
  fd.append("skip_prune", document.getElementById("skip_prune").checked ? "true" : "false");

  submitBtn.disabled = true;
  uploadProgressWrap.classList.remove("hidden");
  uploadFill.style.width = "0%";
  uploadPct.textContent = "0%";

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/jobs");
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.round((ev.loaded / ev.total) * 100);
      uploadFill.style.width = `${pct}%`;
      uploadPct.textContent = `${pct}%`;
    }
  };
  xhr.onload = async () => {
    uploadProgressWrap.classList.add("hidden");
    submitBtn.disabled = false;
    if (xhr.status >= 200 && xhr.status < 300) {
      updateSelectedFiles([]);
      fileInput.value = "";
      await refreshJobs();
    } else {
      alert(`Upload failed: ${xhr.responseText}`);
    }
  };
  xhr.onerror = () => {
    uploadProgressWrap.classList.add("hidden");
    submitBtn.disabled = false;
    alert("Network error during upload.");
  };
  xhr.send(fd);
});

function renderStepper(currentStage, status) {
  const curIdx = STAGES.indexOf(currentStage);
  return STAGES.map((st, idx) => {
    let cls = "step-chip";
    if (status === "completed" || (curIdx >= 0 && idx < curIdx)) cls += " done";
    else if (idx === curIdx && status === "running") cls += " active";
    return `<span class="${cls}">${st}</span>`;
  }).join("");
}

function connectJobSSE(jobId) {
  if (eventSources.has(jobId)) return;
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  eventSources.set(jobId, es);

  es.addEventListener("update", (ev) => {
    const payload = JSON.parse(ev.data);
    if (payload.log_chunk) {
      const prev = jobLogs.get(jobId) || "";
      jobLogs.set(jobId, prev + payload.log_chunk);
    }
    updateJobCard(payload.job);
  });

  es.addEventListener("done", (ev) => {
    const job = JSON.parse(ev.data);
    es.close();
    eventSources.delete(jobId);
    updateJobCard(job);
  });

  es.onerror = () => {
    es.close();
    eventSources.delete(jobId);
  };
}

function updateJobCard(job) {
  const el = document.getElementById(`job-${job.job_id}`);
  if (!el) return;
  el.outerHTML = renderJobCard(job);
  const logEl = document.getElementById(`log-${job.job_id}`);
  if (logEl) logEl.scrollTop = logEl.scrollHeight;
}

function renderJobCard(job) {
  const pct = Math.round(job.overall_progress || 0);
  const isActive = job.status === "queued" || job.status === "running";
  const logText = jobLogs.get(job.job_id) || "";
  const outName = (job.params && job.params.output_name) || `${job.job_id.slice(0, 8)}.topograph`;

  return `
    <div id="job-${job.job_id}" class="job-item">
      <div class="job-top">
        <span class="job-title">${outName} <span class="muted">(${job.job_id.slice(0, 8)})</span></span>
        <span class="status-pill status-${job.status}">${job.status}</span>
      </div>
      <div class="stepper">${renderStepper(job.stage, job.status)}</div>
      <div class="progress-wrap">
        <div class="progress-label">
          <span>${job.message || ""}</span>
          <span>${pct}%</span>
        </div>
        <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
      </div>
      <div class="job-actions">
        ${isActive ? `<button class="danger-btn" onclick="cancelJob('${job.job_id}')">Cancel</button>` : ""}
        ${job.status === "completed" ? `<a class="primary-btn" style="text-decoration:none" href="/api/jobs/${job.job_id}/download">Download .topograph</a>` : ""}
        <a class="secondary-btn" style="text-decoration:none" href="/api/jobs/${job.job_id}/log" target="_blank">Full Log</a>
        ${!isActive ? `<button class="secondary-btn" onclick="deleteJob('${job.job_id}')">Delete</button>` : ""}
      </div>
      ${logText ? `<pre id="log-${job.job_id}" class="log-box">${escapeHtml(logText.slice(-8000))}</pre>` : ""}
      ${job.status === "completed" ? `<img class="preview-img" src="/api/jobs/${job.job_id}/preview" alt="Graph preview" onerror="this.style.display='none'" />` : ""}
    </div>
  `;
}

function escapeHtml(str) {
  return str.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

async function cancelJob(jobId) {
  await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  await refreshJobs();
}

async function deleteJob(jobId) {
  await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
  jobLogs.delete(jobId);
  await refreshJobs();
}

async function refreshJobs() {
  const res = await fetch("/api/jobs");
  const jobs = await res.json();
  if (!jobs.length) {
    jobsList.innerHTML = `<p class="muted">No jobs yet.</p>`;
    return;
  }
  for (const job of jobs) {
    if (!jobLogs.has(job.job_id)) {
      const logRes = await fetch(`/api/jobs/${job.job_id}/log`);
      if (logRes.ok) {
        jobLogs.set(job.job_id, await logRes.text());
      }
    }
  }
  jobsList.innerHTML = jobs.map(renderJobCard).join("");
  for (const job of jobs) {
    if (job.status === "queued" || job.status === "running") {
      connectJobSSE(job.job_id);
    }
  }
}

document.getElementById("refresh-btn").addEventListener("click", refreshJobs);
loadDefaults();
refreshJobs();
