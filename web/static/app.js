(() => {
  "use strict";

  const PALETTE = ["#38bdf8", "#f59e0b", "#a78bfa", "#34d399", "#f472b6", "#fb7185"];
  const state = {
    mode: "live", // "live" | "simulate" | "upload"
    config: null,
    activeModel: "V4-ZeroCal",
    safeguardsEnabled: true,
    thresholds: {},
    ws: null,
    liveStream: null,
    captureTimer: null,
    awaitingReply: false,
    lastSendTs: 0,
    liveHistory: [], // last 60s (600 pts)
    liveStartTs: 0,
    simHistory: [], // last 60s (600 pts)
    simSelectedFile: null,
    simUploadedId: null,
    simRunning: false,
    simPaused: false,
    simHasFrame: false,
    simDurationSec: 0,
    lastBeepTs: 0,
    audioCtx: null,
    selectedFile: null,
    uploadJobId: null,
    uploadResult: null,
    uploadPollTimer: null,
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    tabLiveBtn: $("tabLiveBtn"),
    tabSimBtn: $("tabSimBtn"),
    tabUploadBtn: $("tabUploadBtn"),
    gatePill: $("gatePill"),
    devicePill: $("devicePill"),
    connPill: $("connPill"),
    modelList: $("modelList"),
    showExpChk: $("showExpChk"),
    thrSlider: $("thrSlider"),
    thrVal: $("thrVal"),
    thrNote: $("thrNote"),
    resetOofThrBtn: $("resetOofThrBtn"),
    safeguardsChk: $("safeguardsChk"),
    safeguardsLbl: $("safeguardsLbl"),
    liveControlsPanel: $("liveControlsPanel"),
    simControlsPanel: $("simControlsPanel"),
    uploadControlsPanel: $("uploadControlsPanel"),
    camSelect: $("camSelect"),
    startCamBtn: $("startCamBtn"),
    stopCamBtn: $("stopCamBtn"),
    recalBtn: $("recalBtn"),
    resetStreamBtn: $("resetStreamBtn"),
    mirrorChk: $("mirrorChk"),
    contoursChk: $("contoursChk"),
    beepChk: $("beepChk"),
    simDemoSelect: $("simDemoSelect"),
    simDropZone: $("simDropZone"),
    simFileInput: $("simFileInput"),
    browseSimBtn: $("browseSimBtn"),
    simSelectedFileLbl: $("simSelectedFileLbl"),
    startSimBtn: $("startSimBtn"),
    pauseSimBtn: $("pauseSimBtn"),
    stopSimBtn: $("stopSimBtn"),
    restartSimBtn: $("restartSimBtn"),
    simRecalBtn: $("simRecalBtn"),
    simStatusLbl: $("simStatusLbl"),
    simTimeLbl: $("simTimeLbl"),
    simProgFill: $("simProgFill"),
    simContoursChk: $("simContoursChk"),
    simBeepChk: $("simBeepChk"),
    dropZone: $("dropZone"),
    videoFileInput: $("videoFileInput"),
    browseVideoBtn: $("browseVideoBtn"),
    selectedFileLbl: $("selectedFileLbl"),
    sampleSelect: $("sampleSelect"),
    calibModeSelect: $("calibModeSelect"),
    usePairedRefChk: $("usePairedRefChk"),
    refFileInput: $("refFileInput"),
    compareBox: $("compareBox"),
    analyzeBtn: $("analyzeBtn"),
    uploadProgWrap: $("uploadProgWrap"),
    uploadProgFill: $("uploadProgFill"),
    uploadProgMsg: $("uploadProgMsg"),
    exportBtns: $("exportBtns"),
    exportCsvBtn: $("exportCsvBtn"),
    exportMp4Btn: $("exportMp4Btn"),
    alertBanner: $("alertBanner"),
    alertText: $("alertText"),
    alertRight: $("alertRight"),
    calGuardNotice: $("calGuardNotice"),
    stageTitle: $("stageTitle"),
    streamRateLbl: $("streamRateLbl"),
    liveVideo: $("liveVideo"),
    simFrameImg: $("simFrameImg"),
    uploadVideo: $("uploadVideo"),
    overlayCanvas: $("overlayCanvas"),
    stagePlaceholder: $("stagePlaceholder"),
    calProgressStrip: $("calProgressStrip"),
    calProgressFill: $("calProgressFill"),
    activeModelTag: $("activeModelTag"),
    probBigVal: $("probBigVal"),
    verdictPill: $("verdictPill"),
    probGaugeFill: $("probGaugeFill"),
    probGaugeThr: $("probGaugeThr"),
    kpiRaw: $("kpiRaw"),
    kpiRelEar: $("kpiRelEar"),
    kpiPerclos: $("kpiPerclos"),
    kpiLatency: $("kpiLatency"),
    kpiTracking: $("kpiTracking"),
    kpiBuffer: $("kpiBuffer"),
    roiImg: $("roiImg"),
    eyesImg: $("eyesImg"),
    mouthImg: $("mouthImg"),
    attnStrip: $("attnStrip"),
    chartTitle: $("chartTitle"),
    chartHint: $("chartHint"),
    timelineCanvas: $("timelineCanvas"),
    uploadSummaryPanel: $("uploadSummaryPanel"),
    uploadSummaryMeta: $("uploadSummaryMeta"),
    uploadKpiRow: $("uploadKpiRow"),
    compareTbody: $("compareTbody"),
  };

  function initAttnStrip() {
    el.attnStrip.innerHTML = "";
    for (let i = 0; i < 30; i++) {
      const bar = document.createElement("div");
      bar.className = "attn-bar";
      bar.style.height = "4px";
      bar.style.background = "#1e293b";
      el.attnStrip.appendChild(bar);
    }
  }

  function renderAttnStrip(attn30) {
    if (!attn30 || attn30.length !== 30) return;
    const bars = el.attnStrip.children;
    const maxW = Math.max(0.06, ...attn30);
    for (let i = 0; i < 30; i++) {
      const norm = Math.min(1, attn30[i] / maxW);
      bars[i].style.height = `${Math.max(3, Math.round(norm * 26))}px`;
      if (norm > 0.65) bars[i].style.background = "#ef4444";
      else if (norm > 0.35) bars[i].style.background = "#f59e0b";
      else if (norm > 0.12) bars[i].style.background = "#38bdf8";
      else bars[i].style.background = "#334155";
    }
  }

  function playWebAudioBeep() {
    const beepEnabled = state.mode === "simulate" ? el.simBeepChk.checked : el.beepChk.checked;
    if (!beepEnabled) return;
    const now = performance.now();
    if (now - state.lastBeepTs < 2000) return;
    state.lastBeepTs = now;
    try {
      if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (state.audioCtx.state === "suspended") state.audioCtx.resume();
      const osc = state.audioCtx.createOscillator();
      const gain = state.audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(1040, state.audioCtx.currentTime);
      gain.gain.setValueAtTime(0.08, state.audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, state.audioCtx.currentTime + 0.22);
      osc.connect(gain);
      gain.connect(state.audioCtx.destination);
      osc.start();
      osc.stop(state.audioCtx.currentTime + 0.22);
    } catch (_) {}
  }

  function getModelSpec(key) {
    return (state.config?.models || []).find((m) => m.key === key);
  }

  function badgeClass(badge) {
    if (badge === "Recommended") return "badge badge-rec";
    if (badge === "Calibration-Free") return "badge badge-zero";
    if (badge === "Calibrated") return "badge badge-cal";
    if (badge === "Experimental") return "badge badge-exp";
    return "badge badge-base";
  }

  function renderCompareBox() {
    const models = state.config?.models || [];
    el.compareBox.innerHTML = "";
    models.forEach((m) => {
      const lbl = document.createElement("label");
      lbl.className = "toggle-inline";
      const checked = ["V4-StartupCal30s", "V2-ZeroCal", "V1-Baseline"].includes(m.key) ? "checked" : "";
      lbl.innerHTML = `<input type="checkbox" class="cmp-chk" value="${m.key}" ${checked}/><span>${m.key}</span>`;
      el.compareBox.appendChild(lbl);
    });
  }

  function renderModelDeck() {
    const models = state.config?.models || [];
    const showExp = el.showExpChk.checked;
    el.modelList.innerHTML = "";
    models.forEach((m) => {
      if (!showExp && m.is_experimental && m.key !== state.activeModel) return;
      const card = document.createElement("div");
      card.className = `model-card${m.key === state.activeModel ? " active" : ""}`;
      card.innerHTML = `
        <div class="mc-top">
          <div class="mc-title"><span class="mc-hotkey">${m.hotkey}</span>${m.key}</div>
          <span class="${badgeClass(m.badge)}">${m.badge}</span>
        </div>
        <div class="mc-sub">${m.tag} (${m.params}, ${m.window})</div>
      `;
      card.onclick = () => selectModel(m.key);
      el.modelList.appendChild(card);
    });
  }

  function syncSafeguardsUi() {
    el.safeguardsChk.checked = state.safeguardsEnabled;
    el.safeguardsLbl.textContent = state.safeguardsEnabled ? "Real-Time Safeguards: ON" : "Real-Time Safeguards: OFF (Raw)";
    const row = el.safeguardsChk.closest(".safeguard-row");
    if (row) row.classList.toggle("off", !state.safeguardsEnabled);
    if (!state.safeguardsEnabled) {
      el.gatePill.textContent = "Safeguards: OFF (Raw)";
      el.gatePill.className = "pill pill-warn";
    }
  }

  function setSafeguards(enabled) {
    state.safeguardsEnabled = Boolean(enabled);
    syncSafeguardsUi();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: "set_safeguards", enabled: state.safeguardsEnabled }));
    }
  }

  function syncThresholdUi() {
    const spec = getModelSpec(state.activeModel);
    const thr = state.thresholds[state.activeModel] ?? spec?.default_threshold ?? 0.50;
    el.thrSlider.value = thr.toFixed(2);
    el.thrVal.textContent = thr.toFixed(2);
    el.probGaugeThr.style.left = `${Math.round(thr * 100)}%`;
    el.activeModelTag.textContent = state.activeModel;
    if (spec) {
      el.thrNote.textContent = `OOF τ*: ${spec.oof_tau.toFixed(2)} | Demo default: ${spec.default_threshold.toFixed(2)}`;
    }
  }

  function selectModel(modelKey) {
    if (!getModelSpec(modelKey)) return;
    state.activeModel = modelKey;
    renderModelDeck();
    renderCompareBox();
    syncThresholdUi();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: "set_model", model_key: modelKey }));
      const thr = state.thresholds[modelKey];
      if (thr !== undefined) {
        state.ws.send(JSON.stringify({ action: "set_threshold", model_key: modelKey, threshold: thr }));
      }
    }
  }

  function setMode(newMode) {
    if (state.mode === "live" && newMode !== "live" && state.liveStream) {
      stopLiveCamera();
    }
    if (state.mode === "simulate" && newMode !== "simulate" && state.simRunning) {
      stopSimulation();
    }
    state.mode = newMode;
    const isLive = newMode === "live";
    const isSim = newMode === "simulate";
    const isUpload = newMode === "upload";
    el.tabLiveBtn.classList.toggle("active", isLive);
    el.tabSimBtn.classList.toggle("active", isSim);
    el.tabUploadBtn.classList.toggle("active", isUpload);
    el.liveControlsPanel.classList.toggle("hidden", !isLive);
    el.simControlsPanel.classList.toggle("hidden", !isSim);
    el.uploadControlsPanel.classList.toggle("hidden", !isUpload);
    el.liveVideo.classList.toggle("hidden", !isLive);
    el.simFrameImg.classList.toggle("hidden", !isSim || !state.simHasFrame);
    el.uploadVideo.classList.toggle("hidden", !isUpload);
    el.uploadSummaryPanel.classList.toggle("hidden", !isUpload || !state.uploadResult);

    if (isLive) {
      el.stageTitle.textContent = "Real-Time Camera Viewport";
      el.chartTitle.textContent = "Real-Time Kinematics & P(DROWSY) Timeline";
      el.chartHint.textContent = "Live scrolling 60 s window";
      el.stagePlaceholder.classList.toggle("hidden", Boolean(state.liveStream));
      drawLiveTimeline();
    } else if (isSim) {
      el.stageTitle.textContent = "Simulation Vidéo Temps Réel (10.0 Hz)";
      el.chartTitle.textContent = "Real-Time Simulation Kinematics & P(DROWSY) Timeline";
      el.chartHint.textContent = "Live scrolling 60 s window";
      el.stagePlaceholder.classList.toggle("hidden", state.simHasFrame || state.simRunning);
      const ctx = el.overlayCanvas.getContext("2d");
      ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
      drawLiveTimeline();
    } else {
      el.stageTitle.textContent = "Uploaded Video Playback Stage";
      el.chartTitle.textContent = "Full-Video Timeline (Click anywhere on chart to seek)";
      el.chartHint.textContent = "Click chart to jump playback";
      el.stagePlaceholder.classList.toggle("hidden", Boolean(state.uploadJobId));
      drawUploadTimeline();
    }
    el.calGuardNotice.classList.toggle("hidden", !isUpload || !el.calGuardNotice.textContent);
  }

  function drawOverlay(videoEl, xyxyNorm, contoursNorm, boxColor, mirror) {
    const canvas = el.overlayCanvas;
    const cw = canvas.clientWidth || 640;
    const ch = canvas.clientHeight || 360;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!videoEl || !xyxyNorm || xyxyNorm.length !== 4) return;

    const vw = videoEl.videoWidth || 16;
    const vh = videoEl.videoHeight || 9;
    const scale = Math.min(cw / vw, ch / vh);
    const nw = vw * scale;
    const nh = vh * scale;
    const ox = (cw - nw) * 0.5;
    const oy = (ch - nh) * 0.5;
    const mapX = (nx) => ox + (mirror ? 1.0 - nx : nx) * nw;
    const mapY = (ny) => oy + ny * nh;

    const x1 = mapX(xyxyNorm[0]);
    const x2 = mapX(xyxyNorm[2]);
    const bx = Math.min(x1, x2);
    const bw = Math.abs(x2 - x1);
    const by = mapY(xyxyNorm[1]);
    const bh = mapY(xyxyNorm[3]) - by;

    ctx.strokeStyle = boxColor;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(bx, by, bw, bh);

    if (el.contoursChk.checked && contoursNorm) {
      const drawLoop = (pts, col) => {
        if (!pts || pts.length < 3) return;
        ctx.beginPath();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        pts.forEach((p, idx) => {
          const px = mapX(p[0]);
          const py = mapY(p[1]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.stroke();
      };
      drawLoop(contoursNorm.left_eye, "#38bdf8");
      drawLoop(contoursNorm.right_eye, "#38bdf8");
      drawLoop(contoursNorm.mouth, "#f59e0b");
    }
  }

  function applyTelemetryToHud(d, videoEl, mirror) {
    const thr = d.threshold ?? state.thresholds[d.active_model || state.activeModel] ?? 0.50;
    const sp = d.smoothed_prob;
    const rp = d.raw_prob;
    const gateState = d.gate_state || (d.state === 1 ? "DROWSY_ALERT" : "NORMAL");
    const gateLabel = d.gate_label || (d.state === 1 ? "DROWSY ALERT" : "NORMAL");
    const sgOn = d.safeguards_enabled !== undefined ? Boolean(d.safeguards_enabled) : state.safeguardsEnabled;

    let boxColor = "#38bdf8";
    let pillText = gateLabel;
    let pillCls = "pill pill-ok";
    el.alertBanner.className = "alert-banner ";
    if (gateState === "HEAD_TURNED") {
      el.alertBanner.classList.add("banner-away");
      el.alertText.textContent = d.banner || "LOOKING AWAY / HEAD TURNED (Tracking Paused)";
      el.alertRight.textContent = "HEAD TURNED";
      el.calProgressStrip.classList.add("hidden");
      pillText = "HEAD TURNED / LOOKING AWAY";
      pillCls = "pill pill-away";
      boxColor = "#818cf8";
    } else if (d.calibrating) {
      el.alertBanner.classList.add("banner-cal");
      el.alertText.textContent =
        d.face_valid === 1 && d.fm_valid === 1
          ? `UNIFIED CALIBRATION: Keep eyes open looking naturally... ${d.calib_secs_left.toFixed(1)}s left`
          : `CALIBRATION PAUSED: Show face clearly (${d.calib_secs_left.toFixed(1)}s left)`;
      el.alertRight.textContent = `CAL ${(d.calib_progress * 100).toFixed(0)}%`;
      el.calProgressStrip.classList.remove("hidden");
      el.calProgressFill.style.width = `${Math.round(d.calib_progress * 100)}%`;
      pillText = "CALIBRATING";
      pillCls = "pill pill-warn";
      boxColor = "#f59e0b";
    } else {
      el.calProgressStrip.classList.add("hidden");
      if (gateState === "WARMUP" || !d.buffer_ready) {
        el.alertBanner.classList.add("banner-idle");
        el.alertText.textContent = d.banner || "WARMING UP (5.0 s) — Look naturally at camera...";
        el.alertRight.textContent = "WARMING UP";
        pillText = "WARMING UP";
        pillCls = "pill pill-warn";
        boxColor = "#94a3b8";
      } else if (d.state === 1 || gateState === "DROWSY_ALERT") {
        el.alertBanner.classList.add("banner-drowsy");
        el.alertText.textContent = d.banner || "WARNING: DROWSINESS DETECTED!";
        el.alertRight.textContent = "DROWSY ALERT";
        pillText = "DROWSY ALERT";
        pillCls = "pill pill-danger";
        boxColor = "#ef4444";
        if (state.mode === "live" || state.mode === "simulate") playWebAudioBeep();
      } else if (gateState === "WARNING") {
        el.alertBanner.classList.add("banner-warn");
        el.alertText.textContent = d.banner || "WARNING: Drowsiness signs building...";
        el.alertRight.textContent = "WARNING";
        pillText = "WARNING";
        pillCls = "pill pill-warn";
        boxColor = "#f59e0b";
      } else if (gateState === "TALKING_FILTERED") {
        el.alertBanner.classList.add("banner-talk");
        el.alertText.textContent = d.banner || "NORMAL STATE: Talking detected (mouth motion filtered).";
        el.alertRight.textContent = "TALKING";
        pillText = "TALKING FILTERED";
        pillCls = "pill pill-info";
        boxColor = "#38bdf8";
      } else {
        el.alertBanner.classList.add("banner-normal");
        el.alertText.textContent = d.banner || "NORMAL STATE: No signs of drowsiness detected.";
        el.alertRight.textContent = "NORMAL";
        pillText = "NORMAL";
        pillCls = "pill pill-ok";
        boxColor = "#22c55e";
      }
    }

    el.activeModelTag.textContent = d.active_model || state.activeModel;
    if (sp !== null && sp !== undefined && !d.calibrating && d.buffer_ready && gateState !== "WARMUP") {
      el.probBigVal.textContent = sp.toFixed(3);
      el.probGaugeFill.style.width = `${Math.round(Math.max(0, Math.min(1, sp)) * 100)}%`;
      el.probGaugeFill.style.background = gateState === "HEAD_TURNED" ? "#818cf8" : (sp >= thr ? "#ef4444" : "#22c55e");
    } else {
      el.probBigVal.textContent = "---";
      el.probGaugeFill.style.width = "0%";
    }
    el.verdictPill.textContent = pillText;
    el.verdictPill.className = pillCls;

    if (sgOn) {
      el.gatePill.textContent = `Gate: ${gateLabel}`;
      el.gatePill.className = pillCls;
    } else {
      el.gatePill.textContent = "Safeguards: OFF (Raw)";
      el.gatePill.className = "pill pill-warn";
    }

    const poseTxt = (d.yaw_deg !== undefined && d.pitch_deg !== undefined) ? `Y:${d.yaw_deg.toFixed(0)}° P:${d.pitch_deg.toFixed(0)}°` : "";
    el.kpiRaw.textContent = rp !== null && rp !== undefined ? rp.toFixed(3) : "---";
    el.kpiRelEar.textContent = d.rel_ear !== undefined ? d.rel_ear.toFixed(2) : "---";
    el.kpiPerclos.textContent = d.perclos_15s !== undefined ? d.perclos_15s.toFixed(2) : "---";
    el.kpiLatency.textContent = d.infer_ms ? `${d.infer_ms.toFixed(1)} ms` : "---";
    el.kpiTracking.textContent = poseTxt || `${d.face_valid ? "Face OK" : "No Face"} / ${d.fm_valid ? "Mesh OK" : "--"}`;
    el.kpiBuffer.textContent = gateState === "HEAD_TURNED" ? "PAUSED" : (d.calibrating ? "CALIB" : d.buffer_ready ? "READY" : "WARMING");
    el.streamRateLbl.textContent = `10.0 Hz | ${d.infer_ms ? d.infer_ms.toFixed(1) : "0.0"} ms`;

    if (d.roi_b64) el.roiImg.src = d.roi_b64;
    if (d.eyes_b64) el.eyesImg.src = d.eyes_b64;
    if (d.mouth_b64) el.mouthImg.src = d.mouth_b64;
    renderAttnStrip(d.attn_30);
    drawOverlay(videoEl, d.xyxy_norm, d.contours_norm, boxColor, mirror);
  }

  function drawTimeline(seriesList, durationSec, cursorSec, relEarPts, perclosPts, thrVal) {
    const canvas = el.timelineCanvas;
    const cw = canvas.clientWidth || 800;
    const ch = 190;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    const padL = 42, padR = 14, padT = 16, padB = 24;
    const pw = cw - padL - padR;
    const ph = ch - padT - padB;
    const tMax = Math.max(5.0, durationSec);
    const xOf = (t) => padL + (t / tMax) * pw;
    const yOf = (v) => padT + (1.0 - Math.max(0.0, Math.min(1.0, v))) * ph;

    // Gridlines
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.font = "10.5px Consolas, monospace";
    ctx.fillStyle = "#8b9bb4";
    [0.0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillText(v.toFixed(2), 6, y + 3);
    });

    // Threshold dashed line
    const yThr = yOf(thrVal);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(padL, yThr);
    ctx.lineTo(padL + pw, yThr);
    ctx.stroke();
    ctx.restore();

    const drawLine = (pts, col, width = 1.6, dash = false) => {
      if (!pts || pts.length < 2) return;
      ctx.save();
      if (dash) ctx.setLineDash([4, 3]);
      ctx.strokeStyle = col;
      ctx.lineWidth = width;
      ctx.beginPath();
      let started = false;
      pts.forEach(([t, v]) => {
        if (v === null || v === undefined || Number.isNaN(v)) { started = false; return; }
        const x = xOf(t), y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    drawLine(relEarPts.map(([t, v]) => [t, Math.min(1.0, v / 1.3)]), "#64748b", 1.2, true);
    drawLine(perclosPts, "#fb923c", 1.4, true);

    seriesList.forEach((s, idx) => {
      drawLine(s.pts, s.color || PALETTE[idx % PALETTE.length], idx === 0 ? 2.4 : 1.5, false);
    });

    // Playback cursor for Upload mode
    if (cursorSec !== null && cursorSec !== undefined) {
      const cx = xOf(cursorSec);
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + ph);
      ctx.stroke();
    }

    // Legend
    let lx = padL + 8;
    const items = [
      ...seriesList.map((s, idx) => [s.name, s.color || PALETTE[idx % PALETTE.length]]),
      ["rel_ear/1.3", "#64748b"],
      ["PERCLOS_15s", "#fb923c"],
      [`Thr ${thrVal.toFixed(2)}`, "#ef4444"],
    ];
    items.forEach(([label, col]) => {
      ctx.fillStyle = col;
      ctx.fillRect(lx, 4, 9, 7);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(label, lx + 13, 11);
      lx += ctx.measureText(label).width + 24;
    });
  }

  function drawLiveTimeline() {
    if (state.mode !== "live" && state.mode !== "simulate") return;
    const pts = state.mode === "simulate" ? state.simHistory : state.liveHistory;
    const t0 = pts.length ? pts[0].t : 0;
    const span = pts.length ? Math.max(10.0, pts[pts.length - 1].t - t0) : 10.0;
    const thr = state.thresholds[state.activeModel] ?? 0.50;
    drawTimeline(
      [{ name: state.activeModel, color: "#38bdf8", pts: pts.map((p) => [p.t - t0, p.calibrating ? null : p.prob]) }],
      span,
      null,
      pts.map((p) => [p.t - t0, p.rel_ear]),
      pts.map((p) => [p.t - t0, p.perclos]),
      thr
    );
  }

  function drawUploadTimeline() {
    if (state.mode !== "upload" || !state.uploadResult) return;
    const tl = state.uploadResult.timeline;
    const sum = state.uploadResult.summary;
    const keys = sum.compare_summary.map((c) => c.model_key);
    const series = keys.map((k, idx) => ({
      name: k,
      color: PALETTE[idx % PALETTE.length],
      pts: tl.map((r) => [r.time_sec, r.calibrating ? null : r.compare_probs?.[k]]),
    }));
    drawTimeline(
      series,
      sum.duration_sec,
      el.uploadVideo.currentTime || 0,
      tl.map((r) => [r.time_sec, r.rel_ear]),
      tl.map((r) => [r.time_sec, r.perclos_15s]),
      sum.threshold
    );
  }

  async function refreshCameraDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter((d) => d.kind === "videoinput");
    const prev = el.camSelect.value;
    el.camSelect.innerHTML = "";
    cams.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${idx + 1}`;
      el.camSelect.appendChild(opt);
    });
    if (prev && cams.some((c) => c.deviceId === prev)) el.camSelect.value = prev;
  }

  async function startLiveCamera() {
    stopLiveCamera();
    try {
      const devId = el.camSelect.value;
      const constraints = {
        video: devId ? { deviceId: { exact: devId }, width: { ideal: 1280 }, height: { ideal: 720 } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };
      state.liveStream = await navigator.mediaDevices.getUserMedia(constraints);
      el.liveVideo.srcObject = state.liveStream;
      await el.liveVideo.play();
      el.stagePlaceholder.classList.add("hidden");
      await refreshCameraDevices();

      const proto = location.protocol === "https:" ? "wss" : "ws";
      const wsUrl = `${proto}://${location.host}/ws/live?model=${encodeURIComponent(state.activeModel)}&calib_seconds=25&safeguards=${state.safeguardsEnabled ? 1 : 0}`;
      state.ws = new WebSocket(wsUrl);
      state.liveHistory = [];
      state.liveStartTs = performance.now();

      state.ws.onopen = () => {
        el.connPill.textContent = "WS: Connected (10 Hz)";
        el.connPill.className = "pill pill-ok";
        const thr = state.thresholds[state.activeModel];
        if (thr !== undefined) {
          state.ws.send(JSON.stringify({ action: "set_threshold", model_key: state.activeModel, threshold: thr }));
        }
      };
      state.ws.onclose = () => {
        state.awaitingReply = false;
        el.connPill.textContent = "WS: Closed";
        el.connPill.className = "pill pill-muted";
      };
      state.ws.onerror = () => {
        state.awaitingReply = false;
        el.connPill.textContent = "WS: Error";
        el.connPill.className = "pill pill-danger";
      };
      state.ws.onmessage = (evt) => {
        const d = JSON.parse(evt.data);
        if (d.type === "ack" || d.type === "error") {
          state.awaitingReply = false;
          if (d.type === "error") console.warn("WS error:", d.detail);
          return;
        }
        if (d.type === "state") {
          if (d.safeguards_enabled !== undefined) {
            state.safeguardsEnabled = Boolean(d.safeguards_enabled);
            syncSafeguardsUi();
          }
          if (d.threshold !== undefined && d.active_model) {
            state.thresholds[d.active_model] = d.threshold;
            syncThresholdUi();
          }
          return;
        }
        if (d.type === "telemetry") {
          state.awaitingReply = false;
          applyTelemetryToHud(d, el.liveVideo, el.mirrorChk.checked);
          const tSec = (performance.now() - state.liveStartTs) / 1000.0;
          state.liveHistory.push({
            t: tSec,
            prob: (d.calibrating || !d.buffer_ready || d.gate_state === "WARMUP") ? null : d.smoothed_prob,
            rel_ear: d.rel_ear,
            perclos: d.perclos_15s,
            calibrating: d.calibrating || !d.buffer_ready,
          });
          if (state.liveHistory.length > 600) state.liveHistory.shift();
          drawLiveTimeline();
          if (d.just_finished_cal && state.config) {
            state.config.has_live_calibration = true;
          }
        }
      };

      const offscreen = document.createElement("canvas");
      const offCtx = offscreen.getContext("2d");
      state.captureTimer = setInterval(() => {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        if (state.awaitingReply) {
          if ((performance.now() - state.lastSendTs) > 3000) {
            state.awaitingReply = false;
          } else {
            return;
          }
        }
        const vw = el.liveVideo.videoWidth;
        const vh = el.liveVideo.videoHeight;
        if (!vw || !vh) return;
        const tw = Math.min(480, vw);
        const th = Math.max(1, Math.round(vh * (tw / vw)));
        if (offscreen.width !== tw || offscreen.height !== th) {
          offscreen.width = tw;
          offscreen.height = th;
        }
        offCtx.drawImage(el.liveVideo, 0, 0, tw, th);
        state.awaitingReply = true;
        state.lastSendTs = performance.now();
        offscreen.toBlob(
          (blob) => {
            if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
              state.ws.send(blob);
            } else {
              state.awaitingReply = false;
            }
          },
          "image/jpeg",
          0.8
        );
      }, 100);

      el.startCamBtn.disabled = true;
      el.stopCamBtn.disabled = false;
      el.recalBtn.disabled = false;
      el.resetStreamBtn.disabled = false;
    } catch (err) {
      alert(`Camera error: ${err.message}`);
    }
  }

  function stopLiveCamera() {
    if (state.captureTimer) { clearInterval(state.captureTimer); state.captureTimer = null; }
    state.awaitingReply = false;
    if (state.ws) { try { state.ws.close(); } catch (_) {} state.ws = null; }
    if (state.liveStream) {
      state.liveStream.getTracks().forEach((t) => t.stop());
      state.liveStream = null;
      el.liveVideo.srcObject = null;
    }
    el.startCamBtn.disabled = false;
    el.stopCamBtn.disabled = true;
    el.recalBtn.disabled = true;
    el.resetStreamBtn.disabled = true;
    if (state.mode === "live") el.stagePlaceholder.classList.remove("hidden");
  }

  function syncSimButtons() {
    el.startSimBtn.disabled = state.simRunning;
    el.pauseSimBtn.disabled = !state.simRunning;
    el.stopSimBtn.disabled = !state.simRunning;
    el.restartSimBtn.disabled = !state.simRunning;
    el.simRecalBtn.disabled = !state.simRunning;
    el.pauseSimBtn.textContent = state.simPaused ? "Reprendre" : "Pause";
  }

  async function startSimulation() {
    stopSimulation();
    let qs = new URLSearchParams();
    if (state.simSelectedFile) {
      let simId = state.simUploadedId;
      if (!simId) {
        el.simStatusLbl.textContent = "Téléversement...";
        el.startSimBtn.disabled = true;
        const fd = new FormData();
        fd.append("video", state.simSelectedFile);
        const resp = await fetch("/api/simulate/upload", { method: "POST", body: fd });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ detail: resp.statusText }));
          el.simStatusLbl.textContent = "Erreur upload";
          el.startSimBtn.disabled = false;
          alert(`Erreur lors de l'upload de la vidéo : ${err.detail}`);
          return;
        }
        const meta = await resp.json();
        simId = meta.sim_id;
        state.simUploadedId = simId;
        state.simDurationSec = meta.duration_sec || 0;
      }
      qs.set("sim_id", simId);
    } else {
      const demoId = el.simDemoSelect.value;
      if (!demoId) {
        alert("Choisissez une vidéo de démo ou importez un fichier vidéo.");
        return;
      }
      qs.set("demo_id", demoId);
    }

    qs.set("model", state.activeModel);
    qs.set("calib_seconds", "25");
    qs.set("safeguards", state.safeguardsEnabled ? "1" : "0");
    qs.set("contours", el.simContoursChk.checked ? "1" : "0");
    const activeThr = state.thresholds[state.activeModel];
    if (activeThr !== undefined) qs.set("threshold", String(activeThr));

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/simulate?${qs.toString()}`);
    state.ws = ws;
    state.simHistory = [];
    state.simRunning = true;
    state.simPaused = false;
    state.simHasFrame = false;
    el.simProgFill.style.width = "0%";
    el.simTimeLbl.textContent = "0.0s / 0.0s";
    el.simStatusLbl.textContent = "Connexion...";
    el.stagePlaceholder.classList.add("hidden");
    syncSimButtons();

    ws.onopen = () => {
      el.connPill.textContent = "WS: Sim (10 Hz)";
      el.connPill.className = "pill pill-ok";
    };
    ws.onclose = () => {
      if (state.ws === ws) {
        state.ws = null;
        state.simRunning = false;
        state.simPaused = false;
        syncSimButtons();
        el.connPill.textContent = "WS: Closed";
        el.connPill.className = "pill pill-muted";
        if (el.simStatusLbl.textContent !== "Terminé") {
          el.simStatusLbl.textContent = "Arrêté";
        }
      }
    };
    ws.onerror = () => {
      el.connPill.textContent = "WS: Error";
      el.connPill.className = "pill pill-danger";
      el.simStatusLbl.textContent = "Erreur WS";
    };
    ws.onmessage = (evt) => {
      const d = JSON.parse(evt.data);
      if (d.type === "error") {
        el.simStatusLbl.textContent = `Erreur: ${d.detail}`;
        console.warn("Sim WS error:", d.detail);
        return;
      }
      if (d.type === "ready") {
        state.simDurationSec = d.duration_sec || 0;
        el.simTimeLbl.textContent = `0.0s / ${state.simDurationSec.toFixed(1)}s`;
        el.simStatusLbl.textContent = "Lecture en direct";
        return;
      }
      if (d.type === "state") {
        if (d.paused !== undefined) state.simPaused = Boolean(d.paused);
        if (d.safeguards_enabled !== undefined) {
          state.safeguardsEnabled = Boolean(d.safeguards_enabled);
          syncSafeguardsUi();
        }
        if (d.threshold !== undefined && d.active_model) {
          state.thresholds[d.active_model] = d.threshold;
          syncThresholdUi();
        }
        if (d.duration_sec !== undefined) state.simDurationSec = d.duration_sec;
        el.simStatusLbl.textContent = state.simPaused ? (d.eof ? "Terminé" : "En pause") : "Lecture en direct";
        syncSimButtons();
        return;
      }
      if (d.type === "eof") {
        state.simPaused = true;
        el.simProgFill.style.width = "100%";
        el.simTimeLbl.textContent = `${(d.time_sec || state.simDurationSec).toFixed(1)}s / ${(d.duration_sec || state.simDurationSec).toFixed(1)}s`;
        el.simStatusLbl.textContent = "Terminé";
        syncSimButtons();
        return;
      }
      if (d.type === "stopped") {
        state.simRunning = false;
        state.simPaused = false;
        el.simStatusLbl.textContent = "Arrêté";
        syncSimButtons();
        return;
      }
      if (d.type === "telemetry") {
        if (d.frame_b64) {
          el.simFrameImg.src = d.frame_b64;
          state.simHasFrame = true;
          if (state.mode === "simulate") el.simFrameImg.classList.remove("hidden");
        }
        const dur = d.duration_sec || state.simDurationSec || 0;
        const pct = Math.max(0, Math.min(100, Math.round((d.progress || 0) * 100)));
        el.simProgFill.style.width = `${pct}%`;
        el.simTimeLbl.textContent = `${(d.time_sec || 0).toFixed(1)}s / ${dur.toFixed(1)}s`;
        el.simStatusLbl.textContent = "Lecture en direct";

        applyTelemetryToHud(d, null, false);
        state.simHistory.push({
          t: d.time_sec || 0,
          prob: (d.calibrating || !d.buffer_ready || d.gate_state === "WARMUP") ? null : d.smoothed_prob,
          rel_ear: d.rel_ear,
          perclos: d.perclos_15s,
          calibrating: d.calibrating || !d.buffer_ready,
        });
        if (state.simHistory.length > 600) state.simHistory.shift();
        drawLiveTimeline();
      }
    };
  }

  function togglePauseSimulation() {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN || !state.simRunning) return;
    const action = state.simPaused ? "resume" : "pause";
    if (action === "resume" && el.simStatusLbl.textContent === "Terminé") {
      state.simHistory = [];
    }
    state.ws.send(JSON.stringify({ action }));
  }

  function restartSimulation() {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN || !state.simRunning) return;
    state.simHistory = [];
    state.simPaused = false;
    el.simProgFill.style.width = "0%";
    el.simStatusLbl.textContent = "Lecture en direct";
    syncSimButtons();
    state.ws.send(JSON.stringify({ action: "restart" }));
  }

  function stopSimulation() {
    if (state.ws && state.mode === "simulate") {
      try {
        if (state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({ action: "stop" }));
        }
        state.ws.close();
      } catch (_) {}
      state.ws = null;
    }
    state.simRunning = false;
    state.simPaused = false;
    syncSimButtons();
    if (state.mode === "simulate" && !state.simHasFrame) {
      el.stagePlaceholder.classList.remove("hidden");
    }
  }

  async function launchUploadAnalysis() {
    const sampleId = el.sampleSelect.value;
    if (!state.selectedFile && !sampleId) {
      alert("Select a video file or choose an Unseen Fold-5 Test Sample first.");
      return;
    }
    const fd = new FormData();
    if (state.selectedFile) fd.append("video", state.selectedFile);
    else fd.append("sample_id", sampleId);

    fd.append("primary_model", state.activeModel);
    const cmp = Array.from(document.querySelectorAll(".cmp-chk:checked")).map((c) => c.value);
    fd.append("compare_models", JSON.stringify(cmp));
    const thr = state.thresholds[state.activeModel];
    if (thr !== undefined) fd.append("threshold", String(thr));
    fd.append("calib_mode", el.calibModeSelect.value);
    fd.append("use_sample_paired_ref", el.usePairedRefChk.checked ? "true" : "false");
    fd.append("enable_safeguards", state.safeguardsEnabled ? "true" : "false");
    if (el.refFileInput.files[0]) fd.append("ref_video", el.refFileInput.files[0]);

    el.analyzeBtn.disabled = true;
    el.uploadProgWrap.classList.remove("hidden");
    el.uploadProgFill.style.width = "4%";
    el.uploadProgMsg.textContent = "Uploading & starting 10 Hz analysis...";
    el.exportBtns.classList.add("hidden");
    el.uploadSummaryPanel.classList.add("hidden");
    el.calGuardNotice.classList.add("hidden");

    const resp = await fetch("/api/upload", { method: "POST", body: fd });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      el.analyzeBtn.disabled = false;
      alert(`Upload failed: ${err.detail}`);
      return;
    }
    const { job_id } = await resp.json();
    state.uploadJobId = job_id;
    if (state.uploadPollTimer) clearInterval(state.uploadPollTimer);
    state.uploadPollTimer = setInterval(() => pollUploadJob(job_id), 450);
  }

  async function pollUploadJob(jobId) {
    const r = await fetch(`/api/jobs/${jobId}`);
    if (!r.ok) return;
    const data = await r.json();
    el.uploadProgFill.style.width = `${Math.round((data.progress || 0) * 100)}%`;
    el.uploadProgMsg.textContent = data.message || data.status;

    if (data.status === "error") {
      clearInterval(state.uploadPollTimer);
      el.analyzeBtn.disabled = false;
      alert(`Analysis error: ${data.error}`);
    } else if (data.status === "done") {
      clearInterval(state.uploadPollTimer);
      el.analyzeBtn.disabled = false;
      state.uploadResult = data.result;
      onUploadComplete(jobId, data.result);
    }
  }

  function onUploadComplete(jobId, res) {
    const sum = res.summary;
    const notice = sum.calibration_warning || sum.calibration_note;
    if (notice) {
      el.calGuardNotice.textContent = notice;
      el.calGuardNotice.classList.remove("hidden");
    } else {
      el.calGuardNotice.textContent = "";
      el.calGuardNotice.classList.add("hidden");
    }

    el.uploadVideo.src = `/api/jobs/${jobId}/video`;
    el.stagePlaceholder.classList.add("hidden");
    el.exportBtns.classList.remove("hidden");
    el.uploadSummaryPanel.classList.remove("hidden");
    el.uploadSummaryMeta.textContent = `${sum.duration_sec}s | ${sum.n_ticks} ticks @ 10 Hz | ${sum.processing_fps} FPS (${sum.processing_sec}s)`;

    el.uploadKpiRow.innerHTML = [
      ["Verdict", sum.verdict],
      ["Effective Model", sum.effective_model],
      ["Drowsy Time", `${sum.drowsy_sec}s (${sum.drowsy_pct}%)`],
      ["Peak P(DROWSY)", sum.peak_prob.toFixed(3)],
      ["Mean rel_ear", sum.mean_rel_ear.toFixed(2)],
      ["Peak PERCLOS", sum.peak_perclos_15s.toFixed(2)],
    ]
      .map(([k, v]) => `<div class="kpi-card"><span class="kpi-lbl">${k}</span><span class="kpi-val">${v}</span></div>`)
      .join("");

    el.compareTbody.innerHTML = sum.compare_summary
      .map(
        (c) => `
      <tr>
        <td><strong>${c.model_key}</strong></td>
        <td class="mono-muted">${c.threshold.toFixed(2)}</td>
        <td class="mono-muted">${c.mean_prob.toFixed(4)}</td>
        <td class="mono-muted">${c.peak_prob.toFixed(4)}</td>
        <td class="mono-muted">${c.pct_above_thr}%</td>
        <td><span class="pill ${c.verdict === "DROWSY" ? "pill-danger" : "pill-ok"}">${c.verdict}</span></td>
      </tr>`
      )
      .join("");

    if (res.timeline.length) syncUploadPlaybackAt(0);
    drawUploadTimeline();
  }

  function syncUploadPlaybackAt(sec) {
    if (!state.uploadResult) return;
    const tl = state.uploadResult.timeline;
    const idx = Math.max(0, Math.min(tl.length - 1, Math.round(sec * 10)));
    const row = tl[idx];
    const insetTick = Math.floor(idx / 5) * 5;
    const ins = state.uploadResult.insets[String(insetTick)] || state.uploadResult.insets[String(tl.length - 1)] || {};

    let latestAttn = row.attn_30;
    if (!latestAttn) {
      for (let j = idx; j >= 0; j--) {
        if (tl[j].attn_30) { latestAttn = tl[j].attn_30; break; }
      }
    }
    applyTelemetryToHud(
      {
        active_model: row.model_key,
        threshold: row.threshold,
        raw_prob: row.raw_prob,
        smoothed_prob: row.smoothed_prob,
        state: row.state,
        class_name: row.class_name,
        gate_state: row.gate_state,
        gate_label: row.gate_label,
        yaw_deg: row.yaw_deg,
        pitch_deg: row.pitch_deg,
        safeguards_enabled: state.safeguardsEnabled,
        banner: row.banner || (row.state === 1 ? "WARNING: DROWSINESS DETECTED! Please stop driving in a safe place and take a rest." : "NORMAL STATE: No signs of drowsiness detected."),
        calibrating: row.calibrating,
        calib_progress: 0,
        calib_secs_left: 0,
        buffer_ready: row.buffer_ready,
        rel_ear: row.rel_ear,
        perclos_15s: row.perclos_15s,
        face_valid: row.face_valid,
        fm_valid: row.fm_valid,
        infer_ms: 0,
        xyxy_norm: row.xyxy_norm,
        contours_norm: ins.contours_norm,
        roi_b64: ins.roi_b64,
        eyes_b64: ins.eyes_b64,
        mouth_b64: ins.mouth_b64,
        attn_30: latestAttn,
      },
      el.uploadVideo,
      false
    );
    drawUploadTimeline();
  }

  async function boot() {
    initAttnStrip();
    const res = await fetch("/api/config");
    state.config = await res.json();
    el.devicePill.textContent = `Compute: ${state.config.device.toUpperCase()} (${state.config.device_name})`;
    el.devicePill.className = `pill ${state.config.device === "cuda" ? "pill-ok" : "pill-warn"}`;

    state.config.models.forEach((m) => {
      state.thresholds[m.key] = m.default_threshold;
    });
    state.activeModel = state.config.default_model;
    state.safeguardsEnabled = state.config.default_safeguards !== false;
    renderModelDeck();
    renderCompareBox();
    syncThresholdUi();
    syncSafeguardsUi();

    el.sampleSelect.innerHTML = `<option value="">-- Choose an unseen Fold-5 clip --</option>`;
    state.config.samples.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.sample_id;
      opt.textContent = s.label;
      el.sampleSelect.appendChild(opt);
    });

    el.simDemoSelect.innerHTML = "";
    const simDemos = state.config.sim_demos || [];
    simDemos.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.demo_id;
      opt.textContent = d.label;
      el.simDemoSelect.appendChild(opt);
    });
    if (!simDemos.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "-- Aucune démo locale --";
      el.simDemoSelect.appendChild(opt);
    }

    await refreshCameraDevices();

    el.tabLiveBtn.onclick = () => setMode("live");
    el.tabSimBtn.onclick = () => setMode("simulate");
    el.tabUploadBtn.onclick = () => setMode("upload");
    el.showExpChk.onchange = renderModelDeck;

    el.thrSlider.oninput = () => {
      const val = parseFloat(el.thrSlider.value);
      state.thresholds[state.activeModel] = val;
      syncThresholdUi();
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ action: "set_threshold", model_key: state.activeModel, threshold: val }));
      }
      if (state.mode === "live" || state.mode === "simulate") drawLiveTimeline();
      else drawUploadTimeline();
    };
    el.resetOofThrBtn.onclick = () => {
      const spec = getModelSpec(state.activeModel);
      if (!spec) return;
      state.thresholds[state.activeModel] = spec.oof_tau;
      syncThresholdUi();
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ action: "set_threshold", model_key: state.activeModel, threshold: spec.oof_tau }));
      }
    };

    el.mirrorChk.onchange = () => {
      el.liveVideo.classList.toggle("mirror", el.mirrorChk.checked);
    };
    el.safeguardsChk.onchange = () => setSafeguards(el.safeguardsChk.checked);
    el.startCamBtn.onclick = startLiveCamera;
    el.stopCamBtn.onclick = stopLiveCamera;
    el.recalBtn.onclick = () => state.ws?.readyState === 1 && state.ws.send(JSON.stringify({ action: "start_calibration", calib_seconds: 25 }));
    el.resetStreamBtn.onclick = () => state.ws?.readyState === 1 && state.ws.send(JSON.stringify({ action: "reset" }));

    el.browseSimBtn.onclick = () => el.simFileInput.click();
    el.simFileInput.onchange = () => {
      if (el.simFileInput.files[0]) {
        state.simSelectedFile = el.simFileInput.files[0];
        state.simUploadedId = null;
        el.simSelectedFileLbl.textContent = `Fichier prêt : ${state.simSelectedFile.name}`;
      }
    };
    el.simDemoSelect.onchange = () => {
      state.simSelectedFile = null;
      state.simUploadedId = null;
      el.simFileInput.value = "";
      el.simSelectedFileLbl.textContent = `Source active : ${el.simDemoSelect.options[el.simDemoSelect.selectedIndex]?.text || "démo"}`;
    };
    el.simDropZone.addEventListener("dragover", (e) => { e.preventDefault(); el.simDropZone.classList.add("dragover"); });
    el.simDropZone.addEventListener("dragleave", () => el.simDropZone.classList.remove("dragover"));
    el.simDropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.simDropZone.classList.remove("dragover");
      if (e.dataTransfer.files[0]) {
        state.simSelectedFile = e.dataTransfer.files[0];
        state.simUploadedId = null;
        el.simSelectedFileLbl.textContent = `Fichier prêt : ${state.simSelectedFile.name}`;
      }
    });
    el.startSimBtn.onclick = startSimulation;
    el.pauseSimBtn.onclick = togglePauseSimulation;
    el.stopSimBtn.onclick = stopSimulation;
    el.restartSimBtn.onclick = restartSimulation;
    el.simRecalBtn.onclick = () => state.ws?.readyState === 1 && state.ws.send(JSON.stringify({ action: "start_calibration", calib_seconds: 25 }));
    el.simContoursChk.onchange = () => {
      if (state.mode === "simulate" && state.ws?.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ action: "set_contours", enabled: el.simContoursChk.checked }));
      }
    };

    el.browseVideoBtn.onclick = () => el.videoFileInput.click();
    el.videoFileInput.onchange = () => {
      if (el.videoFileInput.files[0]) {
        state.selectedFile = el.videoFileInput.files[0];
        el.sampleSelect.value = "";
        el.selectedFileLbl.textContent = `Selected: ${state.selectedFile.name}`;
      }
    };
    el.sampleSelect.onchange = () => {
      if (el.sampleSelect.value) {
        state.selectedFile = null;
        el.videoFileInput.value = "";
        el.selectedFileLbl.textContent = `Selected sample: ${el.sampleSelect.options[el.sampleSelect.selectedIndex].text}`;
      }
    };
    el.dropZone.addEventListener("dragover", (e) => { e.preventDefault(); el.dropZone.classList.add("dragover"); });
    el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("dragover"));
    el.dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("dragover");
      if (e.dataTransfer.files[0]) {
        state.selectedFile = e.dataTransfer.files[0];
        el.sampleSelect.value = "";
        el.selectedFileLbl.textContent = `Selected: ${state.selectedFile.name}`;
      }
    });

    el.analyzeBtn.onclick = launchUploadAnalysis;
    el.exportCsvBtn.onclick = () => state.uploadJobId && window.open(`/api/jobs/${state.uploadJobId}/export_csv`, "_blank");
    el.exportMp4Btn.onclick = () => state.uploadJobId && window.open(`/api/jobs/${state.uploadJobId}/export_mp4`, "_blank");

    el.uploadVideo.addEventListener("timeupdate", () => syncUploadPlaybackAt(el.uploadVideo.currentTime));
    el.uploadVideo.addEventListener("seeked", () => syncUploadPlaybackAt(el.uploadVideo.currentTime));
    el.timelineCanvas.addEventListener("click", (e) => {
      if (state.mode !== "upload" || !state.uploadResult) return;
      const rect = el.timelineCanvas.getBoundingClientRect();
      const padL = 42, padR = 14;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR)));
      el.uploadVideo.currentTime = frac * state.uploadResult.summary.duration_sec;
    });

    window.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (e.code === "Space" && state.mode === "simulate" && state.simRunning) {
        e.preventDefault();
        togglePauseSimulation();
        return;
      }
      if (e.key === "g" || e.key === "G") {
        setSafeguards(!state.safeguardsEnabled);
        return;
      }
      const match = (state.config?.models || []).find((m) => m.hotkey === e.key);
      if (match) selectModel(match.key);
    });
  }

  boot();
})();
