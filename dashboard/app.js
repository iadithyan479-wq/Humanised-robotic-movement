(function () {
  const DATA = window.ORCS_DASHBOARD_DATA;
  if (!DATA) {
    document.body.innerHTML =
      '<div style="padding:40px;color:#f8fafc;font-family:sans-serif"><h2>No benchmark data loaded</h2><p>Run <code>python run_benchmark.py</code> to generate <code>dashboard/data.js</code>.</p></div>';
    return;
  }

  const fmtPct = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%");
  const fmtNum = (v, d = 2) => (v == null ? "—" : Number(v).toFixed(d));
  const el = (id) => document.getElementById(id);

  // ── Header & KPIs ──
  const bm = DATA.benchmark;
  const ig = DATA.integrity;
  const rel = bm.primary.release;
  const gatePassed = bm.overall_gate_passed;

  const badge = el("gateBadge");
  badge.textContent = gatePassed
    ? `ACCURACY GATE PASS  •  >= 90% TARGET MET`
    : `ACCURACY GATE BELOW 90%`;
  if (!gatePassed) badge.classList.add("fail");

  const kpis = [
    {
      label: "Episode Survival (10 s)",
      value: fmtPct(rel.episode_survival_accuracy),
      cls: rel.episode_survival_accuracy >= 0.9 ? "green" : "red",
      sub: `${rel.episodes_survived}/${rel.num_episodes} eps | CI ${fmtPct(rel.episode_survival_ci95[0])}–${fmtPct(rel.episode_survival_ci95[1])}`,
    },
    {
      label: "Resolved-Throw Dodge",
      value: fmtPct(rel.throws.dodge_accuracy),
      cls: rel.throws.dodge_accuracy >= 0.9 ? "sky" : "red",
      sub: `${rel.throws.dodged}/${rel.throws.resolved_total} throws | ${rel.throws.censored_timeout} censored`,
    },
    {
      label: "Frozen SONIC Baseline",
      value: fmtPct(bm.primary.initial.episode_survival_accuracy),
      cls: "amber",
      sub: `0-init LoRA | p=${bm.paired_tests.release_vs_initial.exact_mcnemar_p.toExponential(2)}`,
    },
    {
      label: "LoRA Parameter Efficiency",
      value: `${(ig.checkpoint.trainable_lora_params / 1000).toFixed(1)}k`,
      cls: "purple",
      sub: `${ig.checkpoint.trainable_decoder_ratio_pct.toFixed(2)}% dec / ${ig.checkpoint.trainable_ratio_pct.toFixed(2)}% actor`,
    },
    {
      label: "Zero-Init LoRA Exactness",
      value: bm.lora_zero_init_check.max_abs_diff.toExponential(1),
      cls: bm.lora_zero_init_check.is_exact ? "green" : "red",
      sub: bm.lora_zero_init_check.is_exact ? "Bit-exact frozen base" : "Mismatch detected",
    },
  ];
  el("kpiGrid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi">
        <div class="label">${k.label}</div>
        <div class="value ${k.cls}">${k.value}</div>
        <div class="sub">${k.sub}</div>
      </div>`
    )
    .join("");

  // ── Integrity Panel ──
  const ck = ig.checkpoint;
  const rows = [
    ["Checkpoint SHA-256", ck.integrity_verified ? "VERIFIED" : "MISMATCH", ck.sha256.slice(0, 16) + "…"],
    ["Release Source", `iter ${ck.iteration}`, `${ck.repo_id}`],
    ["deps.lock SHAs", ig.deps_lock.all_code_deps_match ? "EXACT MATCH" : "DRIFT", "assets, mocke, rsl_rl"],
    ["Task Registration", Object.keys(ig.registration.dodge_skip_reason).length === 0 ? "OK" : "SKIPPED", ig.registration.registered_dodge_tasks.join(", ")],
    ["Nominal Stand Clip", ig.nominal_clip.constant_pose_check ? "OK" : "CHECK", `${ig.nominal_clip.frames} frames @ ${ig.nominal_clip.fps} Hz (${ig.nominal_clip.duration_s}s)`],
    ["Runtime Stack", `MuJoCo ${ig.runtime.mujoco_version}`, `PyTorch ${ig.runtime.torch_version} | Warp ${ig.runtime.warp_version}`],
  ];
  el("integrityList").innerHTML = rows
    .map(
      ([k, v, sub]) => `
      <div class="check-row">
        <div><strong>${k}</strong><br><code>${sub}</code></div>
        <span class="pill-pass">${v}</span>
      </div>`
    )
    .join("");

  // ── Helper: SVG Bar Chart ──
  function svgBarChart(containerId, { categories, series, yMax = 112, target = 90 }) {
    const svg = el(containerId);
    if (!svg) return;
    const W = 640, H = 290, padL = 44, padR = 16, padT = 26, padB = 56;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yScale = (v) => padT + plotH * (1 - v / yMax);

    let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/>`;
    for (let y = 0; y <= 100; y += 20) {
      const py = yScale(y);
      out += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#1e293b" stroke-width="1"/>`;
      out += `<text x="${padL - 8}" y="${py + 4}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="monospace">${y}%</text>`;
    }

    const groupW = plotW / categories.length;
    const barW = Math.min(34, (groupW * 0.72) / series.length);

    categories.forEach((cat, gi) => {
      const cx = padL + groupW * (gi + 0.5);
      const startX = cx - (barW * series.length + (series.length - 1) * 4) / 2;
      series.forEach((s, si) => {
        const val = s.values[gi];
        const x = startX + si * (barW + 4);
        const y = yScale(val);
        const h = Math.max(2, yScale(0) - y);
        out += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="${s.color}"/>`;
        if (s.ci && s.ci[gi]) {
          const [lo, hi] = s.ci[gi];
          const yLo = yScale(lo), yHi = yScale(hi), mx = x + barW / 2;
          out += `<line x1="${mx}" y1="${yHi}" x2="${mx}" y2="${yLo}" stroke="#e2e8f0" stroke-width="1.3"/>`;
          out += `<line x1="${mx - 4}" y1="${yHi}" x2="${mx + 4}" y2="${yHi}" stroke="#e2e8f0" stroke-width="1.3"/>`;
          out += `<line x1="${mx - 4}" y1="${yLo}" x2="${mx + 4}" y2="${yLo}" stroke="#e2e8f0" stroke-width="1.3"/>`;
        }
        const labelY = Math.max(padT + 9, (s.ci && s.ci[gi] ? yScale(s.ci[gi][1]) : y) - 5);
        out += `<text x="${(x + barW / 2).toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-weight="700" font-family="monospace">${val.toFixed(0)}%</text>`;
      });
      const lines = cat.split("\n");
      lines.forEach((ln, li) => {
        out += `<text x="${cx}" y="${H - padB + 17 + li * 13}" text-anchor="middle" fill="#cbd5e1" font-size="10.2">${ln}</text>`;
      });
    });

    if (target != null) {
      const ty = yScale(target);
      out += `<line x1="${padL}" y1="${ty}" x2="${W - padR}" y2="${ty}" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="6,4"/>`;
      out += `<text x="${W - padR - 4}" y="${ty - 5}" text-anchor="end" fill="#fcd34d" font-size="10" font-weight="700">90% target</text>`;
    }

    // Legend
    let lx = padL;
    series.forEach((s) => {
      out += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${s.color}"/>`;
      out += `<text x="${lx + 14}" y="15" fill="#e2e8f0" font-size="10.5">${s.name}</text>`;
      lx += s.name.length * 6.5 + 34;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = out;
  }

  // Primary Ablation Chart + Table
  const pOrder = ["release", "supermimic_initial", "initial", "zero"].filter((id) => bm.primary[id]);
  svgBarChart("primaryChart", {
    categories: pOrder.map((id) => DATA.policies[id].label.replace(" (", "\n(")),
    series: [
      {
        name: "Episode Survival (10 s)",
        color: "#0ea5e9",
        values: pOrder.map((id) => 100 * bm.primary[id].episode_survival_accuracy),
        ci: pOrder.map((id) => bm.primary[id].episode_survival_ci95.map((x) => 100 * x)),
      },
      {
        name: "Resolved-Throw Dodge",
        color: "#22c55e",
        values: pOrder.map((id) => 100 * bm.primary[id].throws.dodge_accuracy),
        ci: pOrder.map((id) => bm.primary[id].throws.dodge_ci95.map((x) => 100 * x)),
      },
    ],
  });

  el("primaryTableBody").innerHTML = pOrder
    .map((id) => {
      const r = bm.primary[id];
      const t = r.throws;
      return `<tr>
        <td><strong>${DATA.policies[id].label}</strong></td>
        <td>${r.num_episodes}</td>
        <td>${fmtPct(r.episode_survival_accuracy)}</td>
        <td>${t.dodged}/${t.resolved_total} (${fmtPct(t.dodge_accuracy)})</td>
        <td>${r.episodes_hit} / ${r.episodes_fall}</td>
        <td>${fmtNum(r.mean_return, 2)}</td>
        <td>${fmtNum(r.mean_survival_s, 2)}s</td>
      </tr>`;
    })
    .join("");

  // Stress Chart + Table
  const stressKeys = Object.keys(bm.stress || {});
  if (stressKeys.length) {
    const scOrder = ["nominal_eval", ...stressKeys];
    const getRes = (k) => (k === "nominal_eval" ? bm.primary.release : bm.stress[k]);
    svgBarChart("stressChart", {
      categories: scOrder.map((k) => DATA.scenarios[k].label.replace(" (", "\n(").replace("Shots", "Shots")),
      series: [
        { name: "Episode Survival", color: "#38bdf8", values: scOrder.map((k) => 100 * getRes(k).episode_survival_accuracy) },
        { name: "Throw Dodge", color: "#34d399", values: scOrder.map((k) => 100 * getRes(k).throws.dodge_accuracy) },
      ],
    });
    el("stressTableBody").innerHTML = scOrder
      .map((k) => {
        const r = getRes(k);
        const pass = r.episode_survival_accuracy >= 0.9;
        return `<tr>
          <td><strong>${DATA.scenarios[k].label}</strong></td>
          <td>${r.num_episodes}</td>
          <td>${fmtPct(r.episode_survival_accuracy)}</td>
          <td>${fmtPct(r.throws.dodge_accuracy)}</td>
          <td>${r.episodes_hit} / ${r.episodes_fall}</td>
          <td><span class="${pass ? "pill-pass" : "pill-warn"}">${pass ? "PASS" : "< 90%"}</span></td>
        </tr>`;
      })
      .join("");
  }

  // LoRA Diagnostics SVG
  const loraSvg = el("loraChart");
  const layers = ck.lora_layers || [];
  if (loraSvg && layers.length) {
    const W = 620, H = 225, padL = 42, padR = 14, padT = 22, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxN = Math.max(...layers.map((l) => l.delta_w_fro_norm)) * 1.15;
    const bw = (plotW / layers.length) * 0.62;
    let out = "";
    layers.forEach((l, i) => {
      const cx = padL + (plotW / layers.length) * (i + 0.5);
      const h = (l.delta_w_fro_norm / maxN) * plotH;
      const y = padT + plotH - h;
      const col = l.is_conditioning_injection ? "#f59e0b" : "#0ea5e9";
      out += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${h}" rx="4" fill="${col}"/>`;
      out += `<text x="${cx}" y="${y - 5}" text-anchor="middle" fill="#f8fafc" font-size="10" font-family="monospace">${l.delta_w_fro_norm.toFixed(1)}</text>`;
      out += `<text x="${cx}" y="${H - padB + 16}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">L${l.layer}</text>`;
      out += `<text x="${cx}" y="${H - padB + 29}" text-anchor="middle" fill="#94a3b8" font-size="8.5" font-family="monospace">r=${l.effective_rank}</text>`;
    });
    out += `<text x="${padL}" y="13" fill="#fcd34d" font-size="10">■ L0: 21-d ball/state injection</text>`;
    out += `<text x="${padL + 195}" y="13" fill="#38bdf8" font-size="10">■ L1–L6: decoder hidden deltas</text>`;
    loraSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    loraSvg.innerHTML = out;
  }

  // ── Interactive 3D Offline Unitree G1 Replay Viewer ──
  const replays = DATA.replays || [];
  if (!replays.length) return;

  const BONES = [
    ["pelvis", "torso_link", 11, "#38bdf8"],
    ["pelvis", "left_hip_pitch_link", 7, "#94a3b8"],
    ["left_hip_pitch_link", "left_knee_link", 7, "#0ea5e9"],
    ["left_knee_link", "left_ankle_roll_link", 6, "#38bdf8"],
    ["pelvis", "right_hip_pitch_link", 7, "#94a3b8"],
    ["right_hip_pitch_link", "right_knee_link", 7, "#0ea5e9"],
    ["right_knee_link", "right_ankle_roll_link", 6, "#38bdf8"],
    ["torso_link", "left_shoulder_roll_link", 6, "#cbd5e1"],
    ["left_shoulder_roll_link", "left_elbow_link", 5.5, "#60a5f7"],
    ["left_elbow_link", "left_wrist_yaw_link", 5, "#93c5fd"],
    ["torso_link", "right_shoulder_roll_link", 6, "#cbd5e1"],
    ["right_shoulder_roll_link", "right_elbow_link", 5.5, "#60a5f7"],
    ["right_elbow_link", "right_wrist_yaw_link", 5, "#93c5fd"],
  ];

  const canvas = el("simCanvas");
  const ctx = canvas.getContext("2d");

  let activeIdx = 0;
  let frame = 0;
  let playing = true;
  let speed = 1.0;
  let yaw = 0.72;
  let pitch = 0.27;
  let dist = 4.6;
  let drag = null;
  let lastTs = performance.now();
  let accum = 0;

  function setActiveReplay(idx) {
    activeIdx = idx;
    frame = 0;
    accum = 0;
    document.querySelectorAll("#replayTabs .tab-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
    const rec = replays[activeIdx];
    const scrub = el("scrubber");
    scrub.max = Math.max(0, rec.frames.body_pos.length - 1);
    scrub.value = 0;
    renderEventFeed(rec);
    renderSparklines(rec);
    draw();
  }

  el("replayTabs").innerHTML = replays
    .map((r, i) => `<button class="tab-btn ${i === 0 ? "active" : ""}" data-idx="${i}">${r.label}</button>`)
    .join("");
  el("replayTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab-btn");
    if (btn) setActiveReplay(Number(btn.dataset.idx));
  });

  function renderEventFeed(rec) {
    const feed = el("eventFeed");
    feed.innerHTML = (rec.events || [])
      .map(
        (ev) => `<div class="ev-item ${ev.event}"><span>t=${Number(ev.t).toFixed(2)}s (step ${ev.step})</span><strong>${ev.event.toUpperCase()}</strong></div>`
      )
      .join("");
  }

  function renderSparklines(rec) {
    const drawSpark = (id, values, color, maxRef, warnZero) => {
      const svg = el(id);
      const W = 460, H = 112, padL = 34, padR = 10, padT = 10, padB = 18;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const mx = maxRef || Math.max(...values, 0.5) * 1.1;
      const pts = values
        .map((v, i) => {
          const x = padL + (i / Math.max(values.length - 1, 1)) * plotW;
          const y = padT + plotH * (1 - Math.min(Math.max(v, 0), mx) / mx);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      let out = `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#334155"/>`;
      out += `<text x="${padL - 4}" y="${padT + 8}" text-anchor="end" fill="#94a3b8" font-size="9" font-family="monospace">${mx.toFixed(1)}</text>`;
      out += `<text x="${padL - 4}" y="${padT + plotH}" text-anchor="end" fill="#94a3b8" font-size="9" font-family="monospace">0</text>`;
      if (warnZero) {
        const y0 = padT + plotH * (1 - 0.15 / mx);
        out += `<line x1="${padL}" y1="${y0}" x2="${W - padR}" y2="${y0}" stroke="#ef4444" stroke-dasharray="4,3" opacity="0.6"/>`;
      }
      out += `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>`;
      out += `<line id="${id}Cursor" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#f8fafc" stroke-width="1.3" opacity="0.8"/>`;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svg.innerHTML = out;
    };
    drawSpark("clearanceSpark", rec.frames.body_surface_clearance, "#0ea5e9", 3.5, true);
    drawSpark("actionSpark", rec.frames.action_l2, "#22c55e", null, false);
  }

  function updateSparkCursors(rec) {
    const n = Math.max(rec.frames.body_surface_clearance.length - 1, 1);
    const x = 34 + (frame / n) * (460 - 34 - 10);
    ["clearanceSparkCursor", "actionSparkCursor"].forEach((id) => {
      const c = el(id);
      if (c) { c.setAttribute("x1", x.toFixed(1)); c.setAttribute("x2", x.toFixed(1)); }
    });
  }

  // Projection (Z-up world -> camera)
  function project(p, w, h) {
    const tx = 0.25, ty = 0.0, tz = 0.85;
    const dx = p[0] - tx, dy = p[1] - ty, dz = p[2] - tz;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);

    // Camera basis around Z-up
    const rx = -sy * dx + cy * dy;
    const fwd0 = cy * dx + sy * dy;
    const ry = cp * dz - sp * fwd0;
    const rz = sp * dz + cp * fwd0 + dist;
    if (rz < 0.25) return null;
    const f = Math.min(w, h) * 0.96;
    return [w / 2 + (rx / rz) * f, h / 2 - (ry / rz) * f, rz, f / rz];
  }

  function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: rect.width, h: rect.height };
  }

  function draw() {
    const { w, h } = resizeCanvas();
    const rec = replays[activeIdx];
    const bp = rec.frames.body_pos[frame];
    const ball = rec.frames.ball_pos[frame];
    const bNames = rec.body_names;
    const idxOf = (name) => bNames.indexOf(name);
    const inFlight = rec.frames.in_flight[frame];

    ctx.clearRect(0, 0, w, h);

    // Floor grid
    ctx.lineWidth = 1;
    for (let g = -3; g <= 4; g++) {
      const a = project([g, -3, 0], w, h), b = project([g, 3, 0], w, h);
      if (a && b) {
        ctx.strokeStyle = g === 0 ? "rgba(56,189,248,0.28)" : "rgba(51,65,85,0.45)";
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
    }
    for (let g = -3; g <= 3; g++) {
      const a = project([-3, g, 0], w, h), b = project([4, g, 0], w, h);
      if (a && b) {
        ctx.strokeStyle = g === 0 ? "rgba(56,189,248,0.28)" : "rgba(51,65,85,0.45)";
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
    }

    // Spawn station circle (0.5 m radius)
    ctx.strokeStyle = "rgba(34,197,94,0.35)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let k = 0; k <= 36; k++) {
      const ang = (k / 36) * Math.PI * 2;
      const pt = project([0.5 * Math.cos(ang), 0.5 * Math.sin(ang), 0.005], w, h);
      if (!pt) continue;
      if (k === 0) ctx.moveTo(pt[0], pt[1]); else ctx.lineTo(pt[0], pt[1]);
    }
    ctx.stroke();

    // Soft ground shadow under pelvis
    const pelvis = bp[idxOf("pelvis")];
    const sh = project([pelvis[0], pelvis[1], 0.01], w, h);
    if (sh) {
      ctx.fillStyle = "rgba(0,0,0,0.42)";
      ctx.beginPath(); ctx.ellipse(sh[0], sh[1], sh[3] * 0.28, sh[3] * 0.14, 0, 0, Math.PI * 2); ctx.fill();
    }

    // Ball trajectory trail while in flight
    if (inFlight && ball[2] < 4.5) {
      ctx.strokeStyle = "rgba(245,158,11,0.65)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      let started = false;
      for (let t = Math.max(0, frame - 14); t <= frame; t++) {
        if (!rec.frames.in_flight[t] || rec.frames.ball_pos[t][2] > 4.5) continue;
        const p = project(rec.frames.ball_pos[t], w, h);
        if (!p) continue;
        if (!started) { ctx.moveTo(p[0], p[1]); started = true; } else ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
    }

    // Depth-sorted robot bones + head + ball
    const drawItems = [];
    BONES.forEach(([n1, n2, rad, col]) => {
      const i1 = idxOf(n1), i2 = idxOf(n2);
      if (i1 < 0 || i2 < 0) return;
      const p1 = project(bp[i1], w, h), p2 = project(bp[i2], w, h);
      if (!p1 || !p2) return;
      drawItems.push({
        z: (p1[2] + p2[2]) / 2,
        fn: () => {
          ctx.lineCap = "round";
          ctx.strokeStyle = col;
          ctx.lineWidth = Math.max(3, rad * ((p1[3] + p2[3]) / 2) / 145);
          ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
        },
      });
    });

    // Head sphere atop torso
    const torso = bp[idxOf("torso_link")];
    const headPos = [torso[0], torso[1], torso[2] + 0.31];
    const hp = project(headPos, w, h);
    if (hp) {
      drawItems.push({
        z: hp[2],
        fn: () => {
          const r = Math.max(6, hp[3] * 0.11);
          const grad = ctx.createRadialGradient(hp[0] - r * 0.3, hp[1] - r * 0.3, 1, hp[0], hp[1], r);
          grad.addColorStop(0, "#f8fafc"); grad.addColorStop(1, "#334155");
          ctx.fillStyle = grad;
          ctx.beginPath(); ctx.arc(hp[0], hp[1], r, 0, Math.PI * 2); ctx.fill();
        },
      });
    }

    // Joints dots
    bp.forEach((p3) => {
      const p = project(p3, w, h);
      if (!p) return;
      drawItems.push({
        z: p[2] - 0.02,
        fn: () => {
          ctx.fillStyle = "#e2e8f0";
          ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(2, p[3] * 0.026), 0, Math.PI * 2); ctx.fill();
        },
      });
    });

    // Incoming Ball
    if (inFlight && ball[2] < 4.5) {
      const bsh = project([ball[0], ball[1], 0.01], w, h);
      if (bsh) {
        ctx.fillStyle = "rgba(239,68,68,0.26)";
        ctx.beginPath(); ctx.ellipse(bsh[0], bsh[1], bsh[3] * 0.16, bsh[3] * 0.08, 0, 0, Math.PI * 2); ctx.fill();
      }
      const b2 = project(ball, w, h);
      const t2 = project(torso, w, h);
      if (b2 && t2) {
        drawItems.push({
          z: b2[2] + 0.01,
          fn: () => {
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = rec.frames.body_surface_clearance[frame] < 0.15 ? "#ef4444" : "rgba(251,191,36,0.5)";
            ctx.lineWidth = 1.4;
            ctx.beginPath(); ctx.moveTo(b2[0], b2[1]); ctx.lineTo(t2[0], t2[1]); ctx.stroke();
            ctx.setLineDash([]);
          },
        });
      }
      if (b2) {
        drawItems.push({
          z: b2[2] - 0.05,
          fn: () => {
            const r = Math.max(6, b2[3] * (rec.ball_radius_m || 0.127));
            const grad = ctx.createRadialGradient(b2[0] - r * 0.35, b2[1] - r * 0.35, 1, b2[0], b2[1], r);
            grad.addColorStop(0, "#fda4af"); grad.addColorStop(0.55, "#ef4444"); grad.addColorStop(1, "#7f1d1d");
            ctx.fillStyle = grad;
            ctx.beginPath(); ctx.arc(b2[0], b2[1], r, 0, Math.PI * 2); ctx.fill();
          },
        });
      }
    }

    drawItems.sort((a, b) => b.z - a.z).forEach((d) => d.fn());

    // HUD
    const tSec = frame * rec.dt_s;
    el("hudTelemetry").innerHTML =
      `t = ${tSec.toFixed(2)}s / ${rec.duration_s.toFixed(2)}s<br>` +
      `min link d = ${rec.frames.body_surface_clearance[frame].toFixed(2)} m | pelvis d = ${rec.frames.pelvis_clearance[frame].toFixed(2)} m<br>` +
      `||a_t||₂ = ${rec.frames.action_l2[frame].toFixed(2)} | outcome = ${rec.outcome.toUpperCase()}`;

    const stepNow = frame * rec.stride;
    const recentEv = (rec.events || []).filter((ev) => Math.abs(ev.step - stepNow) <= 4);
    const chip = el("hudBadge");
    chip.className = "event-chip";
    if (recentEv.some((e) => e.event === "hit")) {
      chip.textContent = "BALL HIT"; chip.classList.add("hit");
    } else if (recentEv.some((e) => e.event === "dodge")) {
      chip.textContent = "DODGED!"; chip.classList.add("dodge");
    } else if (inFlight) {
      chip.textContent = "INCOMING THROW"; chip.classList.add("incoming");
    } else {
      chip.textContent = rec.outcome === "survived" && frame >= rec.frames.body_pos.length - 2 ? "SURVIVED 10s" : "READY / TRACKING";
    }

    el("scrubber").value = frame;
    updateSparkCursors(rec);
  }

  // Controls
  el("playPauseBtn").addEventListener("click", () => {
    playing = !playing;
    el("playPauseBtn").textContent = playing ? "Pause" : "Play";
  });
  el("stepBackBtn").addEventListener("click", () => {
    playing = false; el("playPauseBtn").textContent = "Play";
    frame = Math.max(0, frame - 1); draw();
  });
  el("stepFwdBtn").addEventListener("click", () => {
    playing = false; el("playPauseBtn").textContent = "Play";
    frame = Math.min(replays[activeIdx].frames.body_pos.length - 1, frame + 1); draw();
  });
  el("speedSelect").addEventListener("change", (e) => { speed = Number(e.target.value); });
  el("scrubber").addEventListener("input", (e) => { frame = Number(e.target.value); draw(); });
  el("resetCamBtn").addEventListener("click", () => { yaw = 0.72; pitch = 0.27; dist = 4.6; draw(); });

  // Mouse orbit + zoom
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, yaw, pitch }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    yaw = drag.yaw - (e.clientX - drag.x) * 0.008;
    pitch = Math.max(0.05, Math.min(1.25, drag.pitch + (e.clientY - drag.y) * 0.006));
    draw();
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    dist = Math.max(2.2, Math.min(9.0, dist + e.deltaY * 0.003));
    draw();
  }, { passive: false });

  function tick(ts) {
    const dt = Math.min((ts - lastTs) / 1000, 0.1);
    lastTs = ts;
    const rec = replays[activeIdx];
    if (playing) {
      accum += dt * speed;
      while (accum >= rec.dt_s) {
        accum -= rec.dt_s;
        frame = (frame + 1) % rec.frames.body_pos.length;
      }
      draw();
    }
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", draw);
  setActiveReplay(0);
  requestAnimationFrame(tick);
})();
