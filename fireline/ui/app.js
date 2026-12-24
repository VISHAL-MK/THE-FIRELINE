/* THE FIRELINE — Offline 60 FPS Dual HTML5 Canvas Command Center */

(() => {
  const GRID = 64;
  const CELL_PX = 8; // 64 * 8 = 512px internal resolution

  let staticData = null;
  let stateData = null;
  let benchData = null;
  let playing = false;
  let stepTimer = null;
  let busyStep = false;
  let terrainBaseImg = null; // Offscreen cached base canvas

  const el = (id) => document.getElementById(id);
  const canvasBase = el("canvas-base");
  const canvasOpt = el("canvas-opt");
  const ctxBase = canvasBase.getContext("2d");
  const ctxOpt = canvasOpt.getContext("2d");
  const ctxCompass = el("wind-compass").getContext("2d");
  const ctxSparkBurn = el("spark-burned").getContext("2d");
  const ctxSparkActive = el("spark-active").getContext("2d");

  const layers = {
    terrain: el("lyr-terrain"),
    fuel: el("lyr-fuel"),
    wind: el("lyr-wind"),
    p30: el("lyr-p30"),
    p60: el("lyr-p60"),
    ign: el("lyr-ign"),
    var: el("lyr-var"),
    ret: el("lyr-ret"),
    trails: el("lyr-trails"),
  };

  async function apiGet(url) {
    const res = await fetch(url);
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    return res.json();
  }

  // --- Tabs ---
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(btn.dataset.tab).classList.add("active");
    });
  });

  // --- Pre-render static terrain base layer ---
  function rebuildBaseCanvas() {
    if (!staticData) return;
    const off = document.createElement("canvas");
    off.width = GRID * CELL_PX;
    off.height = GRID * CELL_PX;
    const c = off.getContext("2d");

    const elev = staticData.elevation;
    const veg = staticData.vegetation;
    const water = staticData.water_mask;
    const road = staticData.road_mask;

    let minE = Infinity, maxE = -Infinity;
    for (let r = 0; r < GRID; r++) {
      for (let col = 0; col < GRID; col++) {
        const v = elev[r][col];
        if (v < minE) minE = v;
        if (v > maxE) maxE = v;
      }
    }
    const span = Math.max(1, maxE - minE);
    const showTerrain = layers.terrain.checked;
    const showFuel = layers.fuel.checked;

    for (let r = 0; r < GRID; r++) {
      for (let col = 0; col < GRID; col++) {
        if (water[r][col]) {
          c.fillStyle = "#164e7a";
        } else if (road[r][col]) {
          c.fillStyle = "#525866";
        } else {
          const eNorm = (elev[r][col] - minE) / span;
          const vNorm = veg[r][col];
          // Subtle hillshade
          const dzc = col < GRID - 1 ? elev[r][col + 1] - elev[r][col] : 0;
          const dzr = r < GRID - 1 ? elev[r + 1][col] - elev[r][col] : 0;
          const shade = showTerrain ? Math.max(-18, Math.min(22, -(dzr + dzc) * 0.65)) : 0;

          let R = 28, G = 42, B = 32;
          if (showTerrain) {
            R += Math.round(eNorm * 34);
            G += Math.round(eNorm * 32);
            B += Math.round(eNorm * 24);
          }
          if (showFuel) {
            // Lush dark olive/emerald gradient for dense eucalyptus/shola vegetation
            R = Math.round(R * 0.6 + (22 + (1 - vNorm) * 44) * 0.4);
            G = Math.round(G * 0.55 + (52 + vNorm * 58) * 0.45);
            B = Math.round(B * 0.6 + (30 + (1 - vNorm) * 20) * 0.4);
          }
          R = Math.max(8, Math.min(255, R + shade));
          G = Math.max(12, Math.min(255, G + shade));
          B = Math.max(12, Math.min(255, B + shade));
          c.fillStyle = `rgb(${R},${G},${B})`;
        }
        c.fillRect(col * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
      }
    }

    // Subtle 8x8 tactical grid lines (every 800m)
    c.strokeStyle = "rgba(255,255,255,0.045)";
    c.lineWidth = 1;
    for (let i = 8; i < GRID; i += 8) {
      c.beginPath();
      c.moveTo(i * CELL_PX, 0);
      c.lineTo(i * CELL_PX, GRID * CELL_PX);
      c.stroke();
      c.beginPath();
      c.moveTo(0, i * CELL_PX);
      c.lineTo(GRID * CELL_PX, i * CELL_PX);
      c.stroke();
    }

    terrainBaseImg = off;
  }

  function renderMap(ctx, sideData, isOptimized) {
    if (!staticData || !stateData || !terrainBaseImg) return;
    ctx.drawImage(terrainBaseImg, 0, 0);

    const state = sideData.state;
    const intensity = sideData.intensity;
    const retardant = sideData.retardant;

    // 1) Optional Ignition Risk heatmap (static + weather)
    if (layers.ign.checked && stateData.optimized.ignition_risk) {
      const ir = stateData.optimized.ignition_risk;
      for (let r = 0; r < GRID; r++) {
        for (let c = 0; c < GRID; c++) {
          const p = ir[r][c];
          if (p > 0.14 && state[r][c] === 0) {
            ctx.fillStyle = `rgba(250, 204, 21, ${(p * 0.42).toFixed(2)})`;
            ctx.fillRect(c * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
          }
        }
      }
    }

    // 2) Optional AI +60m and +30m forecast overlays (on Optimised map, faint on both if desired)
    if (isOptimized && layers.p60.checked && sideData.forecast_60m) {
      const f60 = sideData.forecast_60m;
      for (let r = 0; r < GRID; r++) {
        for (let c = 0; c < GRID; c++) {
          const p = f60[r][c];
          if (p > 0.15 && state[r][c] === 0) {
            ctx.fillStyle = `rgba(168, 85, 247, ${(Math.min(0.45, p * 0.45)).toFixed(2)})`;
            ctx.fillRect(c * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
          }
        }
      }
    }

    if (isOptimized && layers.p30.checked && sideData.forecast_30m) {
      const f30 = sideData.forecast_30m;
      for (let r = 0; r < GRID; r++) {
        for (let c = 0; c < GRID; c++) {
          const p = f30[r][c];
          if (p > 0.14 && state[r][c] === 0) {
            ctx.fillStyle = `rgba(244, 63, 94, ${(Math.min(0.55, p * 0.58)).toFixed(2)})`;
            ctx.fillRect(c * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
          }
        }
      }
    }

    // 3) Dynamic fire / burned / suppressed / retardant cells
    for (let r = 0; r < GRID; r++) {
      for (let c = 0; c < GRID; c++) {
        const st = state[r][c];
        const x = c * CELL_PX;
        const y = r * CELL_PX;
        if (st === 2) {
          ctx.fillStyle = "rgba(28, 32, 42, 0.88)";
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
        } else if (st === 3 && layers.ret.checked) {
          ctx.fillStyle = "rgba(34, 211, 238, 0.72)";
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
        } else if (st === 1) {
          const inten = intensity[r][c];
          if (inten > 0.68) {
            ctx.fillStyle = "#fef08a";
            ctx.fillRect(x, y, CELL_PX, CELL_PX);
            ctx.fillStyle = "rgba(239,68,68,0.68)";
            ctx.fillRect(x + 1, y + 1, CELL_PX - 2, CELL_PX - 2);
          } else if (inten > 0.42) {
            ctx.fillStyle = "#f97316";
            ctx.fillRect(x, y, CELL_PX, CELL_PX);
          } else {
            ctx.fillStyle = "#dc2626";
            ctx.fillRect(x, y, CELL_PX, CELL_PX);
          }
        } else if (layers.ret.checked && retardant[r][c] > 0.15) {
          ctx.fillStyle = `rgba(34, 211, 238, ${(retardant[r][c] * 0.52).toFixed(2)})`;
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
        }
      }
    }

    // 4) Assets / Value-at-Risk zones
    if (layers.var.checked && staticData.assets) {
      staticData.assets.forEach((a) => {
        const cx = (a.col + 0.5) * CELL_PX;
        const cy = (a.row + 0.5) * CELL_PX;
        ctx.strokeStyle = "rgba(250, 204, 21, 0.78)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.arc(cx, cy, a.radius_cells * CELL_PX, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#facc15";
        ctx.fillRect(cx - 2.5, cy - 2.5, 5, 5);
      });
    }

    // 5) Bases
    staticData.bases.forEach(([br, bc]) => {
      const cx = (bc + 0.5) * CELL_PX;
      const cy = (br + 0.5) * CELL_PX;
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = "#2dd4bf";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#2dd4bf";
      ctx.font = "bold 7px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("H", cx, cy + 0.5);
    });

    // 6) Wind Vector Field
    if (layers.wind.checked) {
      const w = stateData.weather;
      const rad = (w.wind_dir_deg * Math.PI) / 180;
      const dx = Math.sin(rad);
      const dy = -Math.cos(rad);
      const len = 7 + Math.min(10, w.wind_speed_ms * 0.7);
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.fillStyle = "rgba(255,255,255,0.34)";
      ctx.lineWidth = 1;
      for (let r = 6; r < GRID; r += 10) {
        for (let c = 6; c < GRID; c += 10) {
          const x0 = (c + 0.5) * CELL_PX;
          const y0 = (r + 0.5) * CELL_PX;
          const x1 = x0 + dx * len;
          const y1 = y0 + dy * len;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          // arrowhead
          ctx.beginPath();
          ctx.arc(x1, y1, 1.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 7) Unit Trails, Target Vectors & Icons
    sideData.units.forEach((u) => {
      const color =
        u.disabled ? "#64748b" :
        u.unit_type === "air_tanker" ? "#38bdf8" :
        u.unit_type === "bulldozer" ? "#eab308" :
        u.unit_type === "fire_engine" ? "#a78bfa" : "#2dd4bf";

      if (layers.trails.checked && u.trail && u.trail.length > 1) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        u.trail.forEach(([tr, tc], idx) => {
          const tx = (tc + 0.5) * CELL_PX;
          const ty = (tr + 0.5) * CELL_PX;
          if (idx === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        });
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      if (layers.trails.checked && u.target && !u.disabled) {
        const ux = (u.col + 0.5) * CELL_PX;
        const uy = (u.row + 0.5) * CELL_PX;
        const tx = (u.target[1] + 0.5) * CELL_PX;
        const ty = (u.target[0] + 0.5) * CELL_PX;
        ctx.strokeStyle = u.target_mode === "indirect" ? "rgba(34,211,238,0.65)" : "rgba(251,146,60,0.55)";
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(ux, uy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const cx = (u.col + 0.5) * CELL_PX;
      const cy = (u.row + 0.5) * CELL_PX;
      ctx.fillStyle = color;
      ctx.strokeStyle = "#080d14";
      ctx.lineWidth = 1.5;

      if (u.unit_type === "air_tanker") {
        // Triangle / aircraft
        ctx.beginPath();
        ctx.moveTo(cx, cy - 7);
        ctx.lineTo(cx + 6.5, cy + 5.5);
        ctx.lineTo(cx - 6.5, cy + 5.5);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (u.unit_type === "bulldozer") {
        // Diamond
        ctx.beginPath();
        ctx.moveTo(cx, cy - 6.5);
        ctx.lineTo(cx + 6.5, cy);
        ctx.lineTo(cx, cy + 6.5);
        ctx.lineTo(cx - 6.5, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (u.unit_type === "fire_engine") {
        // Square
        ctx.fillRect(cx - 5, cy - 5, 10, 10);
        ctx.strokeRect(cx - 5, cy - 5, 10, 10);
      } else {
        // Circle (ground crew)
        ctx.beginPath();
        ctx.arc(cx, cy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    });
  }

  function renderCompass() {
    if (!stateData) return;
    const w = stateData.weather;
    const c = ctxCompass;
    c.clearRect(0, 0, 40, 40);
    c.strokeStyle = "#2b3e55";
    c.lineWidth = 1.5;
    c.beginPath();
    c.arc(20, 20, 16, 0, Math.PI * 2);
    c.stroke();

    const rad = (w.wind_dir_deg * Math.PI) / 180;
    const dx = Math.sin(rad) * 12;
    const dy = -Math.cos(rad) * 12;
    c.strokeStyle = "#2dd4bf";
    c.lineWidth = 2.2;
    c.beginPath();
    c.moveTo(20 - dx * 0.65, 20 - dy * 0.65);
    c.lineTo(20 + dx, 20 + dy);
    c.stroke();
    c.fillStyle = "#2dd4bf";
    c.beginPath();
    c.arc(20 + dx, 20 + dy, 2.5, 0, Math.PI * 2);
    c.fill();

    el("wind-readout").textContent = `${w.wind_speed_ms.toFixed(1)} m/s · ${Math.round(w.wind_dir_deg)}°`;
  }

  function drawSparkline(ctx, key) {
    if (!stateData) return;
    const hb = stateData.history.baseline;
    const ho = stateData.history.optimized;
    const W = ctx.canvas.width;
    const H = ctx.canvas.height;
    ctx.clearRect(0, 0, W, H);

    let maxVal = 10;
    hb.forEach((p) => (maxVal = Math.max(maxVal, p[key])));
    ho.forEach((p) => (maxVal = Math.max(maxVal, p[key])));

    const plot = (arr, color) => {
      if (arr.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      arr.forEach((pt, idx) => {
        const x = 6 + (idx / Math.max(1, arr.length - 1)) * (W - 12);
        const y = H - 8 - (pt[key] / maxVal) * (H - 18);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();

    plot(hb, "#f97316");
    plot(ho, "#2dd4bf");

    ctx.fillStyle = "#8fa3b8";
    ctx.font = "10px monospace";
    ctx.fillText(`max ${Math.round(maxVal)}`, 6, 12);
  }

  function fmtDelta(optV, baseV, lowerIsBetter = true) {
    if (baseV <= 0.001) return { txt: "—", cls: "neutral" };
    const pct = ((optV - baseV) / baseV) * 100;
    const good = lowerIsBetter ? pct <= 0 : pct >= 0;
    return { txt: `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}% vs base`, cls: good ? "" : "worse" };
  }

  function updateHUD() {
    if (!stateData) return;
    const mins = stateData.time_min;
    const hh = String(Math.floor(mins / 60)).padStart(2, "0");
    const mm = String(mins % 60).padStart(2, "0");
    el("sim-clock").textContent = `T+${hh}:${mm}`;
    el("sim-tick").textContent = `${stateData.step} / ${stateData.max_steps}`;
    el("sim-seed").textContent = `${stateData.seed}`;

    const bk = stateData.baseline.kpis;
    const ok = stateData.optimized.kpis;

    el("base-burned-badge").textContent = `${bk.burned_ha} ha`;
    el("base-active-badge").textContent = `${bk.active_cells} active`;
    el("opt-burned-badge").textContent = `${ok.burned_ha} ha`;
    el("opt-active-badge").textContent = `${ok.active_cells} active`;

    el("k-opt-burned").textContent = ok.burned_ha;
    el("k-base-burned").textContent = `vs ${bk.burned_ha}`;
    const db = fmtDelta(ok.burned_ha, bk.burned_ha, true);
    el("k-delta-burned").textContent = db.txt;
    el("k-delta-burned").className = `k-delta ${db.cls}`;

    el("k-opt-var").textContent = ok.var_loss.toFixed(1);
    el("k-base-var").textContent = `vs ${bk.var_loss.toFixed(1)}`;
    const dv = fmtDelta(ok.var_loss, bk.var_loss, true);
    el("k-delta-var").textContent = dv.txt;
    el("k-delta-var").className = `k-delta ${dv.cls}`;

    el("k-opt-dist").textContent = ok.travel_km.toFixed(1);
    el("k-base-dist").textContent = `vs ${bk.travel_km.toFixed(1)}`;
    const dd = fmtDelta(ok.travel_km, bk.travel_km, true);
    el("k-delta-dist").textContent = dd.txt;
    el("k-delta-dist").className = `k-delta ${dd.cls}`;

    el("k-opt-replans").textContent = stateData.optimized.replan_count;
    el("k-opt-ms").textContent = `${ok.tick_ms.toFixed(1)} ms`;
    el("k-status-contain").textContent = ok.contained ? `Contained T+${ok.containment_min}m` : "Active Front";

    // Unit telemetry list
    const ul = el("unit-list");
    ul.innerHTML = "";
    stateData.optimized.units.forEach((u) => {
      const capPct = Math.round((u.capacity_remaining / Math.max(1, u.max_capacity)) * 100);
      const row = document.createElement("div");
      row.className = `unit-row ${u.disabled ? "disabled" : ""}`;
      row.title = "Click to simulate unit failure / recovery";
      row.innerHTML = `
        <div class="u-top">
          <span class="u-id">${u.unit_id} <small style="color:#8fa3b8;font-weight:500">${u.unit_type.replace("_", " ")}</small></span>
          <span class="u-status ${u.status}">${u.status}${u.cooldown_left > 0 ? " " + u.cooldown_left + "t" : ""}</span>
        </div>
        <div class="cap-bar"><div class="cap-fill" style="width:${capPct}%"></div></div>
        <div class="u-meta">
          <span>Cap ${u.capacity_remaining}/${u.max_capacity} · ${u.total_distance_km} km</span>
          <span>${u.target ? `${u.target_mode.toUpperCase()} (${u.target[0]},${u.target[1]})` : "—"}</span>
        </div>`;
      row.addEventListener("click", async () => {
        stateData = await apiPost("/api/inject", { toggle_unit_id: u.unit_id });
        renderAll();
      });
      ul.appendChild(row);
    });

    renderCompass();
    drawSparkline(ctxSparkBurn, "burned");
    drawSparkline(ctxSparkActive, "active");
  }

  function renderAuditPanels() {
    if (!staticData) return;
    const dq = staticData.data_quality;
    if (dq && dq.terrain) {
      const t = dq.terrain;
      const w = dq.weather;
      el("quality-box").innerHTML = `
        <div class="audit-kv"><span>Terrain rows ingested</span><b>${t.rows_ingested}</b></div>
        <div class="audit-kv"><span>Duplicates removed</span><b>${t.duplicates_removed}</b></div>
        <div class="audit-kv"><span>Multi-source conflicts fused</span><b>${t.conflicts_resolved}</b></div>
        <div class="audit-kv"><span>Outliers clamped/flagged</span><b>${t.outliers_total}</b></div>
        <div class="audit-kv"><span>Spatial missing imputed</span><b>${t.missing_imputed.unique_cells_with_any_missing} cells</b></div>
        <div class="audit-kv"><span>Weather angles wrapped</span><b>${w.wind_angles_wrapped}</b></div>
        <div class="audit-kv"><span>Weather missing imputed</span><b>${w.missing_fields_imputed} fields</b></div>
      `;
    }

    const ai = staticData.ai_metrics;
    if (ai && ai.spread && ai.spread.horizons) {
      let rows = "";
      Object.entries(ai.spread.horizons).forEach(([hz, vals]) => {
        const p = vals.physics_prior;
        const a = vals.ai_residual;
        rows += `<tr>
          <td><b>${hz}</b></td>
          <td>${p.pr_auc.toFixed(3)} → <b style="color:#2dd4bf">${a.pr_auc.toFixed(3)}</b></td>
          <td>${a.iou.toFixed(3)}</td>
          <td>${a.brier.toFixed(3)}</td>
        </tr>`;
      });
      el("ai-box").innerHTML = `
        <div style="color:#8fa3b8;font-size:10px;margin-bottom:4px">Backend: <b>${ai.spread.backend}</b> · ${ai.spread.split}</div>
        <table>
          <thead><tr><th>Hz</th><th>PR-AUC (Prior→AI)</th><th>IoU</th><th>Brier</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    if (benchData && benchData.baseline) {
      const b = benchData.baseline;
      const o = benchData.optimized;
      const g = benchData.percent_delta_opt_vs_base;
      el("bench-box").innerHTML = `
        <div style="color:#8fa3b8;font-size:10px;margin-bottom:4px">${benchData.n_seeds} identical seeds × ${benchData.steps_per_episode} ticks</div>
        <table>
          <thead><tr><th>KPI</th><th>Baseline</th><th>Optimised</th><th>Delta</th></tr></thead>
          <tbody>
            <tr><td>Burned (ha)</td><td>${b.burned_area_ha.mean.toFixed(1)}</td><td><b>${o.burned_area_ha.mean.toFixed(1)}</b></td><td style="color:#34d399">${g.burned_area_pct}%</td></tr>
            <tr><td>VAR Loss</td><td>${b.var_loss.mean.toFixed(1)}</td><td><b>${o.var_loss.mean.toFixed(1)}</b></td><td style="color:#34d399">${g.var_loss_pct}%</td></tr>
            <tr><td>Travel (km)</td><td>${b.total_travel_km.mean.toFixed(1)}</td><td><b>${o.total_travel_km.mean.toFixed(1)}</b></td><td>${g.travel_km_pct}%</td></tr>
            <tr><td>Efficiency</td><td>${b.resource_efficiency.mean.toFixed(2)}</td><td><b>${o.resource_efficiency.mean.toFixed(2)}</b></td><td style="color:#34d399">${g.efficiency_pct}%</td></tr>
            <tr><td>Wind-Shift</td><td>${benchData.wind_shift_baseline.burned_area_ha.mean.toFixed(1)}</td><td><b>${benchData.wind_shift_optimized.burned_area_ha.mean.toFixed(1)}</b></td><td style="color:#34d399">${g.wind_shift_burned_pct}%</td></tr>
          </tbody>
        </table>
      `;
    } else {
      el("bench-box").innerHTML = `<span style="color:#8fa3b8">Run <code>python -m fireline.run_benchmark</code> to populate.</span>`;
    }
  }

  function renderAll() {
    if (!staticData || !stateData) return;
    renderMap(ctxBase, stateData.baseline, false);
    renderMap(ctxOpt, stateData.optimized, true);
    updateHUD();
  }

  async function doStep(n = 1) {
    if (busyStep) return;
    busyStep = true;
    try {
      stateData = await apiPost("/api/step", { n });
      renderAll();
      if (stateData.step >= stateData.max_steps) stopPlay();
    } finally {
      busyStep = false;
    }
  }

  function startPlay() {
    playing = true;
    el("btn-play").textContent = "⏸ Pause";
    const schedule = () => {
      if (!playing) return;
      const spd = Number(el("speed-slider").value);
      const delay = Math.max(90, 950 - spd * 105);
      stepTimer = setTimeout(async () => {
        await doStep(1);
        schedule();
      }, delay);
    };
    schedule();
  }

  function stopPlay() {
    playing = false;
    el("btn-play").textContent = "▶ Play";
    if (stepTimer) clearTimeout(stepTimer);
  }

  // Controls wiring
  el("btn-play").addEventListener("click", () => (playing ? stopPlay() : startPlay()));
  el("btn-step").addEventListener("click", () => doStep(1));
  el("btn-step5").addEventListener("click", () => doStep(5));
  el("btn-reset").addEventListener("click", async () => {
    stopPlay();
    stateData = await apiPost("/api/reset", { seed: stateData.seed });
    renderAll();
  });
  el("btn-new-seed").addEventListener("click", async () => {
    stopPlay();
    const newSeed = Math.floor(Math.random() * 900) + 100;
    stateData = await apiPost("/api/reset", { seed: newSeed });
    renderAll();
  });

  // Layer toggles
  Object.values(layers).forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb === layers.terrain || cb === layers.fuel) rebuildBaseCanvas();
      renderAll();
    });
  });

  // Canvas click-to-ignite & hover readout
  function attachCanvasEvents(canvas) {
    canvas.addEventListener("mousemove", (e) => {
      if (!staticData || !stateData) return;
      const rect = canvas.getBoundingClientRect();
      const c = Math.floor(((e.clientX - rect.left) / rect.width) * GRID);
      const r = Math.floor(((e.clientY - rect.top) / rect.height) * GRID);
      if (r < 0 || r >= GRID || c < 0 || c >= GRID) return;
      const stNames = ["Unburned", "Burning", "Burned", "Suppressed", "Non-burn"];
      const p30 = stateData.optimized.forecast_30m[r][c];
      el("hover-readout").textContent =
        `(${r},${c}) Elev ${Math.round(staticData.elevation[r][c])}m · Fuel ${staticData.vegetation[r][c].toFixed(2)} · VAR ${staticData.value_at_risk[r][c].toFixed(2)} · P30 ${Math.round(p30 * 100)}% · ${stNames[stateData.optimized.state[r][c]]}`;
    });
    canvas.addEventListener("click", async (e) => {
      const rect = canvas.getBoundingClientRect();
      const c = Math.floor(((e.clientX - rect.left) / rect.width) * GRID);
      const r = Math.floor(((e.clientY - rect.top) / rect.height) * GRID);
      if (r < 0 || r >= GRID || c < 0 || c >= GRID) return;
      stateData = await apiPost("/api/inject", { ignite_cell: [r, c] });
      renderAll();
    });
  }
  attachCanvasEvents(canvasBase);
  attachCanvasEvents(canvasOpt);

  // Injectors
  const syncSliderLabels = () => {
    el("inj-dir-val").textContent = `${el("inj-dir").value}°`;
    el("inj-spd-val").textContent = `${Number(el("inj-spd").value).toFixed(1)} m/s`;
    el("inj-moist-val").textContent = `${Number(el("inj-moist").value).toFixed(2)}`;
  };
  ["inj-dir", "inj-spd", "inj-moist"].forEach((id) => el(id).addEventListener("input", syncSliderLabels));

  el("btn-apply-weather").addEventListener("click", async () => {
    stateData = await apiPost("/api/inject", {
      wind_dir_deg: Number(el("inj-dir").value),
      wind_speed_ms: Number(el("inj-spd").value),
      moisture_offset: Number(el("inj-moist").value),
    });
    renderAll();
  });
  el("btn-clear-weather").addEventListener("click", async () => {
    stateData = await apiPost("/api/inject", { clear_weather_overrides: true });
    el("inj-moist").value = "0";
    syncSliderLabels();
    renderAll();
  });
  el("preset-veer").addEventListener("click", async () => {
    const newDir = (Math.round(stateData.weather.wind_dir_deg) + 55) % 360;
    const newSpd = Math.min(18, stateData.weather.wind_speed_ms + 3.5);
    el("inj-dir").value = String(newDir);
    el("inj-spd").value = String(newSpd.toFixed(1));
    syncSliderLabels();
    stateData = await apiPost("/api/inject", { wind_dir_deg: newDir, wind_speed_ms: newSpd });
    renderAll();
  });
  el("preset-drought").addEventListener("click", async () => {
    el("inj-moist").value = "-0.08";
    syncSliderLabels();
    stateData = await apiPost("/api/inject", { moisture_offset: -0.08 });
    renderAll();
  });
  el("preset-calm").addEventListener("click", async () => {
    el("inj-spd").value = "2.5";
    syncSliderLabels();
    stateData = await apiPost("/api/inject", { wind_speed_ms: 2.5 });
    renderAll();
  });
  el("preset-spot").addEventListener("click", async () => {
    stateData = await apiPost("/api/inject", { ignite_cell: [22, 39] });
    renderAll();
  });

  // Boot
  async function init() {
    [staticData, stateData, benchData] = await Promise.all([
      apiGet("/api/static-map"),
      apiGet("/api/state"),
      apiGet("/api/benchmarks"),
    ]);
    el("inj-dir").value = String(Math.round(stateData.weather.wind_dir_deg));
    el("inj-spd").value = String(stateData.weather.wind_speed_ms.toFixed(1));
    syncSliderLabels();
    rebuildBaseCanvas();
    renderAuditPanels();
    renderAll();
  }

  init().catch((err) => {
    console.error("Failed to initialize FIRELINE UI:", err);
  });
})();
