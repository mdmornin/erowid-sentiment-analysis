// Animated report map: canvas, two morphing UMAP layouts, density outlines, tour and drift.
// Adapted from the dream report map. Uses helpers from report_template.html.
const TripMap = (() => {
  const M = DATA.map, N = M.i.length, LAY = M.layouts, $ = id => document.getElementById(id), cv = $("map"), g = cv.getContext("2d");
  let calm = matchMedia("(prefers-reduced-motion: reduce)").matches; // no autoplay; pressing Tour, Drift or Replay lifts it
  const P = M.i.map(i => DATA.points[i]), drugs = P.map(p => p.drug), cls = drugs.map(classOf);
  const vMean = P.reduce((s, p) => s + p.v, 0) / N, vSd = Math.sqrt(P.reduce((s, p) => s + (p.v - vMean) ** 2, 0) / N);
  const mood = P.map(p => Math.round(Math.max(-2, Math.min(2, (p.v - vMean) / vSd)) * 2) / 2);
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const colorOf = c => css(`--s${CLASS_ORDER.indexOf(c) + 1}`), pc = v => Math.round(v * 100) + "%";
  const flat = a => Float32Array.from(a), pos = { loose: flat(LAY.loose.xy), clustered: flat(LAY.clustered.xy) };
  const rnd = (s => () => (s = (s * 16807) % 2147483647) / 2147483647)(20261229);
  const cloud = new Float32Array(2 * N), delay = new Float32Array(N), bend = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const a = rnd() * 6.283, r = 138 * Math.sqrt(-Math.log(1 - rnd() * .98));
    cloud[2 * i] = 500 + r * Math.cos(a); cloud[2 * i + 1] = 500 + r * Math.sin(a); delay[i] = rnd() * .45; bend[i] = (rnd() - .5) * .5;
  }
  const HOME = { x: 500, y: 500, k: 1 };
  let W = 0, H = 0, dpr = 1, layout = "clustered", mode = "class", selC = null, selD = null, hov = null, pin = -1, lines = true;
  let cur = cloud.slice(), morph = null, labels = 0, started = false, raf = 0, timers = [], tour = null, drift = null;
  let cam = { ...HOME }, fly = null, edge = 0, edgeAnim = null, march = 0, pulse = 0, sprites = {}, paths = {};
  const ease = t => t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sx = x => ((x - cam.x) * cam.k / 1000 + .5) * W, sy = y => ((cam.y - y) * cam.k / 1000 + .5) * H;
  const wx = p => (p / W - .5) * 1000 / cam.k + cam.x, wy = p => cam.y - (p / H - .5) * 1000 / cam.k;
  const shown = i => selD !== null ? drugs[i] === selD : selC === null || cls[i] === selC;

  // ---------- setup that depends on size or theme ----------
  function resize() {
    W = cv.clientWidth; H = Math.round(clamp(W * .68, 400, 720)); dpr = Math.min(devicePixelRatio || 1, 2);
    cv.style.height = H + "px"; cv.width = W * dpr; cv.height = H * dpr;
    paths = {};
    for (const l in LAY) { paths[l] = {}; for (const c in LAY[l].contours) paths[l][c] = LAY[l].contours[c].map(level => level.map(ring)); }
  }
  function ring(r) { // closed, smoothed through the midpoints of its vertices
    const p = new Path2D(), n = r.length / 2 - 1, X = i => r[2 * (i % n)] / 1000 * W, Y = i => (1 - r[2 * (i % n) + 1] / 1000) * H;
    let len = 0; p.moveTo((X(0) + X(1)) / 2, (Y(0) + Y(1)) / 2);
    for (let i = 1; i <= n; i++) { p.quadraticCurveTo(X(i), Y(i), (X(i) + X(i + 1)) / 2, (Y(i) + Y(i + 1)) / 2); len += Math.hypot(X(i + 1) - X(i), Y(i + 1) - Y(i)); }
    p.closePath(); return { p, len };
  }
  function dot(color, r, a) {
    const key = color + r.toFixed(1) + a; if (sprites[key]) return sprites[key];
    const s = document.createElement("canvas"), d = Math.ceil((r * 2 + 1) * dpr); s.width = s.height = d;
    const c = s.getContext("2d"); c.globalAlpha = a; c.fillStyle = color; c.beginPath(); c.arc(d / 2, d / 2, r * dpr, 0, 7); c.fill();
    return sprites[key] = { s, w: d / dpr };
  }

  // ---------- drawing ----------
  function draw() {
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const col = {}; CLASS_ORDER.forEach(c => col[c] = colorOf(c));
    const focus = selD !== null ? classOf(selD) : selC ?? hov, r = (W < 600 ? 1.4 : 1.9) * Math.min(2.2, Math.sqrt(cam.k));
    if (lines && edge > 0) outlines(col, focus);
    const gone = dot(css("--axis"), r * .8, .35), bit = mode === "hard" ? 1 : mode === "mystic" ? 2 : 0, hotCol = css(bit === 1 ? "--s8" : "--s7");
    const hot = bit ? dot(hotCol, r * 1.35, .9) : null, byClass = {}, byMood = {}, late = [];
    CLASS_ORDER.forEach(c => byClass[c] = dot(col[c], selD !== null ? r * 1.5 : r, selD !== null ? .9 : .68));
    if (mode === "mood") for (let v = -2; v <= 2; v += .5) byMood[v] = dot(divColor(-v * 1.25), r, .85);
    for (let i = 0; i < N; i++) {
      const x = sx(cur[2 * i]), y = sy(cur[2 * i + 1]); if (x < -8 || y < -8 || x > W + 8 || y > H + 8) continue;
      const on = shown(i); let s = gone;
      if (bit ? on && M.flag[i] & bit : on && selD !== null) { late.push(x, y, i); continue; }
      if (!bit && on) s = mode === "mood" ? byMood[mood[i]] : byClass[cls[i]];
      g.drawImage(s.s, x - s.w / 2, y - s.w / 2, s.w, s.w);
    }
    if (pulse > 0) {
      g.strokeStyle = hotCol; g.lineWidth = 1; g.globalAlpha = .5 * pulse; g.beginPath(); const q = 3 + 13 * (1 - pulse);
      for (let j = 0; j < late.length; j += 3) { g.moveTo(late[j] + q, late[j + 1]); g.arc(late[j], late[j + 1], q, 0, 7); }
      g.stroke(); g.globalAlpha = 1;
    }
    for (let j = 0; j < late.length; j += 3) { const s = hot || (mode === "mood" ? byMood[mood[late[j + 2]]] : byClass[cls[late[j + 2]]]); g.drawImage(s.s, late[j] - s.w / 2, late[j + 1] - s.w / 2, s.w, s.w); }
    if (drift) trail();
    if (labels > 0) names(focus);
    if (pin >= 0) { g.strokeStyle = css("--ink"); g.lineWidth = 2; g.beginPath(); g.arc(sx(cur[2 * pin]), sy(cur[2 * pin + 1]), r + 4, 0, 7); g.stroke(); }
  }
  function outlines(col, focus) {
    const z = cam.k;
    g.save(); g.translate(W / 2, H / 2); g.scale(z, z); g.translate(-cam.x / 1000 * W, -(1 - cam.y / 1000) * H); g.lineJoin = "round";
    CLASS_ORDER.forEach(c => {
      const on = focus === null || focus === c, strong = focus === c;
      paths[layout][c].forEach((level, i) => level.forEach(q => {
        g.globalAlpha = (on ? (strong ? .12 : .05) : .01) * edge; g.fillStyle = col[c]; g.fill(q.p);
        g.globalAlpha = on ? (i === 0 ? .95 : .5) : .12; g.strokeStyle = col[c]; g.lineWidth = (i === 0 ? (strong ? 2.4 : 1.6) : 1) / z;
        if (edge < 1) g.setLineDash([q.len * edge, q.len]);
        else if (strong && i === 0 && march > 0) { g.setLineDash([9 / z, 5 / z]); g.lineDashOffset = -march * 90 / z; }
        else g.setLineDash([]);
        g.stroke(q.p);
      }));
    });
    g.restore(); g.globalAlpha = 1;
  }
  function names(focus) {
    const L = LAY[layout], boxes = [], small = W < 600;
    const put = (t, p, size, weight, alpha, shifts) => {
      g.font = `${weight} ${size}px system-ui, sans-serif`; const hw = g.measureText(t).width / 2 + 4, hh = size * .7; let x = sx(p[0]); const y = sy(p[1]);
      if (x < -hw || x > W + hw || y < -9 || y > H + 9) return;
      x = clamp(x, hw + 2, W - hw - 2);
      for (const dy of shifts) {
        const b = [x - hw, y + dy - hh, x + hw, y + dy + hh]; if (b[1] < 2 || b[3] > H - 2 || boxes.some(o => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) continue;
        boxes.push(b); g.globalAlpha = alpha * labels; g.lineWidth = 4; g.strokeStyle = css("--surface"); g.strokeText(t, x, y + dy); g.fillStyle = css("--ink"); g.fillText(t, x, y + dy); return;
      }
    };
    const far = [0, 17, -17, 34, -34, 51, -51];
    g.textAlign = "center"; g.textBaseline = "middle"; g.lineJoin = "round";
    if (selD !== null) put(selD, L.drug_peak[selD], small ? 13 : 15, 700, 1, far);
    else {
      const zoomed = cam.k >= 1.5;
      if (!zoomed) [...CLASS_ORDER].sort((a, b) => (b === focus) - (a === focus)).forEach(c => put(c + "s", L.class_peak[c], small ? 11 : 13.5, 700, focus === null || focus === c ? 1 : .35, far));
      else DATA.drug_order.filter(d => selC === null || classOf(d) === selC).forEach(d => put(d, L.drug_peak[d], small ? 11 : 13, 600, clamp((cam.k - 1.4) * 4, 0, 1), far));
    }
    g.globalAlpha = 1;
  }

  // ---------- animation loop ----------
  function kick() { if (!raf) raf = requestAnimationFrame(frame); }
  let last = 0;
  function frame(now) {
    raf = 0; const dt = Math.min(.05, (now - last) / 1000 || .016); last = now; let live = false;
    if (morph) {
      morph.t0 ??= now; const t = clamp((now - morph.t0) / morph.dur, 0, 1), a = morph.from, b = morph.to;
      for (let i = 0; i < N; i++) { // slight arcs instead of straight lines
        const e = ease(clamp((t - delay[i]) / .55, 0, 1)), ax = a[2 * i], ay = a[2 * i + 1], dx = b[2 * i] - ax, dy = b[2 * i + 1] - ay, q = Math.sin(Math.PI * e) * bend[i];
        cur[2 * i] = ax + dx * e - dy * q; cur[2 * i + 1] = ay + dy * e + dx * q;
      }
      if (t >= 1) { cur = b.slice(); const f = morph.then; morph = null; f && f(); }
      live = true;
    }
    if (edgeAnim) { edge = clamp(edge + dt / edgeAnim.dur, 0, 1); labels = Math.max(labels, edge); if (edge >= 1) edgeAnim = null; live = true; }
    if (fly) {
      fly.t0 ??= now; const t = clamp((now - fly.t0) / fly.dur, 0, 1), e = ease(t);
      for (const q of ["x", "y"]) cam[q] = fly.from[q] + (fly.to[q] - fly.from[q]) * e;
      cam.k = fly.from.k * (fly.to.k / fly.from.k) ** e; bound(); if (t >= 1) fly = null; live = true;
    }
    if (march > 0) { march = Math.max(0, march - dt); live = true; }
    if (pulse > 0) { pulse = Math.max(0, pulse - dt / 1.6); live = true; }
    if (tour) { tour.t += dt; $("mapProg").style.transform = `scaleX(${clamp(tour.t / tour.hold, 0, 1)})`; if (tour.t > tour.hold) step(1); live = true; }
    if (drift) live = driftFrame(dt) || live;
    draw(); if (live) kick();
  }
  function bound() { cam.k = clamp(cam.k, 1, 8); const m = 500 / cam.k; cam.x = clamp(cam.x, m, 1000 - m); cam.y = clamp(cam.y, m, 1000 - m); cv.style.touchAction = cam.k > 1.01 ? "none" : "pan-y"; }
  function flyTo(to, dur = 1100) { if (calm) { cam = { ...to }; bound(); } else fly = { from: { ...cam }, to, dur }; kick(); }
  function go(l, dur = 1900, then) {
    layout = l; edge = 0; edgeAnim = null;
    const settle = () => { if (calm) edge = labels = 1; else edgeAnim = { dur: 1.1 }; then && then(); };
    if (calm) { cur = pos[l].slice(); settle(); } else { labels = 0; morph = { from: cur.slice(), to: pos[l], dur, then: settle }; }
    kick();
  }
  const later = (ms, f) => timers.push(setTimeout(f, ms));
  function stop() { timers.forEach(clearTimeout); timers = []; started = true; tour = drift = null; pin = -1; $("mapCap").hidden = true; }
  function settleNow() { // interrupting the intro or a morph jumps to its end
    if (morph) { cur = pos[layout].slice(); morph = null; } else if (cur[0] === cloud[0] && cur[1] === cloud[1]) cur = pos[layout].slice();
    edgeAnim = null; edge = labels = 1;
  }
  function start() { // cloud -> loose -> clustered -> outlines
    if (started) return; started = true;
    if (calm) { go("clustered"); return controls(); }
    layout = "loose"; morph = { from: cloud, to: pos.loose, dur: 2100, then: () => later(500, () => { go("clustered", 2300); controls(); }) }; controls(); kick();
  }

  // ---------- selection, tour, drift ----------
  function frameOf(c) { // fit the largest half-mass region of a class
    const L = LAY[layout].contours[c], rings = L[1].length ? L[1] : L[0], r = rings.reduce((a, b) => b.length > a.length ? b : a);
    const xs = r.filter((_, i) => !(i % 2)), ys = r.filter((_, i) => i % 2), a = Math.min(...xs), b = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    return { x: (a + b) / 2, y: (y0 + y1) / 2, k: clamp(620 / Math.max(b - a, y1 - y0), 1.5, 3.5) };
  }
  function selectClass(c) { selC = c; selD = null; march = calm || c === null ? 0 : 2.5; flyTo(c === null ? HOME : frameOf(c)); controls(); }
  function selectDrug(d) { selD = d; selC = null; flyTo(HOME); if (d) caption(drugText(d), false); controls(); }
  function caption(html, bar) { $("mapCap").hidden = false; $("mapText").innerHTML = html; $("mapBarline").hidden = !bar; $("mapNext").hidden = !bar; }
  const link = i => `<a href="https://erowid.org/experiences/exp.php?ID=${P[i].id}" target="_blank" rel="noopener">${esc(P[i].title)}</a>`;
  function drugText(d) {
    const s = M.same_drug[d], n = drugs.filter(x => x === d).length;
    return `<b>${d}</b> <span class="k">${classOf(d)} · ${n} reports</span><br>${pc(s[0])} of a typical ${d} report's nearest neighbours are also ${d}, against ${s[1] < .01 ? "under 1%" : pc(s[1])} by chance. The other drug it sits closest to is <b>${s[2]}</b>.`;
  }
  function step(d) {
    tour.i += d; if (tour.i >= tour.list.length) { stop(); return selectClass(null); }
    tour.t = 0; const c = tour.list[tour.i], ds = DATA.drug_order.filter(x => classOf(x) === c); selectClass(c);
    const keys = DATA.sig_keys.filter(k => k.startsWith("dom_")), avg = k => ds.reduce((s, x) => s + DATA.drugs[x].z[k], 0) / ds.length;
    const top = [...keys].sort((a, b) => avg(b) - avg(a)).slice(0, 2).map(prettyKey), s = M.same_class[c];
    caption(`<b>${c}s</b> <span class="k">${tour.i + 1} of ${tour.list.length}</span><br>${ds.join(", ")}<br><span class="k">Most raised: ${top.join(" and ")} · ${pc(s[0])} of nearest neighbours share the class (chance ${pc(s[1])}) · otherwise closest to ${s[2].toLowerCase()}s</span>`, true);
  }
  function startTour() { calm = false; stop(); settleNow(); mode = "class"; tour = { i: -1, t: 0, hold: 7, list: CLASS_ORDER }; step(1); }
  function startDrift() {
    calm = false; stop(); settleNow(); selC = selD = null; mode = "class"; controls();
    const Q = pos[layout], path = [Math.floor(Math.random() * N)], seen = new Set([drugs[path[0]]]); let ang = Math.random() * 6.283;
    const turnTo = a => Math.abs(Math.atan2(Math.sin(a - ang), Math.cos(a - ang)));
    for (let h = 0; h < 14; h++) { // hop to a nearby report, roughly straight on, preferring a drug not visited yet
      const i = path.at(-1); let best = -1, bs = 1e9;
      for (let j = 0; j < N; j++) {
        const dx = Q[2 * j] - Q[2 * i], dy = Q[2 * j + 1] - Q[2 * i + 1], d = Math.hypot(dx, dy); if (d < 25 || path.includes(j)) continue;
        const s = Math.abs(d - 70) + turnTo(Math.atan2(dy, dx)) * 22 + (seen.has(drugs[j]) ? 90 : 0); if (s < bs) { bs = s; best = j; }
      }
      ang = Math.atan2(Q[2 * best + 1] - Q[2 * i + 1], Q[2 * best] - Q[2 * i]); path.push(best); seen.add(drugs[best]);
    }
    drift = { path, u: 0, told: -1 }; kick();
  }
  function driftFrame(dt) {
    const Q = drift.path, end = Q.length - 1; drift.u = Math.min(end, drift.u + dt / 1.4);
    const i = Math.min(end - 1, Math.floor(drift.u)), e = ease(drift.u - i), L = pos[layout], at = q => L[2 * Q[i] + q] + (L[2 * Q[i + 1] + q] - L[2 * Q[i] + q]) * e;
    if (!drift.done) { const s = Math.min(1, dt * 2.5); cam.k += (2.3 - cam.k) * s; cam.x += (at(0) - cam.x) * s; cam.y += (at(1) - cam.y) * s; bound(); }
    const n = Math.floor(drift.u + 1e-6);
    if (n !== drift.told) { drift.told = n; caption(`<span class="k">Drifting between similar reports: ${Q.slice(Math.max(0, n - 3), n).map(j => drugs[j]).join(" → ")}${n ? " →" : ""}</span><br><b>${drugs[Q[n]]}</b> ${link(Q[n])}`, false); }
    if (drift.u >= end && !drift.done) { drift.done = true; later(1500, () => flyTo(HOME)); }
    return !drift.done;
  }
  function trail() {
    const L = pos[layout], Q = drift.path, m = Math.min(Math.floor(drift.u), Q.length - 1), pt = i => [sx(L[2 * Q[i]]), sy(L[2 * Q[i] + 1])], c = css("--ink"); let a = pt(0);
    g.lineCap = "round"; g.strokeStyle = c; g.lineWidth = 2;
    for (let i = 1; i <= m + 1 && i < Q.length; i++) {
      let b = pt(i); if (i === m + 1) { const e = ease(drift.u - m); b = [a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e]; }
      g.globalAlpha = drift.done ? .8 : clamp(1 - (drift.u - i) / 9, .15, .9); g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); a = b;
    }
    g.globalAlpha = 1;
    for (let i = 0; i <= m; i++) { g.fillStyle = colorOf(cls[Q[i]]); g.beginPath(); g.arc(...pt(i), 4.5, 0, 7); g.fill(); g.strokeStyle = css("--surface"); g.lineWidth = 1.5; g.stroke(); }
    g.fillStyle = c; g.beginPath(); g.arc(...a, 5.5, 0, 7); g.fill();
  }

  // ---------- controls ----------
  function controls() {
    const b = (grp, v, t, on) => `<button class="chipbtn" type="button" data-${grp}="${v}" aria-pressed="${on}">${t}</button>`, n = f => M.flag.filter(x => x & f).length.toLocaleString("en-US");
    $("mapBar").innerHTML = `<span class="grp">Layout ${b("l", "clustered", "Clustered", layout === "clustered")}${b("l", "loose", "Loose", layout === "loose")}</span>
      <span class="grp">Color ${b("m", "class", "Drug class", mode === "class")}${b("m", "mood", "Mood", mode === "mood")}${b("m", "hard", "Difficult", mode === "hard")}${b("m", "mystic", "Mystical", mode === "mystic")}</span>
      <span class="grp">${b("x", "lines", "Outlines", lines)}<button class="chipbtn" type="button" data-x="tour">▶ Tour</button><button class="chipbtn" type="button" data-x="drift">▶ Drift</button><button class="chipbtn" type="button" data-x="replay">↺ Replay</button></span>`;
    $("classBar").innerHTML = CLASS_ORDER.map(c => `<button class="chipbtn" type="button" data-c="${c}" aria-pressed="${selC === c}"><i class="dot" style="background:${classVar(c)}"></i> ${c}s</button>`).join("") +
      `<select id="mapDrug" aria-label="Highlight one drug"><option value="">Highlight one drug…</option>${[...DATA.drug_order].sort((a, z) => a.localeCompare(z)).map(d => `<option${d === selD ? " selected" : ""}>${d}</option>`).join("")}</select>`;
    $("mapLegend").innerHTML = mode === "mood" ? `<span>More negative</span><span class="grad" style="background:linear-gradient(90deg,${css("--pos")},${css("--mid")},${css("--neg")})"></span><span>More positive (VADER, against the average report)</span>`
      : `<span>${mode === "hard" ? `Highlighted: ${n(1)} reports Erowid files under Difficult Experiences, Bad Trips or Train Wrecks.` : mode === "mystic" ? `Highlighted: ${n(2)} reports Erowid files under Mystical Experiences.` : "Outlines mark where the densest 75%, 50% and 25% of each class sit. Pockets with under 5% of a class are left out."}</span>`;
  }
  $("mapSec").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return; const q = b.dataset;
    if (q.l) { stop(); if (q.l !== layout || morph) { selC = selD = null; flyTo(HOME); go(q.l); } }
    else if (q.m) { if (!started || morph) { stop(); settleNow(); } mode = q.m; pulse = !calm && (mode === "hard" || mode === "mystic") ? 1 : 0; }
    else if (q.c) { const c = selC === q.c ? null : q.c; stop(); settleNow(); selectClass(c); }
    else if (q.x === "lines") lines = !lines;
    else if (q.x === "tour") return startTour();
    else if (q.x === "drift") return startDrift();
    else if (q.x === "replay") { calm = false; stop(); selC = selD = null; cam = { ...HOME }; fly = null; mode = "class"; edge = labels = 0; edgeAnim = null; cur = cloud.slice(); started = false; return start(); }
    else if (q.x === "next") return step(1);
    else if (q.x === "stop") { stop(); return selectClass(null); }
    else if (q.z) { tour = drift = null; return q.z === "0" ? (stop(), selectClass(null)) : flyTo({ ...cam, k: clamp(cam.k * (q.z === "+" ? 1.6 : 1 / 1.6), 1, 8) }, 350); }
    else return;
    const at = [...document.querySelectorAll("#mapSec .bar button")].indexOf(b); controls(); document.querySelectorAll("#mapSec .bar button")[at]?.focus({ preventScroll: true }); kick();
  });
  $("classBar").addEventListener("change", e => { stop(); settleNow(); selectDrug(e.target.value || null); $("mapDrug").focus({ preventScroll: true }); });
  let drag = null;
  const near = e => {
    const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top; let best = -1, bd = 100;
    for (let i = 0; i < N; i++) { if (!shown(i)) continue; const q = (sx(cur[2 * i]) - mx) ** 2 + (sy(cur[2 * i + 1]) - my) ** 2; if (q < bd) { bd = q; best = i; } }
    return best;
  };
  cv.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, cam: { ...cam }, moved: false }; });
  cv.addEventListener("pointermove", e => {
    if (drag && e.buttons & 1) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.hypot(dx, dy) <= 5) return;
      if (!drag.moved) { drag.moved = true; fly = null; if (tour || drift) { tour = drift = null; $("mapCap").hidden = true; } cv.setPointerCapture(e.pointerId); }
      if (cam.k > 1.01) { cam.x = drag.cam.x - dx / W * 1000 / cam.k; cam.y = drag.cam.y + dy / H * 1000 / cam.k; bound(); hideTip(); kick(); }
      return;
    }
    if (morph) return; const i = near(e), h = i < 0 ? null : cls[i];
    cv.style.cursor = i < 0 ? (cam.k > 1.01 ? "grab" : "default") : "pointer";
    if (i < 0) hideTip(); else showTip(e, `<b>${drugs[i]}</b> <span class="k">(${cls[i]})</span><br>${esc(P[i].title)}<br><span class="k">Mood</span> ${fmt(P[i].v)}${M.flag[i] & 1 ? "<br>Filed as difficult" : ""}${M.flag[i] & 2 ? "<br>Filed as mystical" : ""}`);
    if (h !== hov) { hov = h; kick(); }
  });
  cv.addEventListener("pointerup", e => {
    const d = drag; drag = null; if (!d || d.moved || morph) return; const i = near(e); stop(); hideTip();
    if (i >= 0) { pin = i; caption(`<b>${drugs[i]}</b> <span class="k">${cls[i]}</span><br>${link(i)} <span class="k">(opens on Erowid)</span>`, false); }
    kick();
  });
  cv.addEventListener("pointercancel", () => { drag = null; });
  cv.addEventListener("pointerleave", () => { hideTip(); if (hov !== null) { hov = null; kick(); } });
  cv.addEventListener("wheel", e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); fly = null; tour = drift = null; const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, x = wx(px), y = wy(py); cam.k = clamp(cam.k * Math.exp(-e.deltaY * .004), 1, 8); cam.x += x - wx(px); cam.y += y - wy(py); bound(); kick(); }, { passive: false });
  let lastW = 0; addEventListener("resize", () => { if (cv.clientWidth !== lastW) { lastW = cv.clientWidth; sprites = {}; resize(); kick(); } });
  $("mapStat").innerHTML = `<b>Can you tell the drug from the story?</b> Partly, even with the names hidden. ${pc(M.same_drug_all[0])} of a report's 15 nearest neighbours describe the same drug, against ${pc(M.same_drug_all[1])} by chance, and ${pc(M.same_class_all[0])} the same class, against ${pc(M.same_class_all[1])}. These figures come from the full embeddings, not from the flattened map. Giveaways such as preparation and dosing remain in the text, so this is not all about feeling.`;
  return {
    refresh() { sprites = {}; resize(); lastW = W; controls(); kick(); },
    watch() { new IntersectionObserver((en, o) => { if (en.some(x => x.isIntersecting)) { o.disconnect(); start(); } }, { threshold: .35 }).observe(cv); },
    state: () => ({ layout, mode, selC, selD, edge, labels, k: cam.k, morph: !!morph, tour: tour && tour.i, drift: drift && drift.u })
  };
})();
