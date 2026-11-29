/*
  Interactive widgets for the text-embeddings notes post.
  Each is a <div class="fx" data-fx="..."> in the post:
    cube    : eight hand-scored word vectors (royal, female, young); cosine + one analogy
    counts  : co-occurrence rows from a tiny corpus, raw vs PPMI, with a window slider
    svd     : the patterns SVD finds, keep k of them, and solve analogies in what's left
    search  : rank sentences against a query word with no shared keywords
  Everything is computed in the browser from the corpus below; nothing is precomputed.
*/
(function () {
  "use strict";

  const TAU = Math.PI * 2;

  function palette() {
    const s = getComputedStyle(document.documentElement);
    const v = (n) => s.getPropertyValue(n).trim();
    return { ink: v("--ink"), soft: v("--ink-soft"), line: v("--line"), paper: v("--paper"),
      signal: v("--signal"), teal: v("--teal"), tealSoft: v("--teal-soft") };
  }
  function fit(canvas, cssH) {
    const dpr = window.devicePixelRatio || 1;
    if (cssH) canvas.style.height = cssH + "px";
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }
  const monoFont = (px) => px + "px " + getComputedStyle(document.documentElement).getPropertyValue("--font-mono");
  const fmt = (x, d = 2) => (x < -0.5 * 10 ** -d ? "−" : "") + Math.abs(x).toFixed(d);
  const cos = (a, b) => {
    let d = 0, x = 0, y = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; }
    return x && y ? d / Math.sqrt(x * y) : 0;
  };

  // A row of bars. min = -1 draws a diverging bar around a centre line.
  function bars(el, rows, { min = 0, max = 1, digits = 2 } = {}) {
    el.innerHTML = "";
    rows.forEach((r, i) => {
      const row = document.createElement("div");
      row.className = "em-bar" + (r.top ? " top" : "");
      const span = document.createElement("span");
      const f = (v) => (Math.max(min, Math.min(max, v)) - min) / (max - min);
      const z = f(Math.max(min, 0)), p = f(r.v);
      span.style.left = Math.min(z, p) * 100 + "%";
      span.style.width = Math.abs(p - z) * 100 + "%";
      const t = document.createElement("div");
      t.className = "t" + (min < 0 ? " div" : "");
      t.appendChild(span);
      const w = document.createElement("span"); w.className = "w"; w.textContent = r.w;
      const v = document.createElement("span"); v.className = "v"; v.textContent = fmt(r.v, digits);
      row.append(w, t, v);
      el.appendChild(row);
    });
  }

  // A row of single-select word buttons.
  function chips(el, words, initial, onPick) {
    let cur = initial;
    const btns = words.map((w) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "em-chip"; b.textContent = w;
      b.setAttribute("aria-pressed", String(w === cur));
      b.addEventListener("click", () => {
        cur = w; btns.forEach((x) => x.setAttribute("aria-pressed", String(x.textContent === w))); onPick(w);
      });
      el.appendChild(b);
      return b;
    });
    return () => cur;
  }

  /* ---------- The corpus ---------- */
  // A factorial toy corpus: every sentence names one word and gives it one "role" phrase
  // and one "age" phrase, with gendered pronouns. Every pattern appears equally often.
  const PEOPLE = { king: ["royal", "adult", "m"], queen: ["royal", "adult", "f"], prince: ["royal", "young", "m"], princess: ["royal", "young", "f"],
    man: ["common", "adult", "m"], woman: ["common", "adult", "f"], boy: ["common", "young", "m"], girl: ["common", "young", "f"] };
  const PETS = { dog: ["dog", "adult"], cat: ["cat", "adult"], puppy: ["dog", "young"], kitten: ["cat", "young"] };
  const PH = {
    royal: ["sits on the throne", "wears a golden crown", "lives in the palace", "rules the kingdom", "waves from the castle balcony"],
    common: ["rents a tiny apartment", "rides the city bus", "shops at the market", "walks down the street", "waits at the station"],
    adult: ["commutes to the office", "drives P car", "reads the newspaper", "drinks black coffee", "eats a late dinner"],
    young: ["plays with P toys", "goes to school", "pedals P tricycle", "learns the alphabet", "naps after lunch"],
    dog: ["barks at the mailman", "fetches the stick", "wags its tail", "chews a bone", "digs in the yard"],
    cat: ["chases the mouse", "purrs on the sofa", "licks its paws", "climbs the fence", "hides under the bed"],
    adultPet: ["sleeps by the fire", "is big and slow", "eats from a bowl", "guards the house", "is old and calm"],
    youngPet: ["plays with the yarn", "is small and new", "tumbles in the grass", "naps in the sun", "drinks warm milk"],
  };
  const SENTS = [];
  for (const [w, [role, age, g]] of Object.entries(PEOPLE)) {
    const pron = g === "m" ? "he" : "she", poss = g === "m" ? "his" : "her";
    for (let k = 0; k < 5; k++) {
      const r = PH[role][k], a = PH[age][(k + 2) % 5].replace("P", poss);
      SENTS.push(k % 2 ? `the ${w} ${r} and ${pron} ${a}` : `${pron} is the ${w} and ${pron} ${a} and ${r}`);
    }
  }
  for (const [w, [sp, age]] of Object.entries(PETS)) {
    for (let k = 0; k < 5; k++) {
      const s = PH[sp][k], a = PH[age === "young" ? "youngPet" : "adultPet"][(k + 1) % 5];
      SENTS.push(k % 2 ? `the ${w} ${s} and ${a}` : `the ${w} ${a} and ${s}`);
    }
  }
  const TOKS = SENTS.map((s) => s.split(" "));
  const VOCAB = [...new Set(TOKS.flat())];
  const VIDX = Object.fromEntries(VOCAB.map((w, i) => [w, i]));
  const TARGETS = [...Object.keys(PEOPLE), ...Object.keys(PETS)];

  // Count, for each target word, every word within `win` positions of it (Infinity = same sentence).
  function countRows(win) {
    const R = TARGETS.map(() => new Float64Array(VOCAB.length));
    TOKS.forEach((t) => t.forEach((w, i) => {
      const ti = TARGETS.indexOf(w);
      if (ti < 0) return;
      for (let j = Math.max(0, i - win); j <= Math.min(t.length - 1, i + win); j++) if (j !== i) R[ti][VIDX[t[j]]] += 1;
    }));
    return R;
  }
  // PPMI = max(0, log P(w,c) / (P(w) P(c))), with the usual 0.75 smoothing on P(c).
  function ppmi(R) {
    const V = VOCAB.length;
    let tot = 0;
    const rs = R.map((r) => r.reduce((a, b) => a + b, 0)), c = new Float64Array(V);
    R.forEach((r) => r.forEach((x, j) => { c[j] += x; tot += x; }));
    const cs = Array.from(c, (x) => x ** 0.75), cz = cs.reduce((a, b) => a + b, 0);
    return R.map((r, i) => Float64Array.from(r, (x, j) => x ? Math.max(0, Math.log((x / tot) / ((rs[i] / tot) * (cs[j] / cz)))) : 0));
  }
  // Symmetric eigendecomposition (cyclic Jacobi), plenty for a 12×12 matrix.
  function eig(A) {
    const n = A.length, a = A.map((r) => Float64Array.from(r));
    const v = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
    for (let sweep = 0; sweep < 80; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
      if (off < 1e-20) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-15) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
        for (let k = 0; k < n; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
        for (let k = 0; k < n; k++) { const x = v[k][p], y = v[k][q]; v[k][p] = c * x - s * y; v[k][q] = s * x + c * y; }
      }
    }
    const ev = a.map((r, i) => r[i]), order = ev.map((_, i) => i).sort((x, y) => ev[y] - ev[x]);
    return { vals: order.map((i) => Math.max(0, ev[i])), vecs: order.map((i) => v.map((r) => r[i])) };
  }
  // SVD of the 12 × V PPMI table: M = U Σ Vᵀ. Word arrows = U √Σ, context arrows = V √Σ.
  const SVD = (() => {
    const M = ppmi(countRows(Infinity));
    const G = M.map((a) => M.map((b) => a.reduce((s, x, j) => s + x * b[j], 0)));
    const { vals, vecs } = eig(G);
    const sig = vals.map(Math.sqrt);
    // Flip each pattern so its biggest entry is positive (SVD doesn't care about sign).
    vecs.forEach((u) => {
      let big = 0; u.forEach((x) => { if (Math.abs(x) > Math.abs(big)) big = x; });
      if (big < 0) u.forEach((x, i) => { u[i] = -x; });
    });
    const word = TARGETS.map((_, i) => sig.map((s, d) => vecs[d][i] * Math.sqrt(s)));
    const ctx = VOCAB.map((_, j) => sig.map((s, d) => {
      if (s < 1e-9) return 0;
      let x = 0; for (let i = 0; i < TARGETS.length; i++) x += M[i][j] * vecs[d][i];
      return x / Math.sqrt(s);
    }));
    return { sig, vecs, word, ctx };
  })();
  const trunc = (v, k) => v.slice(0, k);

  /* ---------- Step 1: hand-made dials ---------- */
  function cube(root) {
    const START = { king: [1, -1, -1], queen: [1, 1, -1], prince: [1, -1, 1], princess: [1, 1, 1],
      man: [-1, -1, -1], woman: [-1, 1, -1], boy: [-1, -1, 1], girl: [-1, 1, 1] };
    const WORDS = Object.keys(START);
    const vec = {}; WORDS.forEach((w) => { vec[w] = START[w].slice(); });
    const cv = root.querySelector(".em-cube");
    const ins = [0, 1, 2].map((d) => root.querySelector(`[name="d${d}"]`));
    const outs = [0, 1, 2].map((d) => root.querySelector(`[for="d${d}"]`));
    const barEl = root.querySelector('[data-bars="cube"]');
    const eq = root.querySelector(".fx-eq"), note = root.querySelector(".fx-note");
    let yaw = -0.6, pitch = 0.42;
    const AXES = ["royal", "female", "young"];

    const sync = (w) => ins.forEach((el, d) => { el.value = vec[w][d]; el.defaultValue = String(START[w][d]); });
    const cur = chips(root.querySelector('[data-chips="cube"]'), WORDS, "king", (w) => { sync(w); draw(); });
    ins.forEach((el, d) => el.addEventListener("input", () => { vec[cur()][d] = +el.value; draw(); }));

    function project(p, g) {
      const [x0, y0, z0] = [p[0], p[2], p[1]]; // royal → x, young → up, female → depth
      const x1 = x0 * Math.cos(yaw) + z0 * Math.sin(yaw), z1 = -x0 * Math.sin(yaw) + z0 * Math.cos(yaw);
      const y1 = y0 * Math.cos(pitch) - z1 * Math.sin(pitch), z2 = y0 * Math.sin(pitch) + z1 * Math.cos(pitch);
      const s = Math.min(g.w, g.h) / 4.2;
      return [g.w / 2 + x1 * s, g.h / 2 - y1 * s, z2];
    }

    function draw() {
      const w0 = cur(), v0 = vec[w0];
      outs.forEach((o, d) => { o.textContent = fmt(v0[d]); });
      const c = palette(), g = fit(cv), ctx = g.ctx;
      const ranked = WORDS.filter((w) => w !== w0).map((w) => ({ w, v: cos(v0, vec[w]) })).sort((a, b) => b.v - a.v);
      const near = ranked[0].w;

      // Faint cube edges and the three axes.
      ctx.strokeStyle = c.line; ctx.lineWidth = 1;
      for (let a = 0; a < 3; a++) for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) {
        const p = [0, 0, 0], q = [0, 0, 0];
        p[a] = -1; q[a] = 1; p[(a + 1) % 3] = q[(a + 1) % 3] = s1; p[(a + 2) % 3] = q[(a + 2) % 3] = s2;
        const P = project(p, g), Q = project(q, g);
        ctx.beginPath(); ctx.moveTo(P[0], P[1]); ctx.lineTo(Q[0], Q[1]); ctx.stroke();
      }
      ctx.setLineDash([3, 4]); ctx.strokeStyle = c.soft;
      ctx.font = monoFont(9.5); ctx.fillStyle = c.soft; ctx.textAlign = "center";
      AXES.forEach((name, a) => {
        const p = [0, 0, 0], q = [0, 0, 0]; p[a] = -1.35; q[a] = 1.35;
        const P = project(p, g), Q = project(q, g);
        ctx.beginPath(); ctx.moveTo(P[0], P[1]); ctx.lineTo(Q[0], Q[1]); ctx.stroke();
        ctx.fillText(name, Q[0], Q[1] + (Q[1] > g.h / 2 ? 11 : -4));
      });
      ctx.setLineDash([]);

      const O = project([0, 0, 0], g);
      const arrow = (p, color, width) => {
        const P = project(p, g);
        ctx.strokeStyle = color; ctx.lineWidth = width;
        ctx.beginPath(); ctx.moveTo(O[0], O[1]); ctx.lineTo(P[0], P[1]); ctx.stroke();
        const ang = Math.atan2(P[1] - O[1], P[0] - O[0]), hl = 7;
        ctx.fillStyle = color; ctx.beginPath();
        ctx.moveTo(P[0], P[1]);
        ctx.lineTo(P[0] - hl * Math.cos(ang - 0.4), P[1] - hl * Math.sin(ang - 0.4));
        ctx.lineTo(P[0] - hl * Math.cos(ang + 0.4), P[1] - hl * Math.sin(ang + 0.4));
        ctx.closePath(); ctx.fill();
      };
      // Back-to-front so nearer labels sit on top.
      const pts = WORDS.map((w) => ({ w, P: project(vec[w], g) })).sort((a, b) => a.P[2] - b.P[2]);
      if (Math.hypot(...vec[near]) > 1e-6) arrow(vec[near], c.teal, 2);
      if (Math.hypot(...v0) > 1e-6) arrow(v0, c.signal, 2.6);
      ctx.font = monoFont(10.5);
      pts.forEach(({ w, P }) => {
        const hi = w === w0, nb = w === near;
        ctx.fillStyle = hi ? c.signal : nb ? c.teal : c.soft;
        ctx.beginPath(); ctx.arc(P[0], P[1], hi || nb ? 3.5 : 2.6, 0, TAU); ctx.fill();
        ctx.fillStyle = hi ? c.ink : nb ? c.teal : c.soft;
        // Label on the outside of the point, flipped inward if it would run off the canvas.
        const tw = ctx.measureText(w).width;
        let left = P[0] < O[0];
        if (left && P[0] - 6 - tw < 1) left = false;
        else if (!left && P[0] + 6 + tw > g.w - 1) left = true;
        ctx.textAlign = left ? "right" : "left";
        ctx.fillText(w, P[0] + (left ? -6 : 6), P[1] - 5);
      });

      bars(barEl, ranked.map((r, i) => ({ w: r.w, v: r.v, top: i === 0 })), { min: -1, max: 1 });

      // The analogy, computed from whatever the dials say right now.
      const t = [0, 1, 2].map((d) => vec.king[d] - vec.man[d] + vec.woman[d]);
      const best = WORDS.filter((w) => !["king", "man", "woman"].includes(w)).map((w) => ({ w, v: cos(t, vec[w]) })).sort((a, b) => b.v - a.v)[0];
      eq.textContent = "king − man + woman = (" + t.map((x) => fmt(x)).join(", ") + ")  →  closest: " + best.w + " (cos " + fmt(best.v) + ")";

      const top = ranked[0];
      if (Math.hypot(...v0) < 1e-6) {
        note.textContent = "All three dials at zero: an arrow with no direction, so the angle to anything is undefined. That’s why the scores all read zero.";
      } else if (best.w !== "queen") {
        note.textContent = "You’ve moved the dials far enough that king − man + woman no longer lands on queen. The trick only works if the dials mean the same thing for every word.";
      } else if (top.v > 0.995) {
        note.textContent = w0 + " now points the same way as " + top.w + ". As far as cosine can tell, they’re the same word.";
      } else if (ranked[ranked.length - 1].v < -0.995) {
        note.textContent = w0 + " and " + ranked[ranked.length - 1].w + " disagree on every dial, so their arrows point in opposite directions: cosine −1.";
      } else {
        note.textContent = "Agreeing on two of three dials gives cosine 1/3; one of three, −1/3. Nudge a dial partway and you’ll see in-between values.";
      }
    }

    // Drag (or arrow keys) to turn the cube.
    let drag = null;
    cv.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY, yaw, pitch]; try { cv.setPointerCapture(e.pointerId); } catch (_) { /* nicety */ } });
    cv.addEventListener("pointermove", (e) => {
      if (!drag) return;
      yaw = drag[2] + (e.clientX - drag[0]) * 0.012;
      pitch = Math.max(-1.3, Math.min(1.3, drag[3] + (e.clientY - drag[1]) * 0.012));
      draw();
    });
    const stop = () => { drag = null; };
    cv.addEventListener("pointerup", stop); cv.addEventListener("pointercancel", stop);
    cv.addEventListener("keydown", (e) => {
      const m = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[e.key];
      if (!m) return;
      e.preventDefault(); yaw += m[0]; pitch = Math.max(-1.3, Math.min(1.3, pitch + m[1])); draw();
    });
    root.querySelector('[data-act="reset"]').addEventListener("click", () => {
      WORDS.forEach((w) => { vec[w] = START[w].slice(); }); sync(cur()); draw();
    });
    sync("king");
    return draw;
  }

  /* ---------- Step 2: count the company ---------- */
  function counts(root) {
    const WINS = [1, 2, 3, 4, 6, Infinity];
    const winIn = root.querySelector('[name="win"]'), winOut = root.querySelector('[for="win"]');
    const ctxEl = root.querySelector('[data-bars="ctx"]'), nnEl = root.querySelector('[data-bars="nn"]');
    const note = root.querySelector(".fx-note");
    const modeBtns = [...root.querySelectorAll("[data-mode]")];
    let mode = "raw";
    const cache = {};
    const table = (win, m) => {
      const key = win + m;
      if (!cache[key]) { const R = countRows(win); cache[key] = m === "raw" ? R : ppmi(R); }
      return cache[key];
    };
    const cur = chips(root.querySelector('[data-chips="counts"]'), TARGETS, "king", () => draw());
    modeBtns.forEach((b) => b.addEventListener("click", () => {
      mode = b.dataset.mode; modeBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw();
    }));
    winIn.addEventListener("input", () => draw());

    function draw() {
      const win = WINS[+winIn.value - 1], w0 = cur(), i0 = TARGETS.indexOf(w0);
      winOut.textContent = win === Infinity ? "sentence" : "±" + win;
      const T = table(win, mode), row = T[i0];
      const top = VOCAB.map((w, j) => ({ w, v: row[j] })).filter((r) => r.v > 0).sort((a, b) => b.v - a.v).slice(0, 8);
      const mx = top.length ? top[0].v : 1;
      bars(ctxEl, top, { max: mx, digits: mode === "raw" ? 0 : 2 });
      const nn = TARGETS.filter((w) => w !== w0).map((w) => ({ w, v: cos(row, T[TARGETS.indexOf(w)]) })).sort((a, b) => b.v - a.v);
      nn.forEach((r, i) => { r.top = i === 0; });
      bars(nnEl, nn.slice(0, 8));

      const nonzero = row.filter((x) => x > 0).length;
      const stop = ["the", "and", "is", "he", "she", "a"];
      if (win !== Infinity && win <= 2) {
        note.textContent = "Window ±" + win + ": " + w0 + " only gets credit for " + nonzero + " different words. Most of each sentence is out of reach, so the rows are thin and noisy.";
      } else if (mode === "raw") {
        const junk = top.slice(0, 4).filter((r) => stop.includes(r.w)).map((r) => r.w);
        note.textContent = (junk.length ? "Look at the top of the list: " + junk.join(", ") + ". " : "") +
          "The most common words win on raw counts, so " + w0 + "’s closest match is " + nn[0].w + " at " + fmt(nn[0].v) +
          ", and even " + nn[nn.length - 1].w + ", the worst match, scores " + fmt(nn[nn.length - 1].v) + ". Try Surprise.";
      } else {
        note.textContent = "Scored by surprise, the filler words fall to about zero and the telling ones rise: " +
          top.slice(0, 3).map((r) => r.w).join(", ") + ". Now " + w0 + "’s closest word is " + nn[0].w + ", and the gap to the bottom of the list is real.";
      }
    }
    return draw;
  }

  /* ---------- Step 3: keep k patterns ---------- */
  const SHOW = 8; // patterns with real strength; the rest are ~0
  function svd(root) {
    const cv = root.querySelector(".em-strips");
    const kIn = root.querySelector('[name="k"]'), kOut = root.querySelector('[for="k"]');
    const sel = ["a", "b", "c"].map((n) => root.querySelector(`[name="${n}"]`));
    const barEl = root.querySelector('[data-bars="ana"]');
    const eq = root.querySelector(".fx-eq"), note = root.querySelector(".fx-note");
    const init = ["man", "king", "woman"];
    // "patterns" mode (step 3) highlights one picked word; the default mode (step 4) solves an analogy.
    const solo = root.dataset.mode === "patterns";
    const pick = solo ? chips(root.querySelector('[data-chips="svd"]'), TARGETS, "king", () => draw()) : null;
    if (!solo) sel.forEach((s, i) => {
      TARGETS.forEach((w) => { const o = document.createElement("option"); o.value = o.textContent = w; s.appendChild(o); });
      s.value = init[i];
      s.addEventListener("change", () => draw());
    });
    kIn.addEventListener("input", () => draw());

    // Name each end of a pattern by the words sitting out there.
    function ends(u) {
      const m = Math.max(...u.map(Math.abs));
      const side = (sgn) => TARGETS.filter((_, i) => sgn * u[i] > 0.6 * m).sort((a, b) => sgn * (u[TARGETS.indexOf(b)] - u[TARGETS.indexOf(a)]));
      const name = (ws) => {
        const key = ws.slice().sort().join(" ");
        const g = GROUPS.find(([, set]) => set.slice().sort().join(" ") === key);
        return g ? g[0] : ws.join(" ");
      };
      return [name(side(-1)), name(side(1))];
    }
    const GROUPS = [
      ["people", Object.keys(PEOPLE)], ["pets", Object.keys(PETS)],
      ["royals", ["king", "queen", "prince", "princess"]], ["commoners", ["man", "woman", "boy", "girl"]],
      ["grown-ups", ["king", "queen", "man", "woman"]], ["kids", ["prince", "princess", "boy", "girl"]],
      ["males", ["king", "prince", "man", "boy"]], ["females", ["queen", "princess", "woman", "girl"]],
      ["dogs", ["dog", "puppy"]], ["cats", ["cat", "kitten"]], ["young pets", ["puppy", "kitten"]], ["grown pets", ["dog", "cat"]],
    ];

    function draw() {
      const k = +kIn.value;
      kOut.textContent = k;
      const W = (w) => trunc(SVD.word[TARGETS.indexOf(w)], k);
      const [a, b, c] = solo ? [pick(), pick(), pick()] : sel.map((s) => s.value);
      const t = solo ? W(a) : W(b).map((x, d) => x - W(a)[d] + W(c)[d]);
      const ranked = TARGETS.filter((w) => ![a, b, c].includes(w)).map((w) => ({ w, v: cos(t, W(w)) })).sort((x, y) => y.v - x.v);
      ranked.forEach((r, i) => { r.top = i === 0; });
      const ans = ranked[0].w;

      // Strips.
      // Each strip: a gutter with its number and strength, the number line, analogy words stacked
      // above it, and the names of whatever sits at either end below it.
      const pal = palette(), rowH = 70, gut = 40, g = fit(cv, SHOW * rowH), ctx = g.ctx, pad = 8;
      const x0 = gut + pad, x1 = g.w - pad, mid = (x0 + x1) / 2;
      const hl = solo ? { [a]: pal.signal } : { [a]: pal.soft, [b]: pal.soft, [c]: pal.soft, [ans]: pal.signal };
      for (let d = 0; d < SHOW; d++) {
        const u = SVD.vecs[d], m = Math.max(...u.map(Math.abs)) || 1;
        const y = d * rowH + 46, on = d < k;
        ctx.globalAlpha = on ? 1 : 0.28;
        ctx.textAlign = "left";
        ctx.font = monoFont(11); ctx.fillStyle = on ? pal.signal : pal.soft;
        ctx.fillText("#" + (d + 1), 0, y + 1);
        ctx.font = monoFont(9); ctx.fillStyle = pal.soft;
        ctx.fillText(SVD.sig[d].toFixed(1), 0, y + 13);
        let [lo, hi] = ends(u);
        ctx.font = monoFont(9.5);
        // On a narrow screen, long end lists get cut to their first two words.
        const room = x1 - x0 - 12, wd = (s) => ctx.measureText("← " + s).width;
        const short = (s) => s.split(" ").length > 2 ? s.split(" ").slice(0, 2).join(" ") + "…" : s;
        if (wd(lo) + wd(hi) > room) { lo = short(lo); hi = short(hi); }
        ctx.textAlign = "left"; ctx.fillText(lo ? "← " + lo : "", x0, y + 17);
        ctx.textAlign = "right"; ctx.fillText(hi ? hi + " →" : "", x1, y + 17);
        ctx.strokeStyle = pal.line; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(mid, y - 4); ctx.lineTo(mid, y + 4); ctx.stroke();
        const X = (v) => mid + (v / m) * ((x1 - x0) / 2 - 5);
        TARGETS.forEach((w, i) => {
          if (w in hl) return;
          ctx.fillStyle = pal.tealSoft; ctx.beginPath(); ctx.arc(X(u[i]), y, 3, 0, TAU); ctx.fill();
        });
        // Labeled analogy words, stacked upward when they'd collide.
        ctx.font = monoFont(9.5);
        const placed = [];
        (solo ? [a] : [a, b, c, ans]).filter((w, i, arr) => arr.indexOf(w) === i).forEach((w) => {
          const x = X(u[TARGETS.indexOf(w)]), tw = ctx.measureText(w).width;
          const lx = Math.max(x0 + tw / 2, Math.min(x1 - tw / 2, x));
          let lvl = 0;
          while (placed.some((p) => p.lvl === lvl && Math.abs(p.x - lx) < (p.tw + tw) / 2 + 5)) lvl++;
          placed.push({ x: lx, tw, lvl });
          const star = solo || w === ans;
          ctx.fillStyle = hl[w]; ctx.beginPath(); ctx.arc(x, y, star ? 4.2 : 3.4, 0, TAU); ctx.fill();
          ctx.textAlign = "center";
          ctx.fillStyle = star ? pal.signal : pal.ink;
          ctx.fillText(w, lx, y - 8 - lvl * 10.5);
        });
      }
      ctx.globalAlpha = 1;

      bars(barEl, ranked.slice(0, 4));
      if (solo) {
        const tied = ranked.filter((r) => r.v > 0.995).map((r) => r.w);
        eq.textContent = "closest to " + a + " with " + k + " of " + SHOW + " patterns: " + ranked[0].w + " (cos " + fmt(ranked[0].v) + ")";
        note.textContent = tied.length
          ? "With " + k + (k === 1 ? " pattern" : " patterns") + ", " + a + " is indistinguishable from " + tied.join(", ") + ". Keep more and watch them peel apart."
          : k < 7 ? "Now " + a + " has a closest word, but the faded strips still hold distinctions it can’t see."
          : "Every strong pattern is in. " + a + "’s nearest word is " + ranked[0].w + ", and the rest trail off by how many patterns they share.";
        return;
      }
      eq.textContent = b + " − " + a + " + " + c + "  →  " + ans + " (cos " + fmt(ranked[0].v) + ")" + "   ·   using " + k + " of " + SHOW + " patterns";

      const tie = ranked[0].v - ranked[1].v < 0.01;
      if (tie) {
        note.textContent = "A tie: " + ranked.filter((r) => ranked[0].v - r.v < 0.01).map((r) => r.w).join(", ") +
          ". With only " + k + (k === 1 ? " pattern" : " patterns") + " these words are indistinguishable. The pattern that would separate them hasn’t been kept yet.";
      } else if (k < 7) {
        note.textContent = "Answer: " + ans + ", ahead of " + ranked[1].w + " by " + fmt(ranked[0].v - ranked[1].v) +
          ". The faded strips are patterns this answer isn’t allowed to use yet. Check whether it needs them.";
      } else if (k === 7) {
        note.textContent = "Answer: " + ans + ", ahead of " + ranked[1].w + " by " + fmt(ranked[0].v - ranked[1].v) +
          ". That’s every strong pattern. #8 is a small leftover (the kids’ phrases happen to say his/her more often), and adding it barely moves anything.";
      } else {
        note.textContent = "Answer: " + ans + ", ahead of " + ranked[1].w + " by " + fmt(ranked[0].v - ranked[1].v) + ", using everything SVD found.";
      }
    }
    return draw;
  }

  /* ---------- Step 4: search without keywords ---------- */
  function search(root) {
    const DOCS = [
      ["he rules the kingdom and reads the newspaper", "king"], ["she wears a golden crown and drinks black coffee", "queen"],
      ["he lives in the palace and learns the alphabet", "prince"], ["she waves from the castle balcony and naps after lunch", "princess"],
      ["he rides the city bus and commutes to the office", "man"], ["she shops at the market and eats a late dinner", "woman"],
      ["he walks down the street and goes to school", "boy"], ["she waits at the station with her toys", "girl"],
      ["it barks at the mailman and guards the house", "dog"], ["it purrs on the sofa and sleeps by the fire", "cat"],
      ["it chews a bone and tumbles in the grass", "puppy"], ["it chases the mouse and drinks warm milk", "kitten"],
    ];
    const kIn = root.querySelector('[name="k"]'), kOut = root.querySelector('[for="k"]');
    const kw = root.querySelector(".em-kw"), list = root.querySelector(".em-results"), note = root.querySelector(".fx-note");
    const cur = chips(root.querySelector('[data-chips="search"]'), TARGETS, "queen", () => draw());
    kIn.addEventListener("input", () => draw());
    // A sentence's arrow = the average direction of its words' context arrows (unknown words like "it" are skipped).
    const docVec = (d, k) => {
      const v = new Array(k).fill(0);
      d.split(" ").forEach((w) => {
        if (!(w in VIDX)) return;
        const u = trunc(SVD.ctx[VIDX[w]], k), n = Math.hypot(...u);
        if (n > 1e-12) u.forEach((x, i) => { v[i] += x / n; });
      });
      return v;
    };

    function draw() {
      const k = +kIn.value, q = cur();
      kOut.textContent = k;
      const hits = DOCS.filter(([d]) => d.split(" ").includes(q)).length;
      kw.innerHTML = "keyword search for “<b></b>”: " + hits + " of " + DOCS.length + " sentences match";
      kw.querySelector("b").textContent = q;
      const qv = trunc(SVD.word[TARGETS.indexOf(q)], k);
      const ranked = DOCS.map(([d, who]) => ({ d, who, v: cos(qv, docVec(d, k)) })).sort((a, b) => b.v - a.v);
      list.innerHTML = "";
      ranked.slice(0, 5).forEach((r, i) => {
        const row = document.createElement("div");
        row.className = "em-res" + (i === 0 ? " top" : "");
        const s = document.createElement("span"); s.className = "s"; s.textContent = fmt(r.v);
        const t = document.createElement("span"); t.className = "q"; t.textContent = r.d;
        const bar = document.createElement("i"); bar.style.width = Math.max(0, r.v) * 100 + "%"; t.appendChild(bar);
        const tag = document.createElement("span"); tag.className = "ans"; tag.textContent = "describes " + r.who; t.appendChild(tag);
        row.append(s, t);
        list.appendChild(row);
      });
      const rank = ranked.findIndex((r) => r.who === q) + 1;
      if (rank === 1 && ranked[0].v - ranked[1].v > 0.02) {
        note.textContent = "Top hit is the sentence about " + q + ", and it never says “" + q + "”. It matched on the company its words keep.";
      } else if (rank === 1) {
        note.textContent = "The " + q + " sentence is on top, but only just. With " + k + " patterns it’s nearly tied with " + ranked[1].who + "’s.";
      } else {
        note.textContent = "With " + k + (k === 1 ? " pattern" : " patterns") + ", the " + q + " sentence comes in #" + rank +
          ". The vectors know the neighborhood but not the house. Keep more patterns.";
      }
    }
    return draw;
  }

  // Every slider: double-tap (or double-click) resets it to its starting value,
  // and while dragging, fine-grained sliders snap to that value when close.
  function homeable(input) {
    const min = +input.min, max = +input.max, step = +input.step || 1;
    const fine = (max - min) / step >= 100;
    const snap = 0.03 * (max - min);
    let dragging = false, lastDown = -Infinity, resetOnUp = false;
    const set = (v) => { input.value = v; input.dispatchEvent(new Event("input", { bubbles: true })); };
    input.addEventListener("pointerdown", (e) => {
      dragging = true;
      resetOnUp = e.timeStamp - lastDown < 350;
      lastDown = e.timeStamp;
    });
    const up = () => {
      if (!dragging) return;
      dragging = false;
      if (resetOnUp) setTimeout(() => set(+input.defaultValue), 0);
      resetOnUp = false;
    };
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    input.addEventListener("input", (e) => {
      const home = +input.defaultValue;
      if (!dragging || !fine || !e.isTrusted) return;
      if (+input.value !== home && Math.abs(+input.value - home) < snap) set(home);
    });
  }

  // The corpus, for anyone who wants to read it.
  const ol = document.querySelector(".em-corpus ol");
  if (ol) SENTS.forEach((s) => { const li = document.createElement("li"); li.textContent = s; ol.appendChild(li); });
  const cn = document.querySelector(".em-corpus-n");
  if (cn) cn.textContent = "(" + SENTS.length + " sentences, " + VOCAB.length + " distinct words)";

  const kinds = { cube, counts, svd, search };
  const redraws = [];
  document.querySelectorAll(".fx[data-fx]").forEach((el) => {
    const make = kinds[el.dataset.fx];
    if (make) { const r = make(el); redraws.push(r); r(); }
    el.querySelectorAll('input[type="range"]').forEach(homeable);
  });
  let pending = 0;
  const all = () => { cancelAnimationFrame(pending); pending = requestAnimationFrame(() => redraws.forEach((r) => r())); };
  window.addEventListener("resize", all);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", all);
})();
