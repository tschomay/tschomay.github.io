/*
  Interactive widgets for the language-model notes post.
  Each is a <div class="fx" data-fx="..."> in the post:
    bpe     : learn byte-pair-encoding merges from the corpus, then tokenize whatever you type
    next    : count which word follows the last n words; tap a guess to append it
    write   : the same counts on repeat, with temperature, plus a 100-sentence tally
    attend  : one hand-built attention head that finds the subject however far back it is
  Same sixty-sentence corpus as the embeddings post (assets/js/embeddings.js).
  Everything is computed in the browser; nothing is precomputed.
*/
(function () {
  "use strict";

  /* ---------- The corpus (identical to embeddings.js) ---------- */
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
  const SENT_SET = new Set(SENTS);
  const END = ".";

  /* ---------- Small helpers ---------- */
  const fmt = (x, d = 2) => (x < -0.5 * 10 ** -d ? "−" : "") + Math.abs(x).toFixed(d);
  const pct = (x) => Math.round(x * 100) + "%";
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  // A row of bars, as in embeddings.js. Rows with onPick become buttons.
  function bars(host, rows, { min = 0, max = 1, digits = 2, show = (v) => fmt(v, digits) } = {}) {
    host.innerHTML = "";
    rows.forEach((r) => {
      const row = el(r.onPick ? "button" : "div", "em-bar" + (r.top ? " top" : "") + (r.onPick ? " lm-pick" : ""));
      if (r.onPick) { row.type = "button"; row.addEventListener("click", r.onPick); }
      const f = (v) => (Math.max(min, Math.min(max, v)) - min) / (max - min);
      const z = f(Math.max(min, 0)), p = f(r.v);
      const span = el("span");
      span.style.left = Math.min(z, p) * 100 + "%";
      span.style.width = Math.abs(p - z) * 100 + "%";
      const t = el("div", "t" + (min < 0 ? " div" : "")); t.appendChild(span);
      row.append(el("span", "w", r.w), t, el("span", "v", show(r.v)));
      host.appendChild(row);
    });
  }
  function chips(host, words, initial, onPick) {
    let cur = initial;
    const btns = words.map((w) => {
      const b = el("button", "em-chip", w);
      b.type = "button";
      b.setAttribute("aria-pressed", String(w === cur));
      b.addEventListener("click", () => { cur = w; btns.forEach((x) => x.setAttribute("aria-pressed", String(x.textContent === w))); onPick(w); });
      host.appendChild(b);
      return b;
    });
    return () => cur;
  }

  /* ---------- Byte-pair encoding ---------- */
  // Learn merges from the corpus: repeatedly glue together the most common adjacent pair
  // of pieces, counting across every word (weighted by how often the word appears).
  // Ties go to whichever pair was seen first, so the merge list is the same on every load.
  const BPE = (() => {
    const freq = new Map();
    SENTS.forEach((s) => s.split(" ").forEach((w) => freq.set(w, (freq.get(w) || 0) + 1)));
    const words = [...freq].map(([w, c]) => ({ t: [...w], c }));
    const merges = [];
    const corpusSize = [words.reduce((a, w) => a + w.t.length * w.c, 0)];
    for (;;) {
      const pc = new Map();
      words.forEach(({ t, c }) => { for (let i = 0; i < t.length - 1; i++) { const k = t[i] + "\u0001" + t[i + 1]; pc.set(k, (pc.get(k) || 0) + c); } });
      if (!pc.size) break;
      let best = null, bc = 0;
      for (const [k, v] of pc) if (v > bc) { bc = v; best = k; }
      const [a, b] = best.split("\u0001");
      merges.push({ a, b, n: bc });
      words.forEach((w) => { w.t = mergeOnce(w.t, a, b); });
      corpusSize.push(words.reduce((s, w) => s + w.t.length * w.c, 0));
    }
    return { merges, corpusSize, letters: new Set(SENTS.join("").replace(/ /g, "")).size };
  })();
  function mergeOnce(t, a, b) {
    const o = [];
    for (let i = 0; i < t.length; i++) {
      if (i < t.length - 1 && t[i] === a && t[i + 1] === b) { o.push(a + b); i++; } else o.push(t[i]);
    }
    return o;
  }
  function tokenize(text, k) {
    return text.split(/\s+/).filter(Boolean).map((w) => {
      let t = [...w];
      for (let i = 0; i < k; i++) t = mergeOnce(t, BPE.merges[i].a, BPE.merges[i].b);
      return t;
    });
  }

  /* ---------- Step 1: tokens ---------- */
  function bpe(root) {
    const input = root.querySelector('[name="text"]');
    const k = root.querySelector('[name="k"]'), kOut = root.querySelector('[for="k"]');
    k.max = String(BPE.merges.length);
    const out = root.querySelector(".lm-toks"), score = root.querySelector(".fx-score");
    const eq = root.querySelector(".fx-eq"), note = root.querySelector(".fx-note");
    input.addEventListener("input", draw);
    k.addEventListener("input", draw);
    root.querySelectorAll("[data-try]").forEach((b) => b.addEventListener("click", () => { input.value = b.dataset.try; draw(); }));

    function draw() {
      const n = +k.value;
      kOut.textContent = n;
      const words = tokenize(input.value, n);
      out.innerHTML = "";
      let count = 0, chars = 0;
      words.forEach((pieces) => {
        const wd = el("span", "lm-word");
        pieces.forEach((p) => { wd.appendChild(el("span", "lm-tok" + (count % 2 ? " alt" : ""), p)); count++; chars += [...p].length; });
        out.appendChild(wd);
      });
      score.textContent = `${count} token${count === 1 ? "" : "s"} for ${chars} letters`;
      const cs = BPE.corpusSize;
      eq.textContent = `vocabulary: ${BPE.letters} letters + ${n} merges · whole corpus: ${cs[n].toLocaleString()} tokens (was ${cs[0].toLocaleString()})`;
      if (n === 0) note.textContent = "No merges yet: every letter is its own token.";
      else {
        const m = BPE.merges[n - 1];
        note.textContent = `Merge #${n}: “${m.a}” + “${m.b}” → “${m.a + m.b}”, the most common pair left (${m.n} times in the corpus).`;
      }
    }
    return draw;
  }

  /* ---------- Counting the next word ---------- */
  // n-gram counts: for every run of n words (padded with sentence starts), what came next.
  const TOKS = SENTS.map((s) => [...s.split(" "), END]);
  const START = "<s>";
  const NGRAM = new Map();
  function model(n) {
    if (NGRAM.has(n)) return NGRAM.get(n);
    const m = new Map();
    TOKS.forEach((t) => {
      const p = [...Array(n).fill(START), ...t];
      for (let i = n; i < p.length; i++) {
        const key = p.slice(i - n, i).join(" ");
        if (!m.has(key)) m.set(key, new Map());
        const d = m.get(key);
        d.set(p[i], (d.get(p[i]) || 0) + 1);
      }
    });
    NGRAM.set(n, m);
    return m;
  }
  // Next-word probabilities after `hist`, looking back n words. temp 0 = always the top word.
  function nextDist(hist, n, temp = 1) {
    const p = [...Array(n).fill(START), ...hist];
    const d = model(n).get(p.slice(p.length - n).join(" "));
    if (!d) return null;
    const e = [...d], tot = e.reduce((a, [, c]) => a + c, 0);
    if (temp === 0) {
      const mx = Math.max(...e.map((x) => x[1]));
      const top = e.find((x) => x[1] === mx)[0];
      return e.map(([w]) => ({ w, p: w === top ? 1 : 0 }));
    }
    const ws = e.map(([w, c]) => ({ w, p: Math.pow(c / tot, 1 / temp) }));
    const z = ws.reduce((a, x) => a + x.p, 0);
    ws.forEach((x) => { x.p /= z; });
    return ws;
  }
  function sample(d) {
    let r = Math.random();
    for (const x of d) if ((r -= x.p) < 0) return x.w;
    return d[d.length - 1].w;
  }
  const FEM = new Set(["queen", "princess", "woman", "girl"]), MASC = new Set(["king", "prince", "man", "boy"]);
  // A mix-up: the first person named is one gender and a later pronoun is the other.
  function mixup(h) {
    const g = h.find((w) => FEM.has(w) || MASC.has(w));
    if (!g) return false;
    const bad = FEM.has(g) ? ["he", "his"] : ["she", "her"];
    return h.some((w) => bad.includes(w));
  }
  const MAXLEN = 30;
  function write(n, temp) {
    const h = [];
    while (h.length < MAXLEN) {
      const d = nextDist(h, n, temp);
      if (!d) return { h, stuck: true };
      const w = temp === 0 ? d.find((x) => x.p === 1).w : sample(d);
      if (w === END) return { h, done: true };
      h.push(w);
    }
    return { h, long: true };
  }
  function verdict(r) {
    if (r.long) return { tag: "never stopped", cls: "bad" };
    if (mixup(r.h)) return { tag: "he/she mix-up", cls: "bad" };
    if (SENT_SET.has(r.h.join(" "))) return { tag: "copied", cls: "copy" };
    return { tag: "new", cls: "new" };
  }

  /* ---------- Step 2: guess the next word ---------- */
  function next(root) {
    const PROMPT = "the queen wears a golden crown and".split(" ");
    let hist = PROMPT.slice();
    const n = root.querySelector('[name="n"]'), nOut = root.querySelector('[for="n"]');
    const text = root.querySelector(".lm-prompt"), barEl = root.querySelector('[data-bars="next"]');
    const note = root.querySelector(".fx-note");
    n.addEventListener("input", draw);
    root.querySelector('[data-act="undo"]').addEventListener("click", () => { if (hist.length) hist.pop(); draw(); });
    root.querySelector('[data-act="reset"]').addEventListener("click", () => { hist = PROMPT.slice(); draw(); });
    root.querySelector('[data-act="clear"]').addEventListener("click", () => { hist = []; draw(); });

    function draw() {
      const k = +n.value;
      nOut.textContent = k + (k === 1 ? " word" : " words");
      text.innerHTML = "";
      const ended = hist[hist.length - 1] === END;
      if (!hist.length) text.appendChild(el("span", "lm-dim", "(start of a sentence)"));
      hist.forEach((w, i) => {
        const inView = !ended && i >= hist.length - k;
        text.appendChild(el("span", inView ? "lm-in" : "", w === END ? "." : w));
        text.append(" ");
      });
      if (!ended) text.appendChild(el("span", "lm-blank", "___"));
      if (ended) { barEl.innerHTML = ""; note.textContent = "The model chose to end the sentence. Undo, or start over."; return; }
      const d = nextDist(hist, k);
      if (!d) { barEl.innerHTML = ""; note.textContent = `Those last ${k} words never appear in a row in the corpus, so counting has nothing to go on.`; return; }
      const rows = d.slice().sort((a, b) => b.p - a.p);
      const shown = rows.slice(0, 8), rest = rows.length - shown.length;
      bars(barEl, shown.map((x, i) => ({ w: x.w === END ? "(end)" : x.w, v: x.p, top: i === 0 || x.p === rows[0].p,
        onPick: () => { hist.push(x.w); draw(); } })), { show: pct });
      const tie = rows.filter((x) => x.p === rows[0].p).length;
      note.textContent = (rest > 0 ? `Plus ${rest} more, each less likely. ` : "") +
        (rows.length === 1 ? "Only one word has ever come next. That’s not predicting, that’s quoting."
          : tie > 1 ? `A ${tie}-way tie at the top.` : "");
    }
    return draw;
  }

  /* ---------- Step 3: roll the dice and repeat ---------- */
  function writer(root) {
    const n = root.querySelector('[name="n"]'), nOut = root.querySelector('[for="n"]');
    const t = root.querySelector('[name="temp"]'), tOut = root.querySelector('[for="temp"]');
    const list = root.querySelector(".lm-out"), score = root.querySelector(".fx-score");
    const note = root.querySelector(".fx-note");
    const outs = [];
    const settings = () => ({ k: +n.value, temp: +t.value });
    const label = () => { const { k, temp } = settings(); nOut.textContent = k + (k === 1 ? " word" : " words"); tOut.textContent = temp.toFixed(1); };
    n.addEventListener("input", () => { label(); score.textContent = ""; });
    t.addEventListener("input", () => { label(); score.textContent = ""; });
    root.querySelector('[data-act="one"]').addEventListener("click", () => {
      const { k, temp } = settings();
      outs.unshift({ r: write(k, temp), k, temp });
      if (outs.length > 6) outs.pop();
      draw();
    });
    root.querySelector('[data-act="many"]').addEventListener("click", () => {
      const { k, temp } = settings(), N = 100, tally = { copied: 0, new: 0, "he/she mix-up": 0, "never stopped": 0 };
      for (let i = 0; i < N; i++) tally[verdict(write(k, temp)).tag]++;
      score.textContent = `100 sentences: ${tally.new} new · ${tally.copied} copied · ${tally["he/she mix-up"]} mix-ups` +
        (tally["never stopped"] ? ` · ${tally["never stopped"]} never stopped` : "");
    });

    function draw() {
      label();
      list.innerHTML = "";
      outs.forEach(({ r, k, temp }, i) => {
        const v = verdict(r);
        const li = el("li", i === 0 ? "top" : "");
        li.appendChild(el("span", "q", r.h.join(" ") + (r.long ? " …" : "")));
        li.appendChild(el("span", "lm-tag " + v.cls, v.tag));
        li.appendChild(el("span", "lm-set", `${k} back · temp ${temp.toFixed(1)}`));
        list.appendChild(li);
      });
      if (!outs.length) note.textContent = "Press Write. Each sentence is one word at a time, each word rolled from next-word probabilities like the ones in step 2.";
      else note.textContent = "";
    }
    return draw;
  }

  /* ---------- Step 4: one attention head ---------- */
  // Hand-made arrows: [person, royal, female, young], the dials from step 1 of the embeddings
  // post plus a "person" dial. Every other word gets a zero arrow. One head, one arrow per word
  // doing all three jobs (query, key, value), to keep it to one picture.
  const DIALS = ["person", "royal", "female", "young"];
  const ARROW = {};
  for (const [w, [role, age, g]] of Object.entries(PEOPLE)) ARROW[w] = [1, role === "royal" ? 1 : -1, g === "f" ? 1 : -1, age === "young" ? 1 : -1];
  const arrowOf = (w) => ARROW[w] || [0, 0, 0, 0];
  const QUERY = [1, 0, 0, 0];               // the blank is looking for a person
  const OUT = { she: [0, 0, 1, 0], he: [0, 0, -1, 0] }; // read-out arrows for the two guesses
  const READ = 3;                            // read-out scale: how hard the score pushes the guess
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const ROLE_PHRASES = [...PH.royal, ...PH.common];
  const MORE = ["reads the newspaper", "drinks black coffee", "eats a late dinner", "goes to school", "learns the alphabet"];

  function attend(root) {
    const focus = root.querySelector('[name="focus"]'), fOut = root.querySelector('[for="focus"]');
    const sel = root.querySelector('select[name="phrase"]');
    ROLE_PHRASES.forEach((p) => { const o = el("option", null, p); o.value = p; sel.appendChild(o); });
    sel.value = "wears a golden crown";
    let extra = 0;
    const who = chips(root.querySelector('[data-chips="who"]'), Object.keys(PEOPLE), "queen", draw);
    const sentEl = root.querySelector(".lm-attn"), knows = root.querySelector('[data-bars="knows"]');
    const guess = root.querySelector('[data-bars="guess"]'), cmp = root.querySelector(".lm-cmp");
    const eq = root.querySelector(".fx-eq"), note = root.querySelector(".fx-note");
    const addBtn = root.querySelector('[data-act="add"]'), dropBtn = root.querySelector('[data-act="drop"]');
    focus.addEventListener("input", draw);
    sel.addEventListener("change", draw);
    addBtn.addEventListener("click", () => { extra = Math.min(MORE.length, extra + 1); draw(); });
    dropBtn.addEventListener("click", () => { extra = Math.max(0, extra - 1); draw(); });

    function draw() {
      const s = +focus.value;
      fOut.textContent = s.toFixed(1);
      addBtn.disabled = extra >= MORE.length; dropBtn.disabled = extra === 0;
      const subj = who();
      const words = ["the", subj, ...sel.value.split(" ")];
      for (let i = 0; i < extra; i++) words.push("and", ...MORE[i].split(" "));
      words.push("and");

      // score = query · key, weight = softmax(focus × score), what it knows = Σ weight × value
      const scores = words.map((w) => dot(QUERY, arrowOf(w)));
      const ex = scores.map((x) => Math.exp(s * x)), z = ex.reduce((a, b) => a + b, 0);
      const wts = ex.map((x) => x / z);
      const mix = DIALS.map((_, d) => words.reduce((a, w, i) => a + wts[i] * arrowOf(w)[d], 0));
      const logit = { she: READ * dot(mix, OUT.she), he: READ * dot(mix, OUT.he) };
      const ez = Math.exp(logit.she) + Math.exp(logit.he);
      const pShe = Math.exp(logit.she) / ez, pHe = 1 - pShe;

      sentEl.innerHTML = "";
      const mx = Math.max(...wts);
      words.forEach((w, i) => {
        const sp = el("span", "lm-aw" + (wts[i] === mx && mx > 1 / words.length + 1e-9 ? " hi" : ""), w);
        sp.style.setProperty("--a", (wts[i] / mx).toFixed(3));
        sp.title = "weight " + pct(wts[i]);
        sentEl.append(sp, " ");
      });
      sentEl.appendChild(el("span", "lm-blank", "___"));

      bars(knows, DIALS.map((d, i) => ({ w: d, v: mix[i] })), { min: -1, max: 1 });
      bars(guess, [{ w: "she", v: pShe, top: pShe >= pHe }, { w: "he", v: pHe, top: pHe > pShe }], { show: pct });

      const iSubj = words.indexOf(subj);
      eq.textContent = `${words.length} words · weight on “${subj}” = ${pct(wts[iSubj])} · everything else shares ${pct(1 - wts[iSubj])}`;

      // What counting would say, looking back just far enough to see the subject.
      const back = words.length - iSubj;
      const d = nextDist(words, back);
      const ctx = words.slice(-back).join(" ");
      if (!d) cmp.textContent = `Counting, looking back ${back} words: “${ctx}” never appears in the corpus, so it has no guess.`;
      else {
        const top = d.filter((x) => x.w === "she" || x.w === "he").sort((a, b) => b.p - a.p);
        cmp.textContent = `Counting, looking back ${back} words: “${ctx}” is in the corpus, and next comes ` +
          top.map((x) => `${x.w} ${pct(x.p)}`).join(", ") + ".";
      }
      const right = (FEM.has(subj) ? pShe : pHe);
      note.textContent = s === 0 ? "Focus 0: every word gets the same weight, so the subject’s arrow is watered down by everything else."
        : right > 0.9 ? "Confident, and right."
          : right > 0.6 ? "Leaning the right way, but the subject is being drowned out. Turn up the focus."
            : "";
    }
    return draw;
  }

  /* ---------- Sliders: double-tap to reset (same behavior as the other posts) ---------- */
  function homeable(input) {
    let dragging = false, lastDown = -Infinity, resetOnUp = false;
    const set = (v) => { input.value = v; input.dispatchEvent(new Event("input", { bubbles: true })); };
    input.addEventListener("pointerdown", (e) => { dragging = true; resetOnUp = e.timeStamp - lastDown < 350; lastDown = e.timeStamp; });
    const up = () => { if (!dragging) return; dragging = false; if (resetOnUp) setTimeout(() => set(+input.defaultValue), 0); resetOnUp = false; };
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  // The corpus, for anyone who wants to read it.
  const ol = document.querySelector(".em-corpus ol");
  if (ol) SENTS.forEach((s) => ol.appendChild(el("li", null, s)));

  const kinds = { bpe, next, write: writer, attend };
  document.querySelectorAll(".fx[data-fx]").forEach((root) => {
    const make = kinds[root.dataset.fx];
    if (make) make(root)();
    root.querySelectorAll('input[type="range"]').forEach(homeable);
  });
})();
