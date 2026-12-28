const $ = (s, r = document) => r.querySelector(s);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const fmt = v => v == null ? "未测" : v.toLocaleString("en-US");

/* 提示框 */
const tip = $("#tip");
function hint(node, text) {
  const show = (x, y) => {
    tip.textContent = text; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, x - w / 2)) + "px";
    tip.style.top = (y - h - 14 < 8 ? y + 18 : y - h - 14) + "px";
  };
  node.addEventListener("pointermove", e => show(e.clientX, e.clientY));
  node.addEventListener("pointerleave", () => tip.hidden = true);
  node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); show(r.x + r.width / 2, r.y); });
  node.addEventListener("blur", () => tip.hidden = true);
}
function choices(box, names, now, pick) {
  names.forEach(([value, label]) => {
    const b = el("button", { type: "button", textContent: label });
    b.setAttribute("aria-pressed", value === now);
    b.onclick = () => { [...box.children].forEach(c => c.setAttribute("aria-pressed", c === b)); pick(value); };
    box.append(b);
  });
}
function table(box, heads, rows) {
  const t = el("table"), hr = el("tr");
  heads.forEach(h => hr.append(el("th", { textContent: h, scope: "col" })));
  t.append(el("thead", {}, hr), el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", { textContent: typeof c === "string" ? c : fmt(c) }))))));
  box.append(t);
}

/* 说完到首字 */
const WHO = [["本项目", "ours"], ["vLLM", "vllm"], ["vLLM，预热", "vllm"], ["SGLang", "sglang"], ["SGLang，预热", "sglang"]];
{
  let model = "1.5B", n = 64, timer = 0;
  const race = $("#race"), replay = $("#replay");
  const draw = clock => {   // clock 为 undefined 时画最终结果，否则画到这一毫秒
    const v = DATA.duplex[model][n], max = Math.max(...v.filter(x => x != null));
    race.replaceChildren(...v.map((ms, i) => {
      const track = el("div", { className: "track" });
      if (ms == null) track.append(el("span", { className: "none", textContent: "未测" }));
      else {
        const at = clock === undefined ? ms : Math.min(ms, clock), done = at >= ms;
        const bar = el("div", { className: "bar " + WHO[i][1] }); bar.style.width = at / max * 100 + "%";
        track.append(bar, el("span", { className: "num" }, fmt(done ? ms : Math.floor(at)), el("small", { textContent: "ms" })));
        if (i) hint(track, `${WHO[i][0]}：${ms} ms\n是本项目的 ${(ms / v[0]).toFixed(1)} 倍`);
      }
      return el("div", { className: "lane" + (i ? "" : " me") }, el("b", { textContent: WHO[i][0] }), track);
    }));
    $("#lat-note").textContent = `${DATA.duplex[model].note}。p50，越短越好。`;
    return max;
  };
  const stop = () => { cancelAnimationFrame(timer); replay.disabled = false; replay.textContent = "慢放"; };
  const set = f => x => { f(x); stop(); draw(); };
  choices($("#lat-model"), Object.keys(DATA.duplex).map(k => [k, k]), model, set(x => model = x));
  choices($("#lat-n"), [1, 16, 64].map(k => [k, k + " 人同时"]), n, set(x => n = x));
  draw();
  replay.onclick = () => {
    const max = draw(0), slow = Math.max(1, Math.round(4000 / max)), t0 = performance.now();
    replay.disabled = true; replay.textContent = `放慢 ${slow} 倍`;
    const tick = now => {
      const clock = Math.max(0, now - t0) / slow;
      if (clock >= max) { stop(); draw(); } else { draw(clock); timer = requestAnimationFrame(tick); }
    };
    timer = requestAnimationFrame(tick);
  };
  table($("#lat-table"), ["模型", "同时", ...WHO.map(w => w[0])],
    Object.entries(DATA.duplex).flatMap(([k, d]) => [1, 16, 64].map(c => [k, c + " 人", ...d[c]])));
}

/* 吞吐总览 */
{
  const names = Object.keys(DATA.throughput), box = $("#strip"), NS = "http://www.w3.org/2000/svg";
  const s = (tag, a, text) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; return e; };
  const draw = () => {
    const W = box.clientWidth; if (W < 200) return;
    const small = W < 640, left = small ? 104 : 210, right = 20, row = 38, top = 34, H = top + row * names.length + 8;
    const lo = .75, hi = 1.27, x = r => left + (r - lo) / (hi - lo) * (W - left - right);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "group", "aria-label": "各项吞吐与更快一家的比值，完整数字见下方表格" });
    svg.append(s("rect", { x: x(.95), y: top, width: x(1.05) - x(.95), height: H - top, fill: "#f1f2fb" }));
    [.8, .9, 1, 1.1, 1.2].forEach(v => {
      svg.append(s("line", { x1: x(v), x2: x(v), y1: top, y2: H, stroke: v === 1 ? "#15153d" : "#dfe0ee", "stroke-width": v === 1 ? 1.5 : 1 }),
        s("text", { x: x(v), y: 18, "text-anchor": "middle", class: "axis" }, v === 1 ? (small ? "持平" : "与更快的一家持平") : Math.round(v * 100) + "%"));
    });
    names.forEach((k, i) => {
      const y = top + row * i + row / 2;
      svg.append(s("text", { x: 0, y: y + 5 }, k));
      DATA.throughput[k].rows.forEach(([c, me, v, g]) => {
        const best = Math.max(v ?? 0, g ?? 0), r = me / best, p = s("g", { class: "pt", tabindex: 0, role: "img" });
        const text = `${k}，${c}\n本项目 ${fmt(me)}，vLLM ${fmt(v)}，SGLang ${fmt(g)} tok/s\n为更快一家的 ${(r * 100).toFixed(0)}%`;
        p.setAttribute("aria-label", text);
        p.append(s("circle", { cx: x(r), cy: y, r: 7 }), s("circle", { cx: x(r), cy: y, r: 14, class: "hit" }));
        hint(p, text); svg.append(p);
      });
    });
    box.replaceChildren(svg);
  };
  draw();
  let w = box.clientWidth; new ResizeObserver(() => { if (box.clientWidth !== w) { w = box.clientWidth; draw(); } }).observe(box);
}

/* 吞吐逐项 */
{
  const KEYS = ["ours", "vllm", "sglang"], names = ["本项目", "vLLM", "SGLang"];
  const draw = k => {
    const d = DATA.throughput[k];
    $("#tp").replaceChildren(...d.rows.map(([c, ...v]) => {
      const max = Math.max(...v.map(x => x ?? 0));
      return el("div", { className: "group" }, el("h4", { textContent: c }), ...v.map((n, i) => {
        const line = el("div", { className: "mini" });
        if (n == null) line.append(el("span", { className: "none", textContent: names[i] + " 未测" }));
        else {
          const b = el("div", { className: "bar " + KEYS[i] }); b.style.width = n / max * 68 + "%";
          line.append(b, el("span", { className: "num", textContent: fmt(n) })); hint(line, `${names[i]}，${c}：${fmt(n)} tok/s`);
        }
        return line;
      }));
    }));
    $("#tp-note").textContent = `${d.note}。单位 tok/s，越长越好；各组按自己的最大值画，组间长短不可比。`;
  };
  choices($("#tp-model"), Object.keys(DATA.throughput).map(k => [k, k]), "1.5B", draw);
  draw("1.5B");
  table($("#tp-table"), ["测试", "并发", ...names], Object.entries(DATA.throughput).flatMap(([k, d]) => d.rows.map(r => [k, ...r])));
}

/* 其他对照 */
$("#quad").append(...DATA.others.map(o => el("article", {},
  el("h3", {}, o.title, el("small", { textContent: o.unit })),
  ...o.groups.map(([name, rows]) => {
    const max = Math.max(...rows.map(r => r[1])), f = v => rows.every(r => Number.isInteger(r[1])) ? fmt(v) : v.toFixed(1);
    return el("div", { className: "group" }, el("h4", { textContent: name }), ...rows.map(([who, v, cls]) => {
      const b = el("div", { className: "bar " + cls }); b.style.width = v / max * 100 + "%";
      const line = el("div", { className: "mini" }, el("span", { textContent: who }), el("div", { className: "track" }, b, el("span", { className: "num", textContent: f(v) })));
      hint(line, `${name}，${who}：${f(v)} ${o.unit}`); return line;
    }));
  }), el("p", { className: "note", textContent: o.note }))));

$("#copy").onclick = async e => {
  try { await navigator.clipboard.writeText($("#cmd").textContent); e.target.textContent = "已复制"; }
  catch { getSelection().selectAllChildren($("#cmd")); e.target.textContent = "已选中"; }
  setTimeout(() => e.target.textContent = "复制", 1600);
};
{
  const links = [...document.querySelectorAll(".nav nav a")];
  const seen = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.getAttribute("href") === "#" + e.target.id ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
  }), { rootMargin: "-30% 0px -65% 0px" });
  document.querySelectorAll("main > section").forEach(x => seen.observe(x));
}

/* 舞台：两条同时前进的时间线 */
{
  const FACT = {
    text: "64 人同时对话，说完到首字 14 ms，打断后约 2 ms 停下。",
    voice: "Moshi 一张卡 32 人同时听和说，每 80 ms 一帧，聊满后 p99 为 76 ms。",
    video: "V-JEPA 2 边看边输出潜变量，ViT-L 一张卡 32 路，p50 为 158 ms。",
  };
  const YOU = ["帮我 看看 明天 去 上海 的 车", "等等 改成 后天 早上", "要 靠窗 的 位置", "先 别 订 我 问 一下 同事"].map(x => x.split(" "));
  const IT = ["明天 去 上海 的 高铁 从 早上 六点 开始 大约 每 十分钟 一班 最快 的 一趟", "后天 早上 有 三趟 合适 第一趟 七点 出发 第二趟 八点 十分", "靠窗 的 座位 还有 二等座 和 一等座 都 可以 选 需要 我", "好的 我 先 不订 等 你 确认 之后 再 继续 这几趟 车 的 余票 还 比较 多"].map(x => x.split(" "));
  const canvas = $("#scope"), g = canvas.getContext("2d"), talk = $("#talk"), pause = $("#pause");
  const SPEED = 150, ASIDE = ["嗯嗯", "好"], BLUE = "#2b2be8", SUN = "#ffd33d";
  let mode = "text", W = 0, H = 0, now, items, marks, you, it, next, plan, turn, seed, aside = 0, chat, held = false, paused = still, visible = true, last = 0, frame = 0;

  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const mark = text => { if (mode === "text") marks.push({ t: now, text }); };
  function say(on) {      // 用户开口或说完
    if (on === you) return;
    you = on; aside = 0; chat = on ? Infinity : now + 1.7;
    if (on) {
      if (it) { it = false; const l = items[1]; if (l.length) l.at(-1).end = Math.min(l.at(-1).end, now); mark("打断，约 2 ms 停下"); }
      turn++; next[0] = [now, 0];
    } else { const l = items[0]; if (l.length) l.at(-1).end = Math.min(l.at(-1).end, now); it = true; next[1] = [now + .014, 0]; mark("说完，14 ms 后开口"); }
  }
  // 自动演示：说 2.6 秒，听的途中应一声（模型不停），4.4 秒后打断
  function auto() {
    if (!held && now >= chat) { chat = Infinity; aside = now + 1; next[0] = [now, 0]; mark("插一句，它接着说"); }
    if (!held && now >= plan) { say(!you); plan = now + (you ? 2.6 : 4.4); } }
  function emit(lane) {
    const on = lane ? it : you || now < aside, list = items[lane];
    while (next[lane][0] <= now) {
      const [t, i] = next[lane];
      if (mode === "video") { list.push({ t, end: t + .5, k: Math.round(t * 2) }); next[lane] = [t + .5, i + 1]; continue; }
      if (mode === "voice") {
        const env = on ? (.35 + .65 * Math.abs(Math.sin(t * 5.1 + lane) * Math.sin(t * 1.7 + 1))) * (.45 + .55 * rand()) : 0;
        list.push({ t, end: t + .05, a: env }); next[lane] = [t + .05, i + 1]; continue;
      }
      if (!on) { next[lane][0] = now + 1e-3; break; }
      const words = lane ? IT[turn % IT.length] : you ? YOU[turn % YOU.length] : ASIDE;
      if (i >= words.length) { if (lane) it = false; next[lane][0] = now + 1e-3; break; }
      const d = (words[i].length * 23 + 28) / SPEED;
      list.push({ t, end: t + d, w: words[i] }); next[lane] = [t + d, i + 1];
    }
  }
  function step(dt) {
    now += dt; if (mode !== "video") auto();
    emit(0); emit(1);
    const old = now - W / SPEED - 1;
    items = items.map(l => l[0]?.end < old ? l.filter(x => x.end >= old) : l); marks = marks.filter(m => m.t > old - 2);
  }
  function reset() {
    now = 0; items = [[], []]; marks = []; you = it = false; next = [[0, 0], [0, 0]]; plan = 0; chat = Infinity; aside = 0; turn = -1; seed = 7;
    for (let i = 0; i < 780; i++) step(1 / 60);
  }
  function paint() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const edge = W * (W < 700 ? .9 : .84), Y = [H * .31, H * .72], X = t => edge - (now - t) * SPEED, pill = (x, y, w, h, r) => { g.beginPath(); g.roundRect(x, y, w, h, r); };
    const size = Math.min(H * .29, 92);
    g.lineWidth = 1; g.strokeStyle = "#5c5cf2";
    Y.forEach(y => { g.beginPath(); g.moveTo(0, y); g.lineTo(edge, y); g.stroke(); });
    g.textBaseline = "middle";
    marks.forEach(m => {
      const x = X(m.t); g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(x, Y[0] - 30); g.lineTo(x, Y[1] + 30); g.stroke();
      g.font = '500 14px "PingFang SC","Noto Sans SC",sans-serif'; g.textAlign = "left"; g.fillStyle = "#fff"; g.fillText(m.text, x + 9, (Y[0] + Y[1]) / 2);
    });
    items.forEach((list, lane) => {
      const y = Y[lane], color = lane ? "#fff" : SUN;
      for (const o of list) {
        const x = X(o.t), w = (Math.min(o.end, now) - o.t) * SPEED;
        if (x > edge || x + w < 0) continue;
        g.fillStyle = color;
        if (mode === "voice") { const h = Math.max(4, o.a * H * .36); pill(x, y - h / 2, 4, h, 2); g.fill(); }
        else if (mode === "text") {
          if (w < 5) continue;
          g.save(); pill(x + 1.5, y - 26, w - 3, 52, 14); g.fill(); g.clip();
          g.fillStyle = lane ? BLUE : "#15153d"; g.textAlign = "left"; g.font = '600 22px "PingFang SC","Noto Sans SC",sans-serif'; g.fillText(o.w, x + 15, y + 1); g.restore();
        } else {
          const s = Math.min(size, SPEED * .5 - 6), top = y - s / 2;
          g.save(); g.beginPath(); g.rect(0, 0, edge, H); g.clip();
          if (!lane) { pill(x, top, s, s, 8); g.fill(); const p = o.k * .55; g.fillStyle = BLUE; g.beginPath(); g.arc(x + s * (.5 + .27 * Math.cos(p)), top + s * (.68 - .4 * Math.abs(Math.sin(p))), s * .13, 0, 7); g.fill(); }
          else for (let c = 0; c < 16; c++) { g.globalAlpha = .18 + .82 * Math.abs(Math.sin(o.k * .55 + c * 2.4 + (c % 3))); pill(x + (c % 4) * s / 4, top + (c >> 2) * s / 4, s / 4 - 2.5, s / 4 - 2.5, 2); g.fill(); }
          g.restore();
        }
      }
    });
    const gut = W < 700 ? 60 : Math.min(52, W * .034) + 44, fade = g.createLinearGradient(gut, 0, gut + 60, 0);
    fade.addColorStop(0, BLUE); fade.addColorStop(1, "#2b2be800"); g.fillStyle = fade; g.fillRect(0, 0, gut + 60, H);
    g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(edge, Y[0] - H * .22); g.lineTo(edge, Y[1] + H * .22); g.stroke();
    if (W >= 700) { g.fillStyle = "#fff"; g.textAlign = "left"; g.font = '500 14px "PingFang SC","Noto Sans SC",sans-serif'; g.fillText("现在", edge + 12, (Y[0] + Y[1]) / 2); }
  }
  function loop(t) { frame = 0; if (paused || !visible) return; step(Math.min(.05, Math.max(0, (t - last) / 1000))); last = t; paint(); frame = requestAnimationFrame(loop); }
  function go() { if (!frame && !paused && visible) { last = performance.now(); frame = requestAnimationFrame(loop); } }
  const label = () => { pause.textContent = paused ? "播放" : "暂停"; pause.setAttribute("aria-pressed", paused); };
  new ResizeObserver(() => {
    const first = !W, dpr = Math.min(devicePixelRatio || 1, 2); W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W * dpr; canvas.height = H * dpr; if (first) reset(); paint(); go();
  }).observe(canvas);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; go(); }).observe(canvas);
  document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
    release(); mode = b.dataset.mode; document.querySelectorAll("[data-mode]").forEach(x => x.setAttribute("aria-pressed", x === b));
    $("#fact").textContent = FACT[mode] + "动画是示意，数字是实测。"; talk.disabled = mode === "video"; reset(); paint();
  });
  pause.onclick = () => { paused = !paused; label(); go(); };
  function press() { if (held || talk.disabled) return; held = true; talk.classList.add("on"); talk.textContent = "松开，它就答"; paused = false; label(); go(); if (you) say(false); say(true); }
  function release() { if (!held) return; held = false; talk.classList.remove("on"); talk.textContent = "按住插话"; say(false); plan = now + 4.4; }
  talk.addEventListener("pointerdown", e => { if (e.button) return; talk.setPointerCapture(e.pointerId); press(); });
  ["pointerup", "pointercancel", "lostpointercapture", "blur"].forEach(n => talk.addEventListener(n, release));
  talk.addEventListener("contextmenu", e => e.preventDefault());
  talk.addEventListener("keydown", e => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); press(); } });
  talk.addEventListener("keyup", e => { if (e.key === " " || e.key === "Enter") release(); });
  $("#fact").textContent = FACT.text + "动画是示意，数字是实测。"; label();
}
