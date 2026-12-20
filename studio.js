const el = (id) => document.getElementById(id),
  form = document.querySelector("form");
const field = (parent, tag, cls, text = "") => {
  const x = document.createElement(tag);
  x.className = cls;
  x.textContent = text;
  parent.append(x);
  return x;
};
const setStatus = (t) => {
  el("status").textContent = t;
  el("retry").hidden = true;
};
function offerRetry(count) {
  const retry = el("retry");
  if (!Number.isInteger(count) || count <= 0 || count * 2 > historyTurns.length)
    return;
  retry.textContent =
    count === 1
      ? "Retry without the oldest exchange"
      : "Retry without the oldest " + count + " exchanges";
  retry.hidden = false;
  retry.onclick = () => submit(count);
}
for (const id of ["prompt", "system", "limit", "model", "format"]) {
  el(id).addEventListener("input", () => {
    if (!el("retry").hidden) setStatus("");
  });
}
let labels = {},
  models = [],
  historyTurns = [],
  records = [],
  controller = null,
  context = 0,
  comparisonHistory = null;
function summarize() {
  el("choiceRow").hidden = el("format").value !== "choice";
  el("schemaRow").hidden = el("format").value !== "fields";
  const pair = el("model").value === "both";
  el("summary").textContent =
    (pair ? "Side by side" : labels[el("model").value]) +
    " · " +
    el("limit").value +
    " tokens";
  el("temp").value = Number(el("temperature").value).toFixed(1);
  if (!controller) el("send").textContent = pair ? "Compare ↑" : "Run ↑";
}
async function setup() {
  const data = await fetch("/health").then((r) => r.json());
  models = data.models;
  labels = data.labels;
  context = data.context;
  el("connection").textContent = "Local · " + data.threads + " threads";
  el("hardware").textContent =
    "llama.cpp / CPU · " + context.toLocaleString("en-US") + " token context";
  const names = models.map((m) => labels[m]);
  el("lineup").textContent = names.join(" / ");
  if (models.length > 1) {
    el("model").add(new Option("Compare both", "both"));
    if (names[0].split(" · ")[0] === names[1].split(" · ")[0]) {
      el("headline").textContent = "Two precisions.";
    }
  } else {
    el("headline").textContent = "Local answers.";
    el("subtitle").textContent =
      "Run " +
      names[0] +
      " on your CPU. Check response time, memory use and output.";
  }
  models.forEach((m) => el("model").add(new Option(labels[m], m)));
  el("send").disabled = false;
  summarize();
}
setup().catch(() =>
  setStatus("Cannot connect to the local runtime. Restart it and refresh.")
);
el("controls").oninput = summarize;
function example(text, type = "text") {
  el("prompt").value = text;
  el("format").value = type;
  summarize();
  el("prompt").focus();
}
el("extract").onclick = () =>
  example(
    "Extract product and quantity as JSON from this request: We need 24 valves.",
    "fields"
  );
el("compare").onclick = () =>
  example(
    "Which quote costs less for 20 units? Supplier A charges $9 per unit plus $12 delivery. Supplier B charges $10 per unit with delivery included. Show both totals."
  );
el("write").onclick = () =>
  example(
    "Write a short email asking a supplier to confirm Friday delivery for order ZX-2047."
  );
el("clear").onclick = () => {
  historyTurns = [];
  records = [];
  comparisonHistory = null;
  el("thread").replaceChildren();
  el("thread").hidden = true;
  el("intro").hidden = false;
  el("prompt").value = "";
  el("save").disabled = true;
  setStatus("");
  window.scrollTo(0, 0);
};
el("save").onclick = () => {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(records, null, 2)], { type: "application/json" })
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "local-inference.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
el("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) form.requestSubmit();
  }
};
function measurements(parent, usage) {
  const m = usage.metrics,
    group = field(parent, "div", "metrics");
  for (const [name, v] of [
    ["First token", m.first_token_ms + " ms"],
    ["Tokens / s", m.decode_tokens_per_second ?? "—"],
    ["Process RSS", m.process_rss_mib + " MiB"],
  ]) {
    const item = field(group, "small", "", name);
    field(item, "b", "", v);
  }
  const line = field(parent, "div", "track");
  field(line, "i", "").style.width = (100 * usage.total_tokens) / context + "%";
  field(
    parent,
    "div",
    "tokens",
    usage.prompt_tokens +
      " in · " +
      usage.completion_tokens +
      " out · " +
      m.elapsed_ms +
      " ms total"
  );
  field(
    parent,
    "div",
    "tokens",
    m.model_load_ms
      ? "Includes " + m.model_load_ms + " ms to load model"
      : "Model already loaded"
  );
}
function formatOptions() {
  const selected = el("format").value;
  if (selected === "choice") {
    const choices = el("choices")
      .value.split(",")
      .map((x) => x.trim());
    if (
      choices.length < 2 ||
      choices.length > 32 ||
      new Set(choices).size !== choices.length ||
      choices.some((x) => !/^[a-zA-Z0-9][a-zA-Z0-9 _./-]{0,47}$/.test(x))
    ) {
      throw Error(
        "Use 2–32 distinct labels, for example approved, rejected, pending."
      );
    }
    return { type: "choice", choices };
  }
  if (selected === "direct") return { type: "text" };
  if (selected !== "fields") return { type: selected };
  const entries = el("fields")
    .value.split(",")
    .map((v) =>
      v
        .trim()
        .split(":")
        .map((x) => x.trim())
    );
  if (
    entries.length > 16 ||
    new Set(entries.map((e) => e[0])).size !== entries.length ||
    entries.some(
      (e) =>
        e.length !== 2 ||
        !/^[A-Za-z_][A-Za-z0-9_]{0,39}$/.test(e[0]) ||
        !["integer", "number", "string", "boolean"].includes(e[1])
    )
  )
    throw Error(
      "Enter up to 16 unique fields, such as product:string, quantity:integer."
    );
  return { type: "json_object", fields: Object.fromEntries(entries) };
}
async function run(model, messages, parent, pair) {
  const block = field(parent, "div", "result"),
    label = labels[model];
  field(block, "div", "model", label);
  const json = formatOptions().type === "json_object";
  const answer = field(block, "div", json ? "reply json" : "reply");
  const payload = {
    model,
    messages,
    temperature: Number(el("temperature").value),
    max_tokens: Number(el("limit").value),
    response_format: formatOptions(),
    response_style: ["direct", "json_object", "integer", "choice"].includes(
      el("format").value
    )
      ? "direct"
      : "standard",
    stream: true,
    stream_options: { include_usage: true },
  };
  setStatus("Running " + label + " on CPU…");
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    signal: controller.signal,
    body: JSON.stringify(payload),
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer " + el("key").value.trim(),
    },
  });
  if (!res.ok) {
    const d = (await res.json()).detail;
    const error = Error(
      typeof d === "string" ? d : d?.[0]?.msg || "Check the request."
    );
    error.omit = Number(res.headers.get("X-Omit-Turns"));
    throw error;
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "",
    usage,
    finish,
    done = false;
  while (!done) {
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += chunk.value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const raw = line.slice(6).trim();
      if (raw === "[DONE]") {
        done = true;
        break;
      }
      const data = JSON.parse(raw);
      if (data.error) throw Error(data.error.message);
      if (data.usage) usage = data.usage;
      const choice = data.choices[0];
      if (choice?.delta.content) answer.append(choice.delta.content);
      if (choice?.finish_reason) finish = choice.finish_reason;
    }
  }
  if (!done || !usage) throw Error("Stream interrupted. Retry this prompt.");
  measurements(block, usage);
  const text = answer.textContent;
  let valid = Boolean(text.trim());
  if (json) {
    try {
      JSON.parse(text);
    } catch {
      valid = false;
    }
  }
  if (payload.response_format.type === "choice")
    valid = payload.response_format.choices.includes(text) && finish === "stop";
  if (payload.response_format.type === "integer")
    valid = /^-?(0|[1-9][0-9]*)$/.test(text) && finish === "stop";
  if (finish === "length" || !valid)
    field(
      block,
      "p",
      "eyebrow",
      valid ? "Reply limit reached" : "Incomplete output · try a higher limit"
    );
  if (!valid) throw Error("No complete output. Check the reply limit.");
  const copy = field(block, "button", "", "Copy reply");
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      setStatus("Select the reply to copy it manually.");
    }
  };
  if (pair) {
    const use = field(block, "button", "choose", "Continue with " + label);
    use.onclick = () => {
      if (controller || !comparisonHistory) return;
      historyTurns = [
        ...comparisonHistory,
        { role: "assistant", content: text },
      ];
      comparisonHistory = null;
      el("model").value = model;
      if (payload.response_format.type !== "text")
        el("format").value = "direct";
      summarize();
      document.querySelectorAll(".choose").forEach((b) => b.remove());
      setStatus("Using the " + label + " reply for follow-up questions.");
      el("prompt").focus();
    };
  }
  records.push({ ...payload, reply: text, usage, finish });
  return text;
}
form.onsubmit = (e) => {
  e.preventDefault();
  submit(0);
};

async function submit(omitted) {
  if (controller) {
    controller.abort();
    return;
  }
  const prompt = el("prompt").value.trim();
  if (!el("key").value.trim()) {
    setStatus("Enter the local API key.");
    el("key").focus();
    return;
  }
  if (!el("limit").reportValidity()) return;
  if (!prompt) {
    el("prompt").focus();
    return;
  }
  try {
    formatOptions();
  } catch (error) {
    setStatus(error.message);
    return;
  }
  if (comparisonHistory) {
    setStatus("Choose a reply to continue, or start a new chat.");
    return;
  }
  const pair = el("model").value === "both",
    targets = pair ? models : [el("model").value];
  const turns = [
      ...historyTurns.slice(2 * omitted),
      { role: "user", content: prompt },
    ],
    system = el("system").value.trim();
  const messages = system
    ? [{ role: "system", content: system }, ...turns]
    : turns;
  // Match the API envelope before sending a request for a token-level check.
  let chars = messages.reduce(
    (sum, m) => sum + Array.from(m.content).length,
    0
  );
  let skip = 0;
  while (messages.length - skip > 41 || chars > 32000) {
    if (skip + 2 >= turns.length) {
      setStatus("Shorten the current prompt before sending.");
      return;
    }
    chars -=
      Array.from(turns[skip].content).length +
      Array.from(turns[skip + 1].content).length;
    skip += 2;
  }
  if (skip) {
    setStatus("This conversation is too long to send in full.");
    offerRetry(omitted + skip / 2);
    return;
  }
  setStatus("");
  controller = new AbortController();
  el("send").textContent = "Stop ■";
  el("clear").disabled = el("controls").disabled = el("prompt").disabled = true;
  el("intro").hidden = true;
  el("thread").hidden = false;
  const section = field(el("thread"), "section", "");
  field(
    section,
    "small",
    "",
    omitted
      ? "Your prompt · earlier context reduced by " +
          omitted +
          (omitted === 1 ? " exchange" : " exchanges")
      : "Your prompt"
  );
  field(section, "div", "question", prompt);
  const results = field(section, "div", pair ? "pair" : "");
  section.scrollIntoView({ block: "start" });
  try {
    let answer;
    for (const model of targets)
      answer = await run(model, messages, results, pair);
    if (pair) comparisonHistory = turns;
    else historyTurns = [...turns, { role: "assistant", content: answer }];
    el("prompt").value = "";
    setStatus(pair ? "Choose a reply to continue the conversation." : "");
  } catch (error) {
    results.querySelectorAll(".choose").forEach((b) => b.remove());
    if (!results.querySelector(".reply")?.textContent) {
      section.remove();
      if (!el("thread").children.length) {
        el("intro").hidden = false;
        el("thread").hidden = true;
      }
    } else
      field(section, "small", "", "Interrupted · excluded from conversation");
    setStatus(
      error.name === "AbortError"
        ? "Stopped. Your prompt is ready to edit."
        : error.message
    );
    if (error.omit) offerRetry(omitted + error.omit);
  } finally {
    controller = null;
    el("clear").disabled =
      el("controls").disabled =
      el("prompt").disabled =
        false;
    el("save").disabled = !records.length;
    summarize();
  }
}
// Project a twisted bundle of closed loops through a perspective camera.
const canvas = document.querySelector("canvas"),
  ctx = canvas.getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let angle = 0.1,
  target = 0.1,
  frameId;
function draw(ms) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = Math.min(devicePixelRatio, 2);
  if (!w || !h) return;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  angle += (target - angle) * 0.06;
  const phase = reduced.matches ? 0.3 : ms * 0.00024,
    size = Math.min(w * 0.345, h * 0.36);
  const c = Math.cos,
    s = Math.sin,
    twist = angle + 0.45 * s(phase),
    loops = [];
  for (let i = 0; i < 115; i++) {
    const t = (i / 115) * Math.PI * 2,
      r = 1 + 0.22 * c(t * 3 + phase);
    const ring = new Path2D();
    let distance = 0;
    for (let j = 0; j <= 48; j++) {
      const a = (j / 48) * Math.PI * 2,
        R = r + 0.34 * c(a);
      const x = R * c(t),
        y = R * s(t),
        z = 0.46 * s(3 * t + phase) + 0.34 * s(a);
      const p = x * c(twist) - z * s(twist),
        q = x * s(twist) + z * c(twist);
      const depth = q * 0.65 + y * 0.76,
        k = 3.6 / (4.4 - depth);
      const u = (p * 0.92 + (y * 0.65 - q * 0.76) * 0.39) * k,
        v = ((y * 0.65 - q * 0.76) * 0.92 - p * 0.39) * k;
      ring.lineTo(w * 0.54 + u * size, h * 0.5 + v * size);
      distance += depth / 49;
    }
    loops.push({ ring, distance, t });
  }
  loops.sort((a, b) => a.distance - b.distance);
  for (const { ring, distance, t } of loops) {
    const light = Math.max(
      0,
      Math.min(1, 0.52 + distance * 0.29 + 0.14 * c(5 * t + phase))
    );
    ctx.lineWidth = 0.65 + light * 0.95;
    ctx.strokeStyle =
      "hsla(" +
      (12 + 23 * light) +
      ",92%," +
      (25 + 57 * light) +
      "%," +
      (0.16 + 0.73 * light) +
      ")";
    ctx.stroke(ring);
  }
  if (!reduced.matches) frameId = requestAnimationFrame(draw);
}
function redraw() {
  cancelAnimationFrame(frameId);
  frameId = requestAnimationFrame(draw);
}
new ResizeObserver(redraw).observe(canvas);
reduced.addEventListener("change", redraw);
el("intro").onpointermove = (e) => {
  target = (e.clientX / innerWidth - 0.55) * 1.7;
};
