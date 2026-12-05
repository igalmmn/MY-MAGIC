(() => {
  const app = document.querySelector(".chat-app");
  const token = app.dataset.token;
  const $ = id => document.getElementById(id);
  const log = $("log"), input = $("input"), composer = $("composer");
  let busy = false;

  function bubble(role, text) {
    const div = document.createElement("div");
    div.className = `msg msg-${role}`;
    div.textContent = text;
    log.appendChild(div);
    div.scrollIntoView({ behavior: "smooth", block: "end" });
    return div;
  }

  function typing() {
    const div = bubble("assistant", "…");
    div.classList.add("typing");
    return div;
  }

  function showError(text) {
    const e = $("error");
    e.textContent = text;
    e.hidden = !text;
  }

  function setState(status) {
    const active = status === "active";
    $("consent").hidden = status !== "new";
    composer.hidden = !active;
    $("finish").hidden = !active;
    $("done").hidden = !(status === "completed" || status === "analyzed");
    if (active) input.focus();
  }

  async function api(path, body) {
    const res = await fetch(`/api/i/${token}/${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "משהו השתבש. נסו שוב.");
    return data;
  }

  function render(messages) {
    log.innerHTML = "";
    messages.forEach(m => bubble(m.role, m.text));
  }

  async function load() {
    const data = await api("messages");
    render(data.messages);
    setState(data.status);
  }

  $("agree").addEventListener("change", e => ($("start").disabled = !e.target.checked));

  $("start").addEventListener("click", async () => {
    $("consent").hidden = true;
    const t = typing();
    try {
      const data = await api("start", {});
      render(data.messages);
      setState(data.status);
    } catch (err) {
      t.remove();
      showError(err.message);
      $("consent").hidden = false;
    }
  });

  composer.addEventListener("submit", async e => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    busy = true;
    $("send").disabled = true;
    showError("");
    bubble("user", text);
    input.value = "";
    autosize();
    const t = typing();
    try {
      const data = await api("message", { text });
      t.remove();
      bubble("assistant", data.reply);
      if (data.finished) setState("completed");
    } catch (err) {
      t.remove();
      showError(err.message);
    } finally {
      busy = false;
      $("send").disabled = false;
    }
  });

  input.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      composer.requestSubmit();
    }
  });

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }
  input.addEventListener("input", autosize);

  $("finish").addEventListener("click", async () => {
    if (!confirm("לסיים את הראיון עכשיו?")) return;
    await api("finish", {});
    setState("completed");
  });

  load().catch(err => showError(err.message));
})();
