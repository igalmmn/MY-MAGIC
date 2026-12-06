(() => {
  const app = document.querySelector(".chat-app");
  const token = app.dataset.token;
  const $ = id => document.getElementById(id);
  const log = $("log"), input = $("input"), composer = $("composer");
  let busy = false;
  let finished = false;

  function bubble(role, text, via) {
    const div = document.createElement("div");
    div.className = `msg msg-${role}` + (via === "voice" ? " msg-voice" : "");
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
    finished = !active && status !== "new";
    if (finished) stopVoice();
    $("consent").hidden = status !== "new";
    composer.hidden = !active;
    $("finish").hidden = !active;
    $("mic").hidden = !(active && listener);
    if (!active) $("voice-bar").hidden = true;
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
    messages.forEach(m => bubble(m.role, m.text, m.via));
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
      const first = data.messages[data.messages.length - 1];
      if (first && first.role === "assistant") afterReply(first.text);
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
    capturing = false; // text the recording still delivers after this belongs to the answer just sent
    if (listener && listener.active) listener.stop();
    const via = voiceUsed ? "voice" : "text";
    const sent = bubble("user", text, via);
    input.value = "";
    voiceUsed = false;
    autosize();
    const t = typing();
    try {
      const data = await api("message", { text, via });
      t.remove();
      bubble("assistant", data.reply);
      if (data.finished) setState("completed");
      afterReply(data.reply);
    } catch (err) {
      t.remove();
      sent.remove(); // the server did not keep it: put it back in the box to send again
      input.value = text;
      autosize();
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
  input.addEventListener("input", () => {
    autosize();
    if (!input.value.trim()) voiceUsed = false;
  });

  $("finish").addEventListener("click", async () => {
    if (!confirm("לסיים את הראיון עכשיו?")) return;
    await api("finish", {});
    setState("completed");
  });

  $("feedback").addEventListener("submit", async e => {
    e.preventDefault();
    const score = Number(new FormData(e.target).get("score"));
    try {
      await api("feedback", { score, text: $("fb-text").value });
      e.target.hidden = true;
      $("fb-thanks").hidden = false;
    } catch (err) {
      showError(err.message);
    }
  });

  // ---- voice -------------------------------------------------------------------------------
  const Voice = window.Voice;
  const mic = $("mic"), handsfree = $("handsfree"), speakToggle = $("speak-toggle");
  const READ_KEY = "pa-read-aloud";
  let voiceUsed = false; // the text in the box came (at least partly) from speech
  let baseText = "";
  let capturing = false; // a recording is filling the box; false once its text was sent or dropped
  let readAloud = localStorage.getItem(READ_KEY) === "1";

  const listener = Voice.listener(app.dataset.stt, token, {
    onText(text) {
      if (!capturing) return;
      input.value = [baseText, text].filter(Boolean).join(" ");
      if (text) voiceUsed = true;
      autosize();
    },
    onState(state) {
      mic.classList.toggle("listening", state === "listening");
      mic.classList.toggle("processing", state === "processing");
      mic.setAttribute("aria-pressed", String(state === "listening"));
      $("voice-status").textContent = {
        listening: handsfree.checked ? "מקשיב… ההודעה תישלח אחרי הפסקה קצרה." : "מקשיב… לחץ/י שוב על המיקרופון לסיום.",
        processing: "מתמלל…",
        idle: voiceUsed && !handsfree.checked ? "בדוק/בדקי את הטקסט ולחץ/י שלח." : "",
      }[state];
    },
    onEnd() {
      const mine = capturing;
      capturing = false;
      if (mine && handsfree.checked && input.value.trim() && !busy && !finished) composer.requestSubmit();
    },
    onError: showError,
  });

  function startListening() {
    if (!listener || listener.active || finished) return;
    showError("");
    Voice.speaker.cancel();
    baseText = input.value.trim();
    capturing = true;
    $("voice-bar").hidden = false;
    listener.start(handsfree.checked);
  }

  function stopVoice() {
    capturing = false;
    if (listener && listener.active) listener.stop();
    Voice.speaker.cancel();
  }

  // After each question: read it aloud if asked to, then, in a continuous conversation, listen again.
  function afterReply(text) {
    if (finished) return;
    const next = () => { if (handsfree.checked && !finished) startListening(); };
    if (readAloud && Voice.speaker.voice) Voice.speaker.speak(text, next);
    else next();
  }

  function setReadAloud(on, save = true) {
    readAloud = on;
    if (save) localStorage.setItem(READ_KEY, on ? "1" : "0");
    speakToggle.setAttribute("aria-pressed", String(on));
    speakToggle.textContent = on ? "🔊 הקראה" : "🔈 הקראה";
    speakToggle.title = on ? "השאלות מוקראות בקול. לחיצה מכבה." : "הקראת השאלות בקול";
    if (!on) Voice.speaker.cancel();
  }

  Voice.speaker.init(hasHebrew => {
    speakToggle.hidden = !hasHebrew;
    setReadAloud(readAloud && hasHebrew, false);
  });
  speakToggle.addEventListener("click", () => {
    Voice.speaker.unlock();
    setReadAloud(!readAloud);
  });

  mic.addEventListener("click", () => {
    Voice.speaker.unlock();
    if (listener.active) { listener.stop(); return; }
    // Someone who answers by voice usually wants to hear the questions too, until they say otherwise.
    if (localStorage.getItem(READ_KEY) === null && Voice.speaker.voice) setReadAloud(true);
    startListening();
  });
  handsfree.addEventListener("change", () => {
    if (handsfree.checked && !busy) startListening();
    else if (!handsfree.checked && listener.active) listener.stop();
  });

  load().catch(err => showError(err.message));
})();
