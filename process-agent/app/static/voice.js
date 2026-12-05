// Speech for the voice interview: listening (speech to text) and reading questions aloud (text to speech).
// Claude reads text only, so the browser transcribes the employee's speech (PA_STT=browser), or records it
// and this app's server transcribes it with Whisper (PA_STT=whisper).
window.Voice = (() => {
  const ERRORS = {
    "not-allowed": "אין הרשאה למיקרופון. אפשר לאשר אותה בהגדרות הדפדפן, או לענות בכתב.",
    "service-not-allowed": "הדפדפן לא מאפשר זיהוי דיבור. אפשר לענות בכתב.",
    "audio-capture": "לא נמצא מיקרופון.",
    "network": "זיהוי הדיבור צריך חיבור לאינטרנט. נסו שוב.",
    "language-not-supported": "הדפדפן לא תומך בזיהוי דיבור בעברית. אפשר לענות בכתב.",
  };

  // cb: onText(text so far in this recording), onEnd(final text), onState("listening"|"processing"|"idle"), onError(msg)
  function browserListener(cb) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return null;
    let rec = null, text = "", active = false;
    return {
      get active() { return active; },
      start(handsfree) {
        text = "";
        rec = new SR();
        rec.lang = "he-IL";
        rec.interimResults = true;
        rec.continuous = !handsfree; // hands-free: stop at the first pause, then the answer is sent
        rec.onresult = e => {
          text = Array.from(e.results).map(r => r[0].transcript).join(" ").replace(/\s+/g, " ").trim();
          cb.onText(text);
        };
        rec.onerror = e => {
          if (e.error === "no-speech" || e.error === "aborted") return;
          cb.onError(ERRORS[e.error] || "זיהוי הדיבור נכשל. נסו שוב או ענו בכתב.");
        };
        rec.onend = () => {
          active = false;
          cb.onState("idle");
          cb.onEnd(text);
        };
        try {
          rec.start();
          active = true;
          cb.onState("listening");
        } catch (err) {
          cb.onError("לא הצלחתי להפעיל את המיקרופון.");
        }
      },
      stop() { if (rec) rec.stop(); },
    };
  }

  // Stops a hands-free recording after a pause, once the employee started speaking.
  function watchSilence(stream, onSilence, { threshold = 0.02, pauseMs = 1800, maxMs = 180000 } = {}) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return { close() {} };
    const ctx = new Ctx();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    const started = Date.now();
    let heard = false, quietSince = null, timer = null, closed = false;
    const tick = () => {
      if (closed) return;
      analyser.getFloatTimeDomainData(buf);
      const rms = Math.sqrt(buf.reduce((s, x) => s + x * x, 0) / buf.length);
      const now = Date.now();
      if (rms > threshold) { heard = true; quietSince = null; }
      else if (heard) quietSince = quietSince || now;
      if ((heard && quietSince && now - quietSince > pauseMs) || now - started > maxMs) return onSilence();
      timer = setTimeout(tick, 100);
    };
    tick();
    return { close() { closed = true; clearTimeout(timer); ctx.close(); } };
  }

  function serverListener(cb, token) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) return null;
    let rec = null, stream = null, silence = null, active = false;
    const self = {
      get active() { return active; },
      async start(handsfree) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } catch (err) {
          cb.onError(ERRORS["not-allowed"]);
          return;
        }
        const type = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"]
          .find(t => MediaRecorder.isTypeSupported(t));
        rec = new MediaRecorder(stream, type ? { mimeType: type } : {});
        const chunks = [];
        rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
        rec.onstop = async () => {
          stream.getTracks().forEach(t => t.stop());
          if (silence) silence.close();
          active = false;
          const blob = new Blob(chunks, { type: rec.mimeType });
          if (blob.size < 1000) { cb.onState("idle"); cb.onEnd(""); return; }
          cb.onState("processing");
          const ext = rec.mimeType.includes("mp4") ? ".m4a" : rec.mimeType.includes("ogg") ? ".ogg" : ".webm";
          const form = new FormData();
          form.append("audio", blob, "answer" + ext);
          let text = "";
          try {
            const res = await fetch(`/api/i/${token}/transcribe`, { method: "POST", body: form });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error(data.detail || "התמלול נכשל. נסו שוב או ענו בכתב.");
            text = (data.text || "").trim();
            cb.onText(text);
          } catch (err) {
            cb.onError(err.message);
          }
          cb.onState("idle");
          cb.onEnd(text);
        };
        rec.start();
        active = true;
        cb.onState("listening");
        if (handsfree) silence = watchSilence(stream, () => self.stop());
      },
      stop() { if (rec && rec.state === "recording") rec.stop(); },
    };
    return self;
  }

  function listener(mode, token, cb) {
    if (mode === "browser") return browserListener(cb);
    if (mode === "whisper") return serverListener(cb, token);
    return null;
  }

  // Reads the interviewer's questions aloud, sentence by sentence (some browsers cut long utterances).
  const speaker = {
    voice: null,
    get supported() { return "speechSynthesis" in window; },
    init(onReady) {
      if (!this.supported) return;
      const pick = () => {
        const voices = speechSynthesis.getVoices();
        this.voice = voices.find(v => v.lang === "he-IL") || voices.find(v => /^(he|iw)\b/i.test(v.lang)) || null;
        onReady(!!this.voice);
      };
      pick();
      speechSynthesis.addEventListener("voiceschanged", pick);
    },
    unlock() { // iOS speaks only after a speech call made during a tap
      if (!this.supported || this.unlocked) return;
      speechSynthesis.speak(new SpeechSynthesisUtterance(""));
      this.unlocked = true;
    },
    speak(text, onEnd) {
      if (!this.supported || !this.voice) { if (onEnd) onEnd(); return; }
      speechSynthesis.cancel();
      const parts = text.match(/[^.!?\n]+[.!?]*/g) || [text];
      parts.forEach((part, i) => {
        const u = new SpeechSynthesisUtterance(part.trim());
        u.lang = this.voice.lang;
        u.voice = this.voice;
        if (i === parts.length - 1 && onEnd) u.onend = u.onerror = () => onEnd();
        speechSynthesis.speak(u);
      });
    },
    cancel() { if (this.supported) speechSynthesis.cancel(); },
  };

  return { listener, speaker };
})();
