const API = ""; // same-origin

const retailerSelect = document.getElementById("retailerSelect");
const modelSelect = document.getElementById("modelSelect");
const genderSelect = document.getElementById("genderSelect");
const voiceSelect = document.getElementById("voiceSelect");
const scenarioSelect = document.getElementById("scenarioSelect");
const startCallBtn = document.getElementById("startCallBtn");
const injectScenarioBtn = document.getElementById("injectScenarioBtn");
const callStatus = document.getElementById("callStatus");
const textInput = document.getElementById("textInput");

let voiceCatalog = { female: [], male: [] };

// ---- Tabs ------------------------------------------------------------
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Only one reply's audio should ever be audible at once, across every tab.
// Without this, a reply that arrives while a previous reply's audio is
// still playing (e.g. the retailer started talking over it) stacks a second
// Audio element on top of the first instead of replacing it, so both are
// heard at the same time.
let currentAudio = null;

function stopCurrentAudio() {
  if (currentAudio) {
    currentAudio.pause();
    currentAudio.currentTime = 0;
    currentAudio = null;
  }
}

function playAudioB64(audioB64, onEnded) {
  stopCurrentAudio();
  if (!audioB64) {
    if (onEnded) onEnded();
    return;
  }
  currentAudio = new Audio(`data:audio/wav;base64,${audioB64}`);
  if (onEnded) currentAudio.addEventListener("ended", onEnded);
  currentAudio.play();
}

function formatConfirmedOrder(order) {
  const lines = order.items
    .map(l => `  - ${l.product_name} (${l.pack_size}) x ${l.quantity} -- ₹${l.line_value_inr}`)
    .join("\n");
  return (
    `Order ${order.order_id} -- ${order.confirmation_status}\n` +
    `Placed: ${new Date(order.created_at).toLocaleString()}\n` +
    `Items:\n${lines}\n` +
    `Total: ₹${order.order_value_inr.toFixed(2)}`
  );
}

function formatFlags(flags) {
  const lines = [];
  if (flags.do_not_call) lines.push("Do-not-call requested by retailer");
  if (flags.callback) lines.push(`Callback requested: ${flags.callback.preferred_window}`);
  if (flags.complaint) lines.push(`Complaint logged: ${flags.complaint}`);
  if (flags.escalation) lines.push(`Escalated to human: ${flags.escalation}`);
  if (flags.events) {
    for (const ev of flags.events) lines.push(`Event (${ev.event_type}): ${ev.detail}`);
  }
  return lines.join("\n");
}

function renderStateInto(els, state) {
  els.orderTableBody.innerHTML = state.draft_order
    .map(l => `<tr><td>${l.sku_id}</td><td>${l.product_name} (${l.pack_size})</td><td>${l.quantity}</td><td>${l.unit_price_inr}</td><td>${l.line_value_inr}</td></tr>`)
    .join("");
  els.orderTotal.textContent = `Order value: ₹${state.order_value_inr.toFixed(2)}`;
  els.confirmedOrderEl.textContent = state.confirmed_order ? formatConfirmedOrder(state.confirmed_order) : "—";
  els.flagsEl.textContent = Object.keys(state.flags).length ? formatFlags(state.flags) : "—";
}

// ---- Shared chat widget ------------------------------------------------
// The Browser Demo tab and the Smart Dialer tab both run the exact same
// local text/voice call flow (POST /api/call/start, /message, /voice) --
// the only difference between them is *how* the retailer gets picked
// (manually vs. by the recommender). Factored out once here instead of
// duplicating the recording/transcript/state-rendering logic twice.
function createChatWidget(ids) {
  const el = id => document.getElementById(id);
  const transcript = el(ids.transcript);
  const micBtn = el(ids.micBtn);
  const recIndicator = el(ids.recIndicator);
  const textInputEl = el(ids.textInput);
  const sendTextBtn = el(ids.sendTextBtn);
  const stateEls = {
    orderTableBody: document.querySelector(`#${ids.orderTable} tbody`),
    orderTotal: el(ids.orderTotal),
    confirmedOrderEl: el(ids.confirmedOrder),
    flagsEl: el(ids.flags),
  };

  let sessionId = null;
  // Recording state is per-widget (closure-scoped), not module-level, so the
  // Demo and Smart Dialer tabs can each hold independent mic state rather
  // than silently sharing (and corrupting) one global recording session.
  let audioContext, mediaStream, processorNode, sourceNode, pcmChunks, sampleRate;
  // Voice-activity state: once the agent finishes a turn, the mic opens on
  // its own and closes itself again once the retailer stops talking --
  // there is no push-to-talk button to tell it when to listen or when to stop.
  let hasSpoken, lastVoiceAt, recordingStartedAt;
  const SPEECH_RMS_THRESHOLD = 0.01; // above this, the chunk counts as speech, not background noise
  const SILENCE_HANGUP_MS = 1200;    // this much quiet after speech was heard ends the turn
  const MAX_TURN_MS = 30000;         // safety cap so a stuck mic can't listen forever

  function addMessage(role, text, meta) {
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.innerHTML = `${text}${meta ? `<span class="meta">${meta}</span>` : ""}`;
    transcript.appendChild(div);
    transcript.scrollTop = transcript.scrollHeight;
  }

  async function startWithRetailer(retailerId, opts = {}) {
    transcript.innerHTML = "";
    const res = await fetch(`${API}/api/call/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        retailer_id: retailerId,
        llm_provider: opts.llm_provider || null,
        voice_gender: opts.voice_gender || "female",
        voice_speaker: opts.voice_speaker || null,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    sessionId = data.session_id;
    addMessage("agent", data.assistant_text, "Agent");
    renderStateInto(stateEls, data.state);
    textInputEl.disabled = false;
    sendTextBtn.disabled = false;
    playAudioB64(data.assistant_audio_b64, () => { if (sessionId) startRecording(); });
    return data;
  }

  async function sendText() {
    const text = textInputEl.value.trim();
    if (!text || !sessionId) return;
    addMessage("retailer", text, "Retailer (typed)");
    textInputEl.value = "";
    sendTextBtn.disabled = true;
    micBtn.classList.remove("listening", "recording", "processing");
    micBtn.classList.add("thinking");
    micBtn.textContent = "🤔 Thinking...";
    try {
      const res = await fetch(`${API}/api/call/message`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, text }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      addMessage("agent", data.assistant_text, "Agent");
      renderStateInto(stateEls, data.state);
      playAudioB64(data.assistant_audio_b64, () => { if (sessionId) startRecording(); });
    } catch (e) {
      micBtn.classList.remove("thinking");
      micBtn.textContent = `⚠️ ${e.message}`;
    } finally {
      sendTextBtn.disabled = false;
    }
  }
  sendTextBtn.addEventListener("click", sendText);
  textInputEl.addEventListener("keydown", e => { if (e.key === "Enter") sendText(); });

  async function startRecording() {
    stopCurrentAudio(); // safety: never record while the agent's own voice is still playing
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    sampleRate = audioContext.sampleRate;
    sourceNode = audioContext.createMediaStreamSource(mediaStream);
    processorNode = audioContext.createScriptProcessor(4096, 1, 1);
    pcmChunks = [];
    hasSpoken = false;
    recordingStartedAt = Date.now();
    lastVoiceAt = recordingStartedAt;
    processorNode.onaudioprocess = e => {
      const chunk = new Float32Array(e.inputBuffer.getChannelData(0));
      pcmChunks.push(chunk);
      let sumSquares = 0;
      for (let i = 0; i < chunk.length; i++) sumSquares += chunk[i] * chunk[i];
      const chunkRms = Math.sqrt(sumSquares / chunk.length);
      const now = Date.now();
      if (chunkRms > SPEECH_RMS_THRESHOLD) {
        hasSpoken = true;
        lastVoiceAt = now;
        micBtn.classList.remove("listening");
        micBtn.classList.add("recording");
        micBtn.textContent = "🔴 Listening...";
      }
      if (hasSpoken && now - lastVoiceAt > SILENCE_HANGUP_MS) {
        stopRecordingAndSend();
      } else if (now - recordingStartedAt > MAX_TURN_MS) {
        stopRecordingAndSend();
      }
    };
    sourceNode.connect(processorNode);
    processorNode.connect(audioContext.destination);
    micBtn.classList.remove("recording", "processing", "thinking");
    micBtn.classList.add("listening");
    micBtn.textContent = "👂 Listening for your reply...";
    recIndicator.textContent = "";
  }

  function encodeWav(chunks, rate) {
    const length = chunks.reduce((a, c) => a + c.length, 0);
    const pcm16 = new Int16Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        pcm16[offset++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
    }
    const buffer = new ArrayBuffer(44 + pcm16.length * 2);
    const view = new DataView(buffer);
    const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm16.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm16.length * 2, true);
    let o = 44;
    for (let i = 0; i < pcm16.length; i++, o += 2) view.setInt16(o, pcm16[i], true);
    return new Blob([buffer], { type: "audio/wav" });
  }

  // Reopens the mic after a turn that didn't produce anything worth sending
  // (too short / no real signal) -- there's no button left for the retailer
  // to press again, so the widget has to re-arm listening itself.
  function relisten(delayMs = 400) {
    setTimeout(() => { if (sessionId) startRecording(); }, delayMs);
  }

  async function stopRecordingAndSend() {
    if (!processorNode) return; // re-entrancy guard: onaudioprocess can fire again before cleanup finishes
    processorNode.onaudioprocess = null;
    processorNode.disconnect();
    sourceNode.disconnect();
    mediaStream.getTracks().forEach(t => t.stop());
    processorNode = null;
    micBtn.classList.remove("listening", "recording");
    micBtn.classList.add("processing");
    micBtn.textContent = "⏳ Processing...";
    recIndicator.textContent = "transcribing...";

    const totalSamples = pcmChunks.reduce((a, c) => a + c.length, 0);
    const durationSec = totalSamples / sampleRate;
    if (durationSec < 0.4) {
      recIndicator.textContent = "Didn't catch anything -- listening again.";
      relisten();
      return;
    }

    // Catches the OS/browser silently feeding zeroed audio (e.g. a mic
    // permission or input-device issue) before wasting a round trip to the
    // speech API, which would otherwise come back with a confusing empty
    // transcript and no indication that the capture itself was silent.
    let sumSquares = 0;
    for (const chunk of pcmChunks) for (let i = 0; i < chunk.length; i++) sumSquares += chunk[i] * chunk[i];
    const rms = Math.sqrt(sumSquares / totalSamples);
    console.log(`[mic] duration=${durationSec.toFixed(2)}s rms=${rms.toFixed(6)}`);
    if (!hasSpoken || rms < 0.001) {
      recIndicator.textContent = `Mic captured silence (rms=${rms.toFixed(6)}) -- check System Settings > Privacy & Security > Microphone for this browser, and check the OS input volume/device. Listening again.`;
      relisten();
      return;
    }

    const wavBlob = encodeWav(pcmChunks, sampleRate);
    const form = new FormData();
    form.append("file", wavBlob, "turn.wav");

    // "Processing" above covers encoding the capture; once it's actually in
    // flight to the server (transcribe -> LLM reply -> synthesize -- the
    // real source of multi-second latency), switch to a distinct "thinking"
    // state so a slow reply reads as deliberate, not stalled.
    micBtn.classList.remove("processing");
    micBtn.classList.add("thinking");
    micBtn.textContent = "🤔 Thinking...";
    recIndicator.textContent = "transcribing and generating a reply...";

    try {
      const res = await fetch(`${API}/api/call/voice?session_id=${sessionId}`, { method: "POST", body: form });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      addMessage("retailer", data.transcript, `Retailer (voice, ${data.detected_language})`);
      addMessage("agent", data.assistant_text, "Agent");
      renderStateInto(stateEls, data.state);
      recIndicator.textContent = data.assistant_audio_b64 ? "" : "(voice reply unavailable, text only)";
      playAudioB64(data.assistant_audio_b64, () => { if (sessionId) startRecording(); });
    } catch (e) {
      micBtn.classList.remove("thinking");
      recIndicator.textContent = `error: ${e.message}`;
    }
  }

  async function endCall() {
    stopCurrentAudio();
    const endingSessionId = sessionId;
    sessionId = null;
    if (processorNode) {
      // Tear down a still-open mic without sending its (now orphaned) audio.
      processorNode.onaudioprocess = null;
      processorNode.disconnect();
      sourceNode.disconnect();
      mediaStream.getTracks().forEach(t => t.stop());
      processorNode = null;
    }
    micBtn.classList.remove("listening", "recording", "processing", "thinking");
    micBtn.textContent = "🎙️ Mic (waiting for call to start)";
    textInputEl.disabled = true;
    sendTextBtn.disabled = true;
    if (endingSessionId) {
      // Best-effort: these are simulated/local sessions (no real telephony),
      // so there's nothing on Twilio's side to actually hang up -- this
      // just lets the backend know the call is over for any bookkeeping,
      // and the UI reset above is what actually matters here.
      try { await fetch(`${API}/api/call/${endingSessionId}/hangup`, { method: "POST" }); } catch (e) { /* not fatal */ }
    }
  }

  return { startWithRetailer, endCall, get sessionId() { return sessionId; } };
}

const demoWidget = createChatWidget({
  transcript: "transcript", micBtn: "micBtn", recIndicator: "recIndicator",
  textInput: "textInput", sendTextBtn: "sendTextBtn", orderTable: "orderTable",
  orderTotal: "orderTotal", confirmedOrder: "confirmedOrder", flags: "flags",
});
const endCallBtn = document.getElementById("endCallBtn");

startCallBtn.addEventListener("click", async () => {
  startCallBtn.disabled = true;
  callStatus.textContent = "Dialling...";
  try {
    await demoWidget.startWithRetailer(retailerSelect.value, {
      llm_provider: modelSelect.value,
      voice_gender: genderSelect.value,
      voice_speaker: voiceSelect.value,
    });
    callStatus.textContent = `Call connected — session ${demoWidget.sessionId.slice(0, 8)}`;
    endCallBtn.disabled = false;
  } catch (e) {
    callStatus.textContent = `Failed to start call: ${e.message}`;
  } finally {
    startCallBtn.disabled = false;
  }
});

endCallBtn.addEventListener("click", async () => {
  endCallBtn.disabled = true;
  await demoWidget.endCall();
  callStatus.textContent = "Call ended.";
});

injectScenarioBtn.addEventListener("click", () => {
  const statement = decodeURIComponent(scenarioSelect.value || "");
  if (statement) textInput.value = statement;
});

// ---- Smart Dialer tab: recommender picks the retailer, same chat flow ----
const smartWidget = createChatWidget({
  transcript: "smartTranscript", micBtn: "smartMicBtn", recIndicator: "smartRecIndicator",
  textInput: "smartTextInput", sendTextBtn: "smartSendTextBtn", orderTable: "smartOrderTable",
  orderTotal: "smartOrderTotal", confirmedOrder: "smartConfirmedOrder", flags: "smartFlags",
});
const smartCandidatesEl = document.getElementById("smartCandidates");
const smartCallingStatus = document.getElementById("smartCallingStatus");
const smartGenderSelect = document.getElementById("smartGenderSelect");
const smartVoiceSelect = document.getElementById("smartVoiceSelect");

async function loadSmartCandidates() {
  smartCandidatesEl.innerHTML = '<div class="muted small">Loading ranking...</div>';
  const candidates = await fetch(`${API}/api/retailers/next_call?limit=5`).then(r => r.json());
  if (!candidates.length) {
    smartCandidatesEl.innerHTML = '<div class="muted small">No overdue retailers right now.</div>';
    return;
  }
  smartCandidatesEl.innerHTML = candidates.map((c, i) => `
    <div class="candidate-card" data-retailer="${c.Retailer_ID}">
      <div class="name">${i + 1}. ${c.Retailer_Name} <span class="muted small">(${c.Retailer_ID}, ${c.City}, ${c.Retailer_Segment} segment)</span></div>
      <div class="reason">${c.Reason} — urgency ${c.Urgency_Ratio}×</div>
      <button class="smart-call-btn">📞 Call ${c.Retailer_Name}</button>
    </div>
  `).join("");
  smartCandidatesEl.querySelectorAll(".smart-call-btn").forEach((btn, i) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      callSmartCandidate(candidates[i]);
    });
  });
  smartCandidatesEl.querySelectorAll(".candidate-card").forEach((card, i) => {
    card.addEventListener("click", () => toggleSmartInsights(card, candidates[i]));
  });
}

const smartInsightsEl = document.getElementById("smartInsights");

// A shared detail panel below the candidate list, same treatment as the
// Traders tab's detail view (renderRetailerInsights), instead of a
// horizontal carousel squeezed under each card.
async function toggleSmartInsights(card, candidate) {
  const alreadySelected = card.classList.contains("selected");
  document.querySelectorAll(".candidate-card").forEach(c => c.classList.remove("selected"));
  if (alreadySelected) {
    smartInsightsEl.innerHTML = "";
    smartInsightsEl.className = "muted small";
    return;
  }

  card.classList.add("selected");
  smartInsightsEl.className = "";
  smartInsightsEl.innerHTML = '<div class="muted small">Loading...</div>';
  try {
    const insights = await fetch(`${API}/api/retailers/${candidate.Retailer_ID}/insights`).then(r => r.json());
    smartInsightsEl.innerHTML = `<h3>${candidate.Retailer_Name} <span class="muted small">(${candidate.City})</span></h3>`;
    const body = document.createElement("div");
    renderRetailerInsights(body, insights, { showPurchaseHistory: false });
    smartInsightsEl.appendChild(body);
  } catch (e) {
    smartInsightsEl.innerHTML = `<div class="muted small">Failed to load: ${e.message}</div>`;
  }
}

const smartEndCallBtn = document.getElementById("smartEndCallBtn");

async function callSmartCandidate(candidate) {
  document.querySelectorAll(".candidate-card").forEach(c => c.classList.remove("calling"));
  smartCandidatesEl.querySelector(`[data-retailer="${candidate.Retailer_ID}"]`)?.classList.add("calling");
  smartCallingStatus.textContent = `📞 Calling ${candidate.Retailer_Name} (${candidate.City})...`;
  await new Promise(r => setTimeout(r, 900)); // brief "dialling" beat before the call opens, for the demo feel
  try {
    await smartWidget.startWithRetailer(candidate.Retailer_ID, {
      voice_gender: smartGenderSelect.value,
      voice_speaker: smartVoiceSelect.value,
    });
    smartCallingStatus.textContent = `Connected — ${candidate.Retailer_Name}, session ${smartWidget.sessionId.slice(0, 8)}`;
    smartEndCallBtn.disabled = false;
  } catch (e) {
    smartCallingStatus.textContent = `Failed to start call: ${e.message}`;
  }
}

smartEndCallBtn.addEventListener("click", async () => {
  smartEndCallBtn.disabled = true;
  await smartWidget.endCall();
  document.querySelectorAll(".candidate-card").forEach(c => c.classList.remove("calling"));
  smartCallingStatus.textContent = "Call ended.";
});

document.getElementById("smartRefreshBtn").addEventListener("click", loadSmartCandidates);

// ---- Real Phone Call tab: actual Twilio call, polled transcript --------
const realRetailerSelect = document.getElementById("realRetailerSelect");
const realPhoneNumber = document.getElementById("realPhoneNumber");
const recentNumbersEl = document.getElementById("recentNumbers");
const realGenderSelect = document.getElementById("realGenderSelect");
const realCallBtn = document.getElementById("realCallBtn");
const realCallStatus = document.getElementById("realCallStatus");
const realTranscript = document.getElementById("realTranscript");

// Remembered locally (this browser only) so the user doesn't have to
// retype their own test number on every visit -- most-recent-first, used
// both to prefill the field and to populate its dropdown of past numbers.
const RECENT_NUMBERS_KEY = "marico_recent_dial_numbers";

function loadRecentNumbers() {
  try {
    return JSON.parse(localStorage.getItem(RECENT_NUMBERS_KEY) || "[]");
  } catch {
    return [];
  }
}

function renderRecentNumbers() {
  const recent = loadRecentNumbers();
  recentNumbersEl.innerHTML = recent.map(n => `<option value="${n}"></option>`).join("");
  if (recent.length && !realPhoneNumber.value) {
    realPhoneNumber.value = recent[0];
  }
}

function rememberDialedNumber(number) {
  const recent = loadRecentNumbers().filter(n => n !== number);
  recent.unshift(number);
  localStorage.setItem(RECENT_NUMBERS_KEY, JSON.stringify(recent.slice(0, 5)));
  renderRecentNumbers();
}

renderRecentNumbers();
const realStateEls = {
  orderTableBody: document.querySelector("#realOrderTable tbody"),
  orderTotal: document.getElementById("realOrderTotal"),
  confirmedOrderEl: document.getElementById("realConfirmedOrder"),
  flagsEl: document.getElementById("realFlags"),
};

let realPollTimer = null;
let realTurnCount = 0;
let realSessionId = null;
const realEndCallBtn = document.getElementById("realEndCallBtn");

function renderRealTranscript(turns) {
  // Re-render only newly arrived turns rather than the whole list, so
  // polling every few seconds doesn't reset scroll position or flicker.
  for (let i = realTurnCount; i < turns.length; i++) {
    const t = turns[i];
    const div = document.createElement("div");
    div.className = `msg ${t.role}`;
    div.textContent = t.text;
    realTranscript.appendChild(div);
  }
  realTurnCount = turns.length;
  realTranscript.scrollTop = realTranscript.scrollHeight;
}

function stopRealPolling() {
  if (realPollTimer) clearInterval(realPollTimer);
  realPollTimer = null;
}

function startRealPolling(sessionId) {
  stopRealPolling();
  realPollTimer = setInterval(async () => {
    try {
      const res = await fetch(`${API}/api/call/${sessionId}/transcript`);
      if (!res.ok) return; // session not found yet / transiently -- just retry next tick
      const data = await res.json();
      renderRealTranscript(data.turns);
      renderStateInto(realStateEls, data.state);
      const f = data.state.flags || {};
      if (data.state.confirmed_order || f.do_not_call || f.escalation) {
        realCallStatus.textContent = "Call ended.";
        stopRealPolling();
        realEndCallBtn.disabled = true;
      }
    } catch (e) {
      // transient network hiccup on the dev tunnel -- next poll tick retries
    }
  }, 2500);
}

realCallBtn.addEventListener("click", async () => {
  realCallBtn.disabled = true;
  realTranscript.innerHTML = "";
  realTurnCount = 0;
  realCallStatus.textContent = "Dialling...";
  try {
    const res = await fetch(`${API}/api/call/dial`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        retailer_id: realRetailerSelect.value,
        phone_number: realPhoneNumber.value.trim(),
        voice_gender: realGenderSelect.value,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    realSessionId = data.session_id;
    rememberDialedNumber(realPhoneNumber.value.trim());
    realCallStatus.textContent = `Ringing — session ${data.session_id.slice(0, 8)}, call ${data.call_sid.slice(0, 10)}...`;
    startRealPolling(data.session_id);
    realEndCallBtn.disabled = false;
  } catch (e) {
    realCallStatus.textContent = `Failed to place call: ${e.message}`;
  } finally {
    realCallBtn.disabled = false;
  }
});

realEndCallBtn.addEventListener("click", async () => {
  realEndCallBtn.disabled = true;
  stopRealPolling();
  if (realSessionId) {
    try {
      const res = await fetch(`${API}/api/call/${realSessionId}/hangup`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      realCallStatus.textContent = "Call ended.";
    } catch (e) {
      realCallStatus.textContent = `Failed to end call: ${e.message}`;
    }
  }
});

// ---- Cost Dashboard tab: real measured spend + a prediction calculator --
const costTilesEl = document.getElementById("costTiles");
const predictTilesEl = document.getElementById("predictTiles");
const predictCallsPerDayEl = document.getElementById("predictCallsPerDay");
const costBarsEl = document.getElementById("costBars");
const liveSessionsTableEl = document.getElementById("liveSessionsTable");

let lastCostReport = null;

function tile(label, value, hint, accent) {
  return `<div class="tile${accent ? " accent" : ""}"><div class="label">${label}</div><div class="value">${value}</div>${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}

// A session id like "6f3fcf5f-..." means nothing to the people actually
// using this dashboard (GT sales/ops staff, not engineers) -- show who was
// called and when instead; the id itself is still there as a hover tooltip
// for anyone who does need it (e.g. to cross-reference logs).
function callLabel(s) {
  const who = s.retailer_name || s.retailer_id || "Unknown retailer";
  const when = s.started_at
    ? new Date(s.started_at * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })
    : "time unknown";
  return `<span class="call-cell" title="${s.session_id}"><span class="call-who">${who}</span><span class="call-when muted small">${when}</span></span>`;
}

function renderPrediction() {
  if (!lastCostReport) return;
  const callsPerDay = Math.max(1, Number(predictCallsPerDayEl.value) || 0);
  const live = lastCostReport.live;
  const dailyLlm = live.avg_cost_per_call * callsPerDay;
  const dailyAllin = live.avg_allin_cost_per_call * callsPerDay;
  predictTilesEl.innerHTML = [
    tile("Calls / day", callsPerDay.toLocaleString()),
    tile("Predicted daily cost (LLM only)", `$${dailyLlm.toLocaleString(undefined, { maximumFractionDigits: 2 })}`),
    tile("Predicted monthly cost (LLM only)", `$${(dailyLlm * 30).toLocaleString(undefined, { maximumFractionDigits: 2 })}`),
    tile("Predicted daily cost (all-in)", `$${dailyAllin.toLocaleString(undefined, { maximumFractionDigits: 2 })}`, null, true),
    tile("Predicted monthly cost (all-in)", `$${(dailyAllin * 30).toLocaleString(undefined, { maximumFractionDigits: 2 })}`, null, true),
  ].join("");
}
predictCallsPerDayEl.addEventListener("input", renderPrediction);

let costTraderFilter = null;

async function loadCostReport(retailerId = null) {
  costTraderFilter = retailerId;
  costTilesEl.innerHTML = '<div class="muted small">Loading...</div>';
  costBarsEl.innerHTML = "";
  liveSessionsTableEl.innerHTML = '<div class="muted small">Loading...</div>';
  const url = retailerId ? `${API}/api/cost/report?retailer_id=${retailerId}` : `${API}/api/cost/report`;
  const report = await fetch(url).then(r => r.json());
  lastCostReport = report;
  const live = report.live;

  if (!live.total_sessions) {
    costTilesEl.innerHTML = '<div class="muted small">No real sessions recorded yet -- use the other tabs to place a call, then come back here.</div>';
    predictTilesEl.innerHTML = "";
    liveSessionsTableEl.innerHTML = '<div class="muted small">No real sessions recorded yet.</div>';
    return;
  }

  costTilesEl.innerHTML = [
    tile("Real sessions", live.total_sessions, `${live.avg_turns_per_call.toFixed(1)} turns/call avg`),
    tile("Avg LLM cost / call", `$${live.avg_cost_per_call.toFixed(5)}`, null, true),
    tile("Avg speech cost / call", `$${live.avg_speech_cost_per_call.toFixed(5)}`),
    tile("Avg telephony cost / call", `$${live.avg_telephony_cost_estimate.toFixed(5)}`),
    tile("Avg all-in cost / call", `$${live.avg_allin_cost_per_call.toFixed(5)}`, null, true),
    tile("Total LLM spend so far", `$${live.total_cost_usd.toFixed(5)}`),
  ].join("");

  renderPrediction();

  const costBarsHeadingEl = document.getElementById("costBarsHeading");
  if (!retailerId) {
    costBarsHeadingEl.textContent = "Cost per trader";
    const rows = live.by_retailer || [];
    const maxCost = Math.max(...rows.map(r => r.total_cost_usd), 0.00001);
    costBarsEl.innerHTML = rows.map(r => `
      <div class="bar-row" tabindex="0">
        <span class="bar-label">${r.retailer_name || (r.retailer_id === 'unknown' ? 'Unknown retailer' : r.retailer_id)}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${(r.total_cost_usd / maxCost * 100).toFixed(2)}%"></span></span>
        <span class="bar-value">$${r.total_cost_usd.toFixed(5)}</span>
        <span class="bar-tooltip">${r.call_count} calls</span>
      </div>
    `).join("");
  } else {
    costBarsHeadingEl.textContent = "Cost per call (this trader)";
    const maxCost = Math.max(...live.sessions.map(s => s.cost_usd), 0.00001);
    costBarsEl.innerHTML = live.sessions.map(s => `
      <div class="bar-row" tabindex="0">
        <span class="bar-label">${callLabel(s).replace(/<[^>]+>/g, " ").trim()}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${(s.cost_usd / maxCost * 100).toFixed(2)}%"></span></span>
        <span class="bar-value">$${s.cost_usd.toFixed(5)}</span>
        <span class="bar-tooltip">${s.turns} LLM turns · ${s.input_tokens.toLocaleString()} in / ${s.output_tokens.toLocaleString()} out tokens</span>
      </div>
    `).join("");
  }

  if (!retailerId) {
    // Default view: one row per trader, not one per call -- a trader
    // called five times was showing up as five near-identical rows here.
    if (!live.by_retailer || !live.by_retailer.length) {
      liveSessionsTableEl.innerHTML = '<div class="muted small">No real sessions recorded yet -- use the other tabs to place a call, then come back here.</div>';
      return;
    }
    liveSessionsTableEl.innerHTML = [
      '<div class="live-session-row header"><span>Trader</span><span>Calls</span><span>LLM $</span><span>+Speech $</span><span></span></div>',
      ...live.by_retailer.map(r => `
        <div class="live-session-row">
          <span class="call-cell"><span class="call-who">${r.retailer_name || (r.retailer_id === 'unknown' ? 'Unknown retailer' : r.retailer_id)}</span></span>
          <span>${r.call_count}</span>
          <span>$${r.total_cost_usd.toFixed(5)}</span>
          <span>$${r.total_allin_cost_usd.toFixed(5)}</span>
          <button class="view-trader-calls-btn" data-retailer="${r.retailer_id}">View calls</button>
        </div>
      `),
    ].join("");
    liveSessionsTableEl.querySelectorAll(".view-trader-calls-btn").forEach(btn => {
      btn.addEventListener("click", () => loadCostReport(btn.dataset.retailer));
    });
    return;
  }

  // Filtered to one trader: their individual calls, uncapped.
  const backRow = `<button class="back-to-all-btn">← All traders</button>`;
  if (!live.sessions.length) {
    liveSessionsTableEl.innerHTML = backRow + '<div class="muted small">No calls recorded for this trader yet.</div>';
  } else {
    liveSessionsTableEl.innerHTML = [
      backRow,
      '<div class="live-session-row header"><span>Call</span><span>Turns</span><span>LLM $</span><span>+Speech $</span></div>',
      ...live.sessions.map(s => `
        <div class="live-session-row">
          ${callLabel(s)}
          <span>${s.turns}</span>
          <span>$${s.cost_usd.toFixed(5)}</span>
          <span title="LLM + measured TTS chars + estimated STT">$${s.all_in_cost_usd.toFixed(5)}</span>
        </div>
      `),
    ].join("");
  }
  liveSessionsTableEl.querySelector(".back-to-all-btn").addEventListener("click", () => loadCostReport(null));
}

async function viewSessionChat(sessionId, targetEl) {
  targetEl.innerHTML = '<div class="muted small">Loading chat...</div>';
  try {
    const res = await fetch(`${API}/api/call/${sessionId}/transcript`);
    if (!res.ok) {
      targetEl.innerHTML = `<div class="muted small">No chat recorded for this session.</div>`;
      return;
    }
    const data = await res.json();
    if (!data.turns.length) {
      targetEl.innerHTML = '<div class="muted small">This session has no spoken turns recorded.</div>';
      return;
    }
    targetEl.innerHTML = data.turns.map(t => `
      <div class="chat-turn ${t.role}"><span class="role">${t.role}</span>${t.text}</div>
    `).join("");
  } catch (e) {
    targetEl.innerHTML = `<div class="muted small">Failed to load chat: ${e.message}</div>`;
  }
}

document.querySelector('.tab-btn[data-tab="cost"]').addEventListener("click", () => loadCostReport());

// ---- Call Outcomes tab: success rate + order conversion ------------------
const outcomesLiveTilesEl = document.getElementById("outcomesLiveTiles");
const outcomesLiveBarsEl = document.getElementById("outcomesLiveBars");
const outcomesLiveTableEl = document.getElementById("outcomesLiveTable");
const outcomesChatViewerEl = document.getElementById("outcomesChatViewer");

function outcomeTiles(el, s) {
  el.innerHTML = [
    tile("Total calls", s.total_calls),
    tile("Call success rate", s.success_rate === null ? "—" : `${(s.success_rate * 100).toFixed(1)}%`, null, true),
    tile("Order conversion", s.order_conversion_rate === null ? "—" : `${(s.order_conversion_rate * 100).toFixed(1)}%`, `${s.orders_confirmed} of ${s.total_calls} calls`, true),
    tile("Total order value", `₹${s.total_order_value_inr.toLocaleString()}`),
    tile("Technical failures", s.technical_failures),
  ].join("");
}

function outcomeBars(el, s) {
  const max = Math.max(...s.by_outcome.map(o => o.count), 1);
  el.innerHTML = s.by_outcome.map(o => `
    <div class="outcome-bar-row">
      <span class="bar-label">${o.label}</span>
      <span class="bar-track"><span class="bar-fill ${o.outcome}" style="width:${(o.count / max * 100).toFixed(1)}%"></span></span>
      <span class="bar-value">${o.count} (${(o.pct * 100).toFixed(0)}%)</span>
    </div>
  `).join("");
}

async function loadOutcomesReport(retailerId = null) {
  outcomesLiveTilesEl.innerHTML = '<div class="muted small">Loading...</div>';
  const url = retailerId ? `${API}/api/outcomes/report?retailer_id=${retailerId}` : `${API}/api/outcomes/report`;
  const report = await fetch(url).then(r => r.json());
  outcomeTiles(outcomesLiveTilesEl, report.live);
  outcomeBars(outcomesLiveBarsEl, report.live);

  if (!retailerId) {
    // Default view: one row per trader, not one per call.
    if (!report.live.by_retailer || !report.live.by_retailer.length) {
      outcomesLiveTableEl.innerHTML = '<div class="muted small">No real sessions recorded yet.</div>';
      return;
    }
    outcomesLiveTableEl.innerHTML = [
      '<div class="live-session-row header"><span>Trader</span><span>Calls</span><span class="outcome-cell">Last outcome</span><span></span></div>',
      ...report.live.by_retailer.map(r => `
        <div class="live-session-row">
          <span class="call-cell"><span class="call-who">${r.retailer_name || (r.retailer_id === 'unknown' ? 'Unknown retailer' : r.retailer_id)}</span></span>
          <span>${r.call_count}</span>
          <span class="outcome-cell">${r.last_outcome_label}</span>
          <button class="view-trader-calls-btn" data-retailer="${r.retailer_id}">View calls</button>
        </div>
      `),
    ].join("");
    outcomesLiveTableEl.querySelectorAll(".view-trader-calls-btn").forEach(btn => {
      btn.addEventListener("click", () => loadOutcomesReport(btn.dataset.retailer));
    });
    return;
  }

  // Filtered to one trader: their individual calls, uncapped.
  const backRow = `<button class="back-to-all-btn">← All traders</button>`;
  if (!report.live.sessions.length) {
    outcomesLiveTableEl.innerHTML = backRow + '<div class="muted small">No calls recorded for this trader yet.</div>';
  } else {
    outcomesLiveTableEl.innerHTML = [
      backRow,
      '<div class="live-session-row header"><span>Call</span><span>Turns</span><span class="outcome-cell">Outcome</span><span></span></div>',
      ...report.live.sessions.map(s => `
        <div class="live-session-row">
          ${callLabel(s)}
          <span>${s.turns}</span>
          <span class="outcome-cell">${s.outcome_label}</span>
          <button class="view-chat-btn" data-session="${s.session_id}">View chat</button>
        </div>
      `),
    ].join("");
    outcomesLiveTableEl.querySelectorAll(".view-chat-btn").forEach(btn => {
      btn.addEventListener("click", () => viewSessionChat(btn.dataset.session, outcomesChatViewerEl));
    });
  }
  outcomesLiveTableEl.querySelector(".back-to-all-btn").addEventListener("click", () => loadOutcomesReport(null));
}

document.querySelector('.tab-btn[data-tab="outcomes"]').addEventListener("click", () => loadOutcomesReport());

// ---- Shared: retailer purchase history + recommender output -------------
// Used by both the Smart Dialer tab (before placing a call) and the
// Traders tab (browsing any trader, called or not) -- same "why" the
// recommender/cross-sell engine actually used (see main.py's
// /api/retailers/{id}/insights), not just the bare product list.
function renderRetailerInsights(container, insights, { showPurchaseHistory = true } = {}) {
  const ph = insights.purchase_history.slice(0, 8);
  container.innerHTML = `
    ${showPurchaseHistory ? `
    <h4>Purchase history</h4>
    ${ph.length ? `
      <div class="insights-row header"><span>Product</span><span>Last order</span><span>Avg/mo</span><span>Days since</span></div>
      ${ph.map(h => `
        <div class="insights-row">
          <span>${h.Product_Name} <span class="muted small">(${h.Pack_Size})</span></span>
          <span>${h.Last_Order_Quantity_Units} ${h.Selling_Unit}</span>
          <span>${h.Average_Monthly_Quantity_Units}</span>
          <span>${h.Days_Since_Last_Order}d ago</span>
        </div>
      `).join("")}
    ` : '<div class="muted small">No purchase history on file.</div>'}
    ` : ""}

    <h4>Recommended for this call <span class="muted small">(why)</span></h4>
    ${insights.recommendations.length ? `
      <ul class="why-list">${insights.recommendations.map(r => `<li><b>${r.Product_Name}</b> <span class="muted small">(${r.Pack_Size})</span> — ${r.why}</li>`).join("")}</ul>
    ` : '<div class="muted small">No recommendation -- no purchase history to base one on.</div>'}

    <h4>Cross-sell opportunity <span class="muted small">(why)</span></h4>
    ${insights.cross_sell.length ? `
      <ul class="why-list">${insights.cross_sell.map(r => `<li><b>${r.Product_Name}</b> <span class="muted small">(${r.Pack_Size})</span> — ${r.why}</li>`).join("")}</ul>
    ` : '<div class="muted small">No cross-sell opportunity found for this trader\'s basket.</div>'}
  `;
}

function ordersSectionHtml(orders) {
  if (!orders.length) {
    return '<h4>Items sold (confirmed orders)</h4><div class="muted small">No confirmed orders yet.</div>';
  }
  const rows = orders.flatMap(o => o.items.map(it => ({ ...it, created_at: o.created_at })));
  if (!rows.length) {
    return '<h4>Items sold (confirmed orders)</h4><div class="muted small">No confirmed orders yet.</div>';
  }
  // One row per product, not one per order -- the same SKU confirmed
  // across many separate calls was showing up as a near-identical row
  // every time.
  const bySkuId = {};
  for (const it of rows) {
    const g = bySkuId[it.sku_id] || (bySkuId[it.sku_id] = {
      product_name: it.product_name, pack_size: it.pack_size, selling_unit: it.selling_unit,
      total_qty: 0, total_value: 0, order_count: 0, last_ordered_at: it.created_at,
    });
    g.total_qty += it.quantity;
    g.total_value += it.line_value_inr;
    g.order_count += 1;
    if (it.created_at > g.last_ordered_at) g.last_ordered_at = it.created_at;
  }
  const grouped = Object.values(bySkuId).sort((a, b) => b.total_value - a.total_value);
  return `
    <h4>Items sold (confirmed orders)</h4>
    <div class="insights-row header"><span>Product</span><span>Total qty</span><span>Total ₹</span><span>Last ordered</span></div>
    ${grouped.map(g => `
      <div class="insights-row">
        <span>${g.product_name} <span class="muted small">(${g.pack_size})</span></span>
        <span>${g.total_qty} ${g.selling_unit} <span class="muted small">(${g.order_count}×)</span></span>
        <span>₹${g.total_value.toLocaleString()}</span>
        <span>${new Date(g.last_ordered_at).toLocaleDateString(undefined, { month: "short", day: "numeric" })}</span>
      </div>
    `).join("")}
  `;
}

// ---- Traders tab: every trader, pick one to see history + recommender ---
const tradersTableEl = document.getElementById("tradersTable");
const traderDetailEl = document.getElementById("traderDetail");

async function loadTraders() {
  tradersTableEl.innerHTML = '<div class="muted small">Loading...</div>';
  const [retailers, outcomes] = await Promise.all([
    fetch(`${API}/api/retailers`).then(r => r.json()),
    fetch(`${API}/api/outcomes/report`).then(r => r.json()),
  ]);
  const statsByRetailer = {};
  (outcomes.live.by_retailer || []).forEach(r => { statsByRetailer[r.retailer_id] = r; });

  tradersTableEl.innerHTML = [
    '<div class="trader-row header"><span>Trader</span><span>City</span><span>Calls</span><span>Orders</span><span>Order value</span><span></span></div>',
    ...retailers.map(r => {
      const s = statsByRetailer[r.Retailer_ID];
      return `
        <div class="trader-row">
          <span>${r.Retailer_Name}</span>
          <span class="muted small">${r.City}</span>
          <span>${s ? s.call_count : 0}</span>
          <span>${s ? s.orders_confirmed : 0}</span>
          <span>${s ? "₹" + s.total_order_value_inr.toLocaleString() : "—"}</span>
          <button class="view-trader-btn" data-retailer="${r.Retailer_ID}">View</button>
        </div>
      `;
    }),
  ].join("");
  tradersTableEl.querySelectorAll(".view-trader-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      tradersTableEl.querySelectorAll(".trader-row").forEach(row => row.classList.remove("selected"));
      btn.closest(".trader-row").classList.add("selected");
      showTraderDetail(btn.dataset.retailer);
    });
  });
}

async function showTraderDetail(retailerId) {
  traderDetailEl.innerHTML = '<div class="muted small">Loading...</div>';
  try {
    const [insights, orders] = await Promise.all([
      fetch(`${API}/api/retailers/${retailerId}/insights`).then(r => r.json()),
      fetch(`${API}/api/retailers/${retailerId}/orders`).then(r => r.json()),
    ]);
    traderDetailEl.innerHTML = `<h3>${insights.retailer.Retailer_Name} <span class="muted small">(${insights.retailer.City}, ${insights.retailer.Preferred_Language})</span></h3>`;
    const insightsBody = document.createElement("div");
    renderRetailerInsights(insightsBody, insights);
    traderDetailEl.appendChild(insightsBody);
    const ordersBody = document.createElement("div");
    ordersBody.innerHTML = ordersSectionHtml(orders);
    traderDetailEl.appendChild(ordersBody);
  } catch (e) {
    traderDetailEl.innerHTML = `<div class="muted small">Failed to load: ${e.message}</div>`;
  }
}

document.querySelector('.tab-btn[data-tab="traders"]').addEventListener("click", loadTraders);

// ---- Shared init --------------------------------------------------------
async function init() {
  const retailers = await fetch(`${API}/api/retailers`).then(r => r.json());
  const retailerOptions = retailers
    .map(r => `<option value="${r.Retailer_ID}">${r.Retailer_ID} — ${r.Retailer_Name} (${r.City}, ${r.Preferred_Language})</option>`)
    .join("");
  retailerSelect.innerHTML = retailerOptions;
  realRetailerSelect.innerHTML = retailerOptions;

  const scenarios = await fetch(`${API}/api/scenarios`).then(r => r.json());
  scenarioSelect.innerHTML = scenarios
    .map(s => `<option value="${encodeURIComponent(s.Retailer_Statement_or_Setup)}">${s.Scenario_ID} — ${s.Scenario_Name}</option>`)
    .join("");

  const options = await fetch(`${API}/api/options`).then(r => r.json());
  modelSelect.innerHTML = options.llm_models
    .map(m => `<option value="${m.id}" ${m.configured ? "" : "disabled"}>${m.label}${m.configured ? "" : " (not configured)"}</option>`)
    .join("");
  voiceCatalog = options.voices;
  renderVoiceOptions(genderSelect, voiceSelect);
  renderVoiceOptions(smartGenderSelect, smartVoiceSelect);

  loadSmartCandidates();
}

// Shared by every gender/voice <select> pair (Demo and Smart Dialer tabs use
// our own named Sarvam voices; the Real Phone Call tab only exposes
// gender, since Twilio's <Say> has no equivalent named-speaker catalogue).
function renderVoiceOptions(genderEl, voiceEl) {
  const speakers = voiceCatalog[genderEl.value] || [];
  voiceEl.innerHTML = speakers.map(v => `<option value="${v}">${v}</option>`).join("");
}
genderSelect.addEventListener("change", () => renderVoiceOptions(genderSelect, voiceSelect));
smartGenderSelect.addEventListener("change", () => renderVoiceOptions(smartGenderSelect, smartVoiceSelect));

init();
