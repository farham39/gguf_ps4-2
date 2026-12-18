/* PS4 LLM Studio - web client (no external dependencies, works offline) */
'use strict';

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const LS_KEY = 'ps4llm.v1';

const state = {
  models: [],
  model: null,
  messages: [],          // {role, content}
  streaming: false,
  abort: null,
  loaded: null,
  stats: { prompt: 0, completion: 0, ms: 0 },
};

const settings = {
  temp: 0.7,
  top_p: 0.95,
  max_tokens: 256,
  system: '',
};

/* ------------------------------------------------------------ storage */

function loadState() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved.messages && Array.isArray(saved.messages)) state.messages = saved.messages;
    if (saved.model) state.model = saved.model;
    if (saved.settings) Object.assign(settings, saved.settings);
  } catch (_) {}
}

function saveState() {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify({
      messages: state.messages.slice(-60),
      model: state.model,
      settings,
    }));
  } catch (_) {}
}

/* ------------------------------------------------------------ helpers */

function toast(msg, ms = 2600) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), ms);
}

function fmtSize(bytes) {
  if (!bytes || bytes < 0) return '';
  const gb = bytes / (1024 ** 3);
  if (gb >= 1) return gb.toFixed(2) + ' GB';
  return (bytes / (1024 ** 2)).toFixed(0) + ' MB';
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

function inlineMd(text) {
  let t = escapeHtml(text);
  t = t.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  t = t.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  t = t.replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<i>$2</i>');
  t = t.replace(/^#{1,6}\s+(.+)$/gm, '<b>$1</b>');
  t = t.replace(/^---+$/gm, '<hr>');
  return t;
}

function mdToHtml(src) {
  const parts = String(src).split('```');
  let out = '';
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      let code = parts[i];
      const nl = code.indexOf('\n');
      if (nl >= 0 && /^[\w+#.\- ]*$/.test(code.slice(0, nl).trim())) code = code.slice(nl + 1);
      out += '<pre><code>' + escapeHtml(code.replace(/\n$/, '')) + '</code></pre>';
    } else {
      out += inlineMd(parts[i]);
    }
  }
  return out;
}

/* ------------------------------------------------------------ rendering */

function renderModels() {
  const box = $('#modelList');
  if (!state.models.length) {
    box.innerHTML = '<div class="muted">هیچ فایل .gguf پیدا نشد.<br>یک مدل آپلود کنید.</div>';
    return;
  }
  box.innerHTML = '';
  for (const m of state.models) {
    const el = document.createElement('div');
    el.className = 'model' + (m.id === state.model ? ' active' : '');
    el.innerHTML =
      '<div><div class="nm"></div><div class="sz"></div></div>' +
      '<span class="tag"></span>';
    el.querySelector('.nm').textContent = m.name || m.id;
    el.querySelector('.sz').textContent = fmtSize(m.size);
    el.querySelector('.tag').textContent = m.quant || '';
    el.onclick = () => selectModel(m.id);
    box.appendChild(el);
  }
}

function selectModel(id) {
  state.model = id;
  saveState();
  renderModels();
  $('#ctxChip').textContent = id || '—';
  toast('مدل انتخاب شد: ' + id);
}

function renderChat() {
  const chat = $('#chat');
  chat.querySelectorAll('.msg').forEach((n) => n.remove());
  const welcome = $('#welcome');
  welcome.style.display = state.messages.length ? 'none' : 'block';

  for (const m of state.messages) {
    chat.appendChild(makeBubble(m.role, m.content));
  }
  scrollDown();
}

function makeBubble(role, text) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
  const av = document.createElement('div');
  av.className = 'avatar';
  av.textContent = role === 'user' ? 'شما' : 'AI';
  av.style.fontSize = '10px';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.dataset.raw = text || '';
  bubble.innerHTML = mdToHtml(text || '');
  wrap.appendChild(av);
  wrap.appendChild(bubble);
  return wrap;
}

function scrollDown(force) {
  const chat = $('#chat');
  const near = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 220;
  if (force || near) chat.scrollTop = chat.scrollHeight;
}

function setStatus(kind, text) {
  const dot = $('#statusDot');
  dot.className = 'dot ' + (kind || '');
  $('#statusText').textContent = text;
}

/* ------------------------------------------------------------ api */

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.status + ' ' + res.statusText;
    try { const j = await res.json(); msg = j.error?.message || j.error || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res;
}

async function refreshModels() {
  try {
    const res = await api('/api/models');
    const data = await res.json();
    state.models = data.models || [];
    if (!state.model && state.models.length) state.model = state.models[0].id;
    if (state.model && !state.models.some((m) => m.id === state.model) && state.models.length) {
      state.model = state.models[0].id;
    }
    renderModels();
    $('#ctxChip').textContent = state.model || '—';
  } catch (e) {
    toast('خطا در خواندن مدل‌ها: ' + e.message);
  }
}

async function refreshGpu() {
  try {
    const res = await api('/api/gpu');
    const g = await res.json();
    const el = $('#gpuStatus');
    el.textContent = g.status || 'وضعیت نامشخص';
    el.style.color = g.selftest_passed ? 'var(--ok)' : (g.available ? '' : 'var(--muted)');
    $('#gpuKernels').textContent = g.kernel_set ? 'کرنل: ' + g.kernel_set : '';
    const ml = $('#gpuModel');
    if (g.model_busy) {
      ml.textContent = 'مدل مشغول پردازش است…';
    } else if (g.model_on_gpu) {
      const tps = g.last_tok_per_sec > 0 ? (' • ' + g.last_tok_per_sec.toFixed(2) + ' tok/s') : '';
      const kind = g.ops_reference ? 'مرجع CPU (شبیه‌سازی)' : 'GCN GPU';
      const f16 = g.weights_f16 ? ' • وزن‌ها F16' : '';
      ml.textContent = 'مدل روی ' + kind + ': ' + g.model_layers + ' لایه • ctx ' +
        g.model_ctx + f16 + tps;
    } else {
      ml.textContent = g.available ? 'مدل فعال روی llama.cpp (CPU)' : '';
    }
  } catch (e) {
    $('#gpuStatus').textContent = 'خطا در خواندن وضعیت GPU: ' + e.message;
  }
}

async function pollHealth() {
  /* While a reply is streaming, avoid piling up extra /health requests that
     would each wait for the single inference slot on the console. */
  if (state.streaming) return;
  try {
    const res = await api('/health');
    const h = await res.json();
    state.loaded = h.model || null;
    $('#backend').textContent = 'backend: ' + (h.backend || '?');
    if (!state.streaming) {
      if (h.model) setStatus('ok', 'آماده — ' + h.model);
      else setStatus('ok', 'آماده (مدلی بارگذاری نشده)');
    }
  } catch (_) {
    if (!state.streaming) setStatus('err', 'قطع ارتباط با کنسول');
  }
}

/* ------------------------------------------------------------ chat */

async function sendMessage() {
  if (state.streaming) return;
  const input = $('#input');
  const text = input.value.trim();
  if (!text) return;

  if (!state.model) { toast('اول یک مدل انتخاب کنید'); return; }

  input.value = '';
  autoGrow(input);

  state.messages.push({ role: 'user', content: text });
  renderChat();

  const botMsg = { role: 'assistant', content: '' };
  state.messages.push(botMsg);
  const node = makeBubble('assistant', '');
  $('#chat').appendChild(node);
  $('#welcome').style.display = 'none';
  const bubble = node.querySelector('.bubble');
  scrollDown(true);

  state.streaming = true;
  state.abort = new AbortController();
  const sendBtn = $('#send');
  sendBtn.classList.add('stop');
  $('#sendIcon').textContent = '■';
  setStatus('busy', 'در حال تولید…');
  const t0 = performance.now();
  let firstToken = 0;
  let usage = null;

  const payload = {
    model: state.model,
    stream: true,
    temperature: settings.temp,
    top_p: settings.top_p,
    max_tokens: settings.max_tokens,
    messages: [],
  };
  if (settings.system && settings.system.trim()) {
    payload.messages.push({ role: 'system', content: settings.system.trim() });
  }
  for (const m of state.messages) {
    if (m === botMsg) continue;
    if (m.role === 'system') continue;
    payload.messages.push({ role: m.role, content: m.content });
  }

  const paint = () => {
    bubble.innerHTML = mdToHtml(botMsg.content) + '<span class="cursor"></span>';
    scrollDown();
  };

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: state.abort.signal,
    });
    if (!res.ok) {
      let msg = res.status + ' ' + res.statusText;
      try { const j = await res.json(); msg = j.error?.message || msg; } catch (_) {}
      throw new Error(msg);
    }
    if (!res.body) throw new Error('streaming not supported by this browser');

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let done = false;

    while (!done) {
      const { value, done: rd } = await reader.read();
      if (rd) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        for (const line of chunk.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') { done = true; break; }
          try {
            const j = JSON.parse(data);
            const delta = j.choices && j.choices[0] && j.choices[0].delta;
            if (delta && delta.content) {
              if (!firstToken) firstToken = performance.now();
              botMsg.content += delta.content;
              paint();
            }
            if (j.usage) usage = j.usage;
          } catch (_) { /* ignore keep-alives */ }
        }
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      if (!botMsg.content) botMsg.content = '_(متوقف شد)_';
    } else {
      botMsg.content = botMsg.content || ('⚠️ خطا: ' + e.message);
    }
  } finally {
    state.streaming = false;
    state.abort = null;
    sendBtn.classList.remove('stop');
    $('#sendIcon').textContent = '➤';
    bubble.innerHTML = mdToHtml(botMsg.content) || '<span class="muted">(پاسخ خالی)</span>';
    if (!botMsg.content) state.messages.pop();
    saveState();
    scrollDown();
    setStatus('ok', 'آماده — ' + (state.model || ''));

    const ms = performance.now() - t0;
    const completion = usage?.completion_tokens ?? null;
    const prompt = usage?.prompt_tokens ?? null;
    state.stats = { prompt: prompt || 0, completion: completion || 0, ms };
    $('#tokInfo').textContent = completion
      ? `توکن: ${prompt} ورودی / ${completion} خروجی`
      : '';
    if (completion && ms > 0) {
      $('#speedInfo').textContent = (completion / (ms / 1000)).toFixed(1) + ' tok/s';
    } else if (ms > 0 && firstToken) {
      $('#speedInfo').textContent = ((performance.now() - firstToken) / 1000).toFixed(1) + 's';
    }
    refreshGpu();
  }
}

function stopGeneration() {
  if (state.abort) state.abort.abort();
}

/* ------------------------------------------------------------ upload */

function uploadFile(file) {
  if (!file) return;
  if (!/\.gguf$/i.test(file.name)) { toast('فقط فایل .gguf مجاز است'); return; }

  const bar = $('#upBar');
  const barBox = bar.parentElement;
  const info = $('#upInfo');
  barBox.classList.add('on');
  bar.style.width = '0%';
  info.textContent = 'آپلود ' + file.name + ' …';

  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload?name=' + encodeURIComponent(file.name));
  xhr.setRequestHeader('Content-Type', 'application/octet-stream');
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const pct = (e.loaded / e.total) * 100;
    bar.style.width = pct.toFixed(1) + '%';
    info.textContent = `آپلود ${pct.toFixed(0)}% — ${fmtSize(e.loaded)} / ${fmtSize(e.total)}`;
  };
  xhr.onload = async () => {
    barBox.classList.remove('on');
    if (xhr.status >= 200 && xhr.status < 300) {
      info.textContent = 'آپلود کامل شد ✔';
      toast('مدل اضافه شد');
      await refreshModels();
    } else {
      info.textContent = 'خطا در آپلود';
      toast('آپلود ناموفق: ' + xhr.status);
    }
  };
  xhr.onerror = () => {
    barBox.classList.remove('on');
    info.textContent = 'خطای شبکه';
    toast('آپلود ناموفق');
  };
  xhr.send(file);
}

/* ------------------------------------------------------------ ui wiring */

function autoGrow(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 180) + 'px';
}

function bindSettings() {
  const temp = $('#temp'), topp = $('#topp'), maxTok = $('#maxTok'), sys = $('#sysPrompt');

  temp.value = settings.temp;
  topp.value = settings.top_p;
  maxTok.value = settings.max_tokens;
  sys.value = settings.system;

  const sync = () => {
    settings.temp = parseFloat(temp.value);
    settings.top_p = parseFloat(topp.value);
    settings.max_tokens = parseInt(maxTok.value, 10);
    settings.system = sys.value;
    $('#tempOut').textContent = settings.temp.toFixed(2);
    $('#toppOut').textContent = settings.top_p.toFixed(2);
    $('#maxOut').textContent = settings.max_tokens;
    saveState();
  };

  [temp, topp, maxTok].forEach((el) => el.addEventListener('input', sync));
  sys.addEventListener('input', sync);
  sync();
}

function bind() {
  const input = $('#input');

  $('#send').onclick = () => (state.streaming ? stopGeneration() : sendMessage());

  input.addEventListener('input', () => autoGrow(input));
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!state.streaming) sendMessage();
    }
  });

  $('#clearChat').onclick = () => {
    if (state.streaming) return;
    state.messages = [];
    renderChat();
    $('#tokInfo').textContent = '';
    $('#speedInfo').textContent = '';
    saveState();
    toast('گفتگوی جدید');
  };

  $('#refreshModels').onclick = () => { refreshModels(); toast('بازخوانی شد'); };

  $('#gpuSelftest').onclick = async () => {
    const btn = $('#gpuSelftest');
    btn.disabled = true;
    toast('تست GPU در حال اجراست…', 6000);
    try {
      const res = await api('/api/gpu/selftest', { method: 'POST' });
      const g = await res.json();
      toast(g.ok ? '✅ تست GPU موفق بود' : '❌ تست GPU ناموفق: ' + (g.detail || 'خطای نامشخص'), 7000);
      await refreshGpu();
    } catch (e) {
      toast('خطا در تست GPU: ' + e.message);
    } finally {
      btn.disabled = false;
    }
  };

  $('#gpuBench').onclick = async () => {
    const btn = $('#gpuBench');
    btn.disabled = true;
    toast('بنچمارک GPU در حال اجراست…', 6000);
    try {
      const res = await api('/api/gpu/bench', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prefill: 16, decode: 8 }),
      });
      const g = await res.json();
      if (g.ok) {
        $('#gpuBenchOut').textContent = 'بنچ (' + g.backend + '): پیش‌پرکردن ' +
          g.prefill_tok_per_sec.toFixed(2) + ' tok/s • تولید ' +
          g.decode_tok_per_sec.toFixed(2) + ' tok/s';
        toast('✅ بنچمارک انجام شد');
      } else {
        $('#gpuBenchOut').textContent = '';
        toast('❌ بنچمارک ناموفق: ' + (g.error || 'خطای نامشخص'), 7000);
      }
      await refreshGpu();
    } catch (e) {
      toast('خطا در بنچمارک: ' + e.message);
    } finally {
      btn.disabled = false;
    }
  };

  $('#copyEndpoint').onclick = async () => {
    const txt = location.origin + '/v1';
    try {
      await navigator.clipboard.writeText(txt);
      toast('کپی شد: ' + txt);
    } catch (_) {
      toast(txt);
    }
  };

  const side = $('#side');
  $('#toggleSide').onclick = () => side.classList.toggle('open');
  $('#chat').addEventListener('click', () => side.classList.remove('open'));

  const fileInput = $('#fileInput');
  const drop = $('#dropZone');
  fileInput.onchange = () => uploadFile(fileInput.files[0]);
  ['dragenter', 'dragover'].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) uploadFile(f);
  });
}

/* ------------------------------------------------------------ boot */

async function boot() {
  loadState();
  bind();
  bindSettings();
  $('#endpoint').textContent = location.origin + '/v1';
  renderChat();
  await refreshModels();
  await refreshGpu();
  await pollHealth();
  setInterval(pollHealth, 5000);
}

boot();
