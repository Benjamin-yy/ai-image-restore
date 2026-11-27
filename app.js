// AI 图像修复 — runs Real-ESRGAN in the browser with ONNX Runtime Web
const $ = (id) => document.getElementById(id);
const MODELS = { fast: 'models/fast.onnx', quality: 'models/quality.onnx' };
const TILE = { fast: 256, quality: 128 };   // input tile size
const PAD = 12;                              // overlap to hide seams
const MAX_IN = 2048;                         // cap longest input side
const sessions = {};
let srcImg = null, resultURL = null, busy = false;

const ortOK = typeof ort !== 'undefined';
if (ortOK) {
  ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
}

const hasWebGPU = !!navigator.gpu;
const status = (t) => ($('status').textContent = t);
const progress = (p) => ($('bar').firstElementChild.style.width = (p * 100).toFixed(1) + '%');
if (!ortOK) status('推理引擎加载失败，请刷新页面重试。'); else status(hasWebGPU ? '已就绪（WebGPU 加速）。请上传图片。' : '已就绪（WebAssembly，速度较慢；用最新版 Chrome/Edge 可开启 WebGPU 加速）。请上传图片。');

async function getSession(mode) {
  if (sessions[mode]) return sessions[mode];
  status(`正在下载模型（${mode === 'fast' ? '约 5MB' : '约 67MB'}，只需一次）…`);
  const resp = await fetch(MODELS[mode]);
  const total = +resp.headers.get('content-length') || 0;
  const reader = resp.body.getReader(); const chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; if (total) progress(got / total); }
  const buf = new Uint8Array(got); let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; }
  const providers = hasWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
  try { sessions[mode] = await ort.InferenceSession.create(buf, { executionProviders: providers }); }
  catch (e) { console.warn('WebGPU failed, fallback to wasm', e); sessions[mode] = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] }); }
  return sessions[mode];
}

function loadFile(f) {
  if (!f) return; if (f.type && !f.type.startsWith('image/')) { status('这不是图片文件。'); return; }
  const img = new Image();
  $('fname').innerHTML = '<small>' + f.name + '</small>';
  img.onload = () => { srcImg = img; $('go').disabled = false; $('dl').disabled = true; status(`已选择：${f.name}（${img.width}×${img.height}）。点击“开始修复”。`); progress(0); };
  img.onerror = () => status('无法读取这张图片（HEIC 等格式请先转成 JPG）。');
  img.src = URL.createObjectURL(f);
}

async function run() {
  if (!srcImg || busy) return; if (!ortOK) { status('推理引擎加载失败，请刷新页面重试。'); return; } busy = true; $('go').disabled = true; $('dl').disabled = true;
  try {
    const mode = $('mode').value, outScale = +$('scale').value;
    const session = await getSession(mode);
    // input canvas (cap size)
    let w = srcImg.width, h = srcImg.height; const k = Math.min(1, MAX_IN / Math.max(w, h));
    w = Math.round(w * k); h = Math.round(h * k);
    const inC = document.createElement('canvas'); inC.width = w; inC.height = h;
    const ictx = inC.getContext('2d'); ictx.drawImage(srcImg, 0, 0, w, h);
    const src = ictx.getImageData(0, 0, w, h).data;
    const outC = document.createElement('canvas'); outC.width = w * 4; outC.height = h * 4;
    const octx = outC.getContext('2d');
    const T = TILE[mode], nx = Math.ceil(w / T), ny = Math.ceil(h / T), N = nx * ny;
    const t0 = performance.now(); let done = 0;
    for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) {
      const x0 = tx * T, y0 = ty * T, x1 = Math.min(x0 + T, w), y1 = Math.min(y0 + T, h);
      const px0 = Math.max(x0 - PAD, 0), py0 = Math.max(y0 - PAD, 0), px1 = Math.min(x1 + PAD, w), py1 = Math.min(y1 + PAD, h);
      const tw = px1 - px0, th = py1 - py0, plane = tw * th;
      const data = new Float32Array(3 * plane);
      for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
        const si = ((py0 + y) * w + (px0 + x)) * 4, di = y * tw + x;
        data[di] = src[si] / 255; data[plane + di] = src[si + 1] / 255; data[2 * plane + di] = src[si + 2] / 255;
      }
      const res = await session.run({ input: new ort.Tensor('float32', data, [1, 3, th, tw]) });
      const out = res.output.data, OW = tw * 4, OH = th * 4, op = OW * OH;
      // crop padding
      const cx = (x0 - px0) * 4, cy = (y0 - py0) * 4, cw = (x1 - x0) * 4, ch = (y1 - y0) * 4;
      const id = octx.createImageData(cw, ch), d = id.data;
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
        const s = (cy + y) * OW + (cx + x), di = (y * cw + x) * 4;
        d[di] = clamp(out[s]); d[di + 1] = clamp(out[op + s]); d[di + 2] = clamp(out[2 * op + s]); d[di + 3] = 255;
      }
      octx.putImageData(id, x0 * 4, y0 * 4);
      done++; progress(done / N);
      const el = (performance.now() - t0) / 1000;
      status(`修复中… ${done}/${N} 块，已用 ${el.toFixed(1)} 秒，预计还需 ${(el / done * (N - done)).toFixed(0)} 秒`);
      await new Promise(r => setTimeout(r));
    }
    // final size: outScale relative to ORIGINAL image
    const fw = Math.round(srcImg.width * outScale), fh = Math.round(srcImg.height * outScale);
    let finalC = outC;
    if (fw !== outC.width) { finalC = document.createElement('canvas'); finalC.width = fw; finalC.height = fh;
      const fc = finalC.getContext('2d'); fc.imageSmoothingQuality = 'high'; fc.drawImage(outC, 0, 0, fw, fh); }
    const blob = await new Promise(r => finalC.toBlob(r, 'image/png'));
    if (resultURL) URL.revokeObjectURL(resultURL); resultURL = URL.createObjectURL(blob);
    show(srcImg.src, resultURL);
    status(`完成！用时 ${((performance.now() - t0) / 1000).toFixed(1)} 秒，输出 ${fw}×${fh}。`);
    $('dl').disabled = false;
  } catch (e) { console.error(e); status('出错了：' + (e.message || e) + '。可以换“快速”模式或更小的图片再试。'); }
  busy = false; $('go').disabled = false;
}
const clamp = (v) => (v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255));

function show(beforeSrc, afterSrc) {
  $('result').hidden = false; $('after').src = afterSrc; $('before').src = beforeSrc;
  $('after').onload = () => { $('before').style.width = $('cmp').clientWidth + 'px'; $('before').style.height = 'auto'; };
  setSplit(0.5); $('result').scrollIntoView({ behavior: 'smooth' });
}
function setSplit(f) { f = Math.max(0, Math.min(1, f)); $('beforeWrap').style.width = f * 100 + '%'; $('line').style.left = f * 100 + '%'; }
const cmp = $('cmp'); let drag = false;
const pos = (e) => { const r = cmp.getBoundingClientRect(); setSplit(((e.touches ? e.touches[0].clientX : e.clientX) - r.left) / r.width); };
cmp.addEventListener('pointerdown', (e) => { drag = true; pos(e); });
addEventListener('pointermove', (e) => drag && pos(e)); addEventListener('pointerup', () => (drag = false));
addEventListener('resize', () => { $('before').style.width = cmp.clientWidth + 'px'; });

const drop = $('drop');
$('file').addEventListener('change', (e) => loadFile(e.target.files[0]));
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); loadFile(e.dataTransfer.files[0]); };
addEventListener('paste', (e) => { const f = [...e.clipboardData.files][0]; if (f) loadFile(f); });
$('go').onclick = run;
$('sample').onclick = async () => { const b = await (await fetch('sample.jpg')).blob(); loadFile(new File([b], 'sample.jpg', { type: 'image/jpeg' })); };
$('dl').onclick = () => { const a = document.createElement('a'); a.href = resultURL; a.download = 'restored.png'; a.click(); };
