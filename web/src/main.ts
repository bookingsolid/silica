import './style.css';
import { runLiveBenchmark } from './bench/benchmarks';
import { SilicaRenderer } from './gpu/engine';
import { describeMemoryRegion } from './gpu/hilbert';
import { DemoMeta, REG_NAMES, SilicaClient } from './wasm/silica';

async function boot(): Promise<void> {
  const app = document.getElementById('app')!;
  app.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:#d9a75a;letter-spacing:0.15em;">INITIALIZING SILICA RV32IM + WEBGPU ENGINE...</div>`;

  const wasmUrl = './silica_wasm.wasm';
  const vm = await SilicaClient.create(wasmUrl);
  const demos = vm.getDemos();

  app.innerHTML = buildLayoutHTML(demos, vm.wasmBytes);

  const waferCanvas = document.getElementById('wafer-canvas') as HTMLCanvasElement;
  const mmioCanvas = document.getElementById('mmio-canvas') as HTMLCanvasElement;
  const mmioCtx = mmioCanvas.getContext('2d')!;
  const mmioImageData = mmioCtx.createImageData(128, 128);

  const renderer = await SilicaRenderer.create(waferCanvas);

  // Update GPU backend status badge
  const gpuPill = document.getElementById('gpu-pill')!;
  if (renderer.backend === 'webgpu') {
    gpuPill.textContent = 'WEBGPU ACTIVE';
    gpuPill.classList.add('gpu-ok');
  } else {
    gpuPill.textContent = 'CANVAS 2D FALLBACK';
    gpuPill.classList.add('gpu-fallback');
  }

  // UI element references
  const demoSelect = document.getElementById('demo-select') as HTMLSelectElement;
  const demoSubtitle = document.getElementById('demo-subtitle')!;
  const btnHilbert = document.getElementById('btn-hilbert')!;
  const btnLinear = document.getElementById('btn-linear')!;
  const btn2D = document.getElementById('btn-2d')!;
  const btn3D = document.getElementById('btn-3d')!;
  const btnResetCam = document.getElementById('btn-reset-cam')!;
  const btnFault = document.getElementById('btn-fault')!;
  const btnElf = document.getElementById('btn-elf')!;
  const elfInput = document.getElementById('elf-input') as HTMLInputElement;
  const btnBench = document.getElementById('btn-bench')!;
  const btnMobileDock = document.getElementById('btn-mobile-dock')!;
  const dockEl = document.getElementById('inspector-dock')!;

  const btnReset = document.getElementById('btn-reset')!;
  const btnStepBack = document.getElementById('btn-step-back')!;
  const btnPlay = document.getElementById('btn-play')!;
  const btnStepFwd = document.getElementById('btn-step-fwd')!;
  const speedSelect = document.getElementById('speed-select') as HTMLSelectElement;
  const cycleSlider = document.getElementById('cycle-slider') as HTMLInputElement;
  const cycleReadout = document.getElementById('cycle-readout')!;
  const statusBadge = document.getElementById('status-badge')!;

  const hoverTip = document.getElementById('hover-tip')!;
  const toast = document.getElementById('toast')!;

  const disasmBox = document.getElementById('disasm-box')!;
  const regsGrid = document.getElementById('regs-grid')!;
  const cacheHitPct = document.getElementById('cache-hit-pct')!;
  const cacheBarFill = document.getElementById('cache-bar-fill')!;
  const cacheHitsEl = document.getElementById('cache-hits')!;
  const cacheMissesEl = document.getElementById('cache-misses')!;
  const cacheEvictEl = document.getElementById('cache-evict')!;
  const cacheSizeSel = document.getElementById('cache-size') as HTMLSelectElement;
  const cacheWaysSel = document.getElementById('cache-ways') as HTMLSelectElement;
  const cacheLineSel = document.getElementById('cache-line') as HTMLSelectElement;

  const asmEditor = document.getElementById('asm-editor') as HTMLTextAreaElement;
  const btnAssemble = document.getElementById('btn-assemble')!;
  const asmError = document.getElementById('asm-error')!;

  const profFps = document.getElementById('prof-fps')!;
  const profWasm = document.getElementById('prof-wasm')!;
  const profGpu = document.getElementById('prof-gpu')!;
  const profMips = document.getElementById('prof-mips')!;
  const profCow = document.getElementById('prof-cow')!;

  const benchModal = document.getElementById('bench-modal')!;
  const benchBody = document.getElementById('bench-body')!;
  const btnCloseBench = document.getElementById('btn-close-bench')!;
  const btnRunBench = document.getElementById('btn-run-bench')!;
  const dropOverlay = document.getElementById('drop-overlay')!;

  // Application runtime state
  let playing = true;
  let cyclesPerFrame = 4000;
  let currentDemoIdx = 0;
  let prevRegs = new Uint32Array(32);
  let lastFrameTime = performance.now();
  let fpsSmooth = 60;
  let wasmMsSmooth = 0;
  let mipsSmooth = 0;
  let toastTimer = 0;
  let uiTick = 0;
  let inspectorDirty = true;

  // Build the 32 register DOM cells ONCE at startup (zero innerHTML thrashing at 60 FPS!)
  const regCellEls: HTMLDivElement[] = [];
  const regValEls: HTMLSpanElement[] = [];
  for (let i = 0; i < 32; i++) {
    const cell = document.createElement('div');
    cell.className = 'reg-cell';
    const nameEl = document.createElement('span');
    nameEl.className = 'reg-name';
    nameEl.textContent = `x${i}/${REG_NAMES[i]}`;
    const valEl = document.createElement('span');
    valEl.className = 'reg-val';
    valEl.textContent = '0x00000000';
    cell.append(nameEl, valEl);
    regsGrid.appendChild(cell);
    regCellEls.push(cell);
    regValEls.push(valEl);
  }

  function isInspectorVisible(): boolean {
    if (window.innerWidth > 900) return true;
    return dockEl.classList.contains('mobile-open');
  }

  function showToast(msg: string, isFault = false): void {
    toast.textContent = msg;
    toast.classList.toggle('fault', isFault);
    toast.classList.add('show');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toast.classList.remove('show'), 2600);
  }

  function loadDemoByIndex(idx: number): void {
    currentDemoIdx = idx;
    const meta = demos[idx];
    vm.loadDemo(idx);
    demoSubtitle.textContent = meta.subtitle;
    asmEditor.value = vm.getDemoSource(idx);
    asmError.style.display = 'none';
    cyclesPerFrame = meta.cyclesPerFrame;
    syncSpeedDropdown(cyclesPerFrame);
    prevRegs.fill(0);
    renderer.clearThermal();
    syncMmioCanvas(true);
    playing = true;
    updatePlayButton();
    refreshInspector();
    showToast(`Loaded: ${meta.title}`);
  }

  function syncSpeedDropdown(cpf: number): void {
    const opts = Array.from(speedSelect.options).map((o) => Number(o.value));
    let best = opts[0];
    let bestDist = Infinity;
    for (const v of opts) {
      const d = Math.abs(v - cpf);
      if (d < bestDist) {
        bestDist = d;
        best = v;
      }
    }
    speedSelect.value = String(best);
    cyclesPerFrame = best;
  }

  function updatePlayButton(): void {
    btnPlay.textContent = playing ? '⏸ PAUSE' : '▶ PLAY';
    btnPlay.classList.toggle('active', playing);
  }

  function syncMmioCanvas(force = false): void {
    if (!force && !vm.isFramebufferDirty()) return;
    const fb = vm.getFramebufferView();
    mmioImageData.data.set(fb);
    mmioCtx.putImageData(mmioImageData, 0, 0);
    vm.clearFramebufferDirty();
  }

  function refreshInspector(): void {
    const pc = vm.pc();
    const cycle = vm.cycle();
    const maxCycle = Math.max(vm.maxCycle(), 1);
    const halted = vm.halted();
    const trapped = vm.trapped();

    cycleSlider.max = String(maxCycle);
    cycleSlider.value = String(cycle);
    cycleReadout.textContent = `CYCLE ${cycle.toLocaleString()} / ${vm.maxCycle().toLocaleString()}`;

    const faults = vm.faultCount();
    const faultSuffix = faults > 0 ? ` · ${faults} FAULT${faults > 1 ? 'S' : ''}` : '';
    if (trapped) {
      statusBadge.textContent = `TRAP: ${vm.trapMessage()}${faultSuffix}`;
      statusBadge.style.color = '#ff2d4f';
    } else {
      statusBadge.style.color = halted ? '#34d399' : '#ffd37d';
      statusBadge.textContent = halted
        ? `HALTED${faultSuffix}`
        : playing
          ? `RUNNING${faultSuffix}`
          : `PAUSED${faultSuffix}`;
    }

    // CoW Profiler HUD
    const kf = vm.keyframeCount();
    const pages = vm.cowUniquePages();
    profCow.textContent = `${kf} KF / ${(pages * 4).toLocaleString()} KB`;

    // Skip disassembly & register DOM updates while mobile Inspector drawer is closed
    if (!isInspectorVisible()) {
      inspectorDirty = false;
      return;
    }

    // L1 Cache telemetry (Data-only hit rate prominently + Unified total)
    const cs = vm.cacheStats();
    const dataPct = (cs.dataHitRate * 100).toFixed(2);
    const totalPct = (cs.hitRate * 100).toFixed(2);
    cacheHitPct.textContent = `${dataPct}% DATA · ${totalPct}% ALL`;
    cacheBarFill.style.width = `${Math.max(0, Math.min(100, cs.dataHitRate * 100))}%`;
    cacheHitsEl.textContent = cs.dataHits.toLocaleString();
    cacheMissesEl.textContent = cs.dataMisses.toLocaleString();
    cacheEvictEl.textContent = cs.evictions.toLocaleString();

    // Disassembly window centered on PC
    const lines = vm.disasmWindow(pc, 4, 8);
    disasmBox.innerHTML = lines
      .map((l) => {
        const isPc = l.addr === pc;
        return `<div class="disasm-row${isPc ? ' pc-active' : ''}">
          <span>${isPc ? '▸' : ' '}0x${l.addr.toString(16).padStart(5, '0')}</span>
          <span class="disasm-word">${l.word.toString(16).padStart(8, '0')}</span>
          <span>${escapeHtml(l.text)}</span>
        </div>`;
      })
      .join('');

    // 32 Registers updated IN-PLACE (zero DOM node creation!)
    const regs = vm.getRegsView();
    for (let i = 0; i < 32; i++) {
      const val = regs[i] >>> 0;
      const changed = val !== prevRegs[i];
      if (changed) {
        regValEls[i].textContent = `0x${val.toString(16).padStart(8, '0')}`;
        regCellEls[i].classList.add('changed');
      } else {
        regCellEls[i].classList.remove('changed');
      }
    }
    prevRegs.set(regs);
    inspectorDirty = false;
  }

  // --- Wire Controls ---
  demoSelect.addEventListener('change', () => loadDemoByIndex(Number(demoSelect.value)));

  btnHilbert.addEventListener('click', () => {
    renderer.layoutMode = 'hilbert';
    btnHilbert.classList.add('active');
    btnLinear.classList.remove('active');
  });
  btnLinear.addEventListener('click', () => {
    renderer.layoutMode = 'linear';
    btnLinear.classList.add('active');
    btnHilbert.classList.remove('active');
  });

  btn2D.addEventListener('click', () => {
    renderer.viewMode = '2d';
    btn2D.classList.add('active');
    btn3D.classList.remove('active');
  });
  btn3D.addEventListener('click', () => {
    if (renderer.backend !== 'webgpu') {
      showToast('3D Relief requires WebGPU (open via HTTPS on iPhone Safari or localhost on desktop)', true);
      return;
    }
    renderer.viewMode = '3d';
    btn3D.classList.add('active');
    btn2D.classList.remove('active');
    hoverTip.style.display = 'none';
  });

  btnMobileDock.addEventListener('click', () => {
    const open = dockEl.classList.toggle('mobile-open');
    btnMobileDock.classList.toggle('active', open);
    btnMobileDock.textContent = open ? '✕ WAFER' : 'INSPECTOR';
    if (open) {
      inspectorDirty = true;
      refreshInspector();
    }
  });

  btnResetCam.addEventListener('click', () => renderer.resetCamera());

  btnFault.addEventListener('click', () => {
    renderer.faultMode = !renderer.faultMode;
    btnFault.classList.toggle('danger-active', renderer.faultMode);
    waferCanvas.classList.toggle('fault-cursor', renderer.faultMode);
    if (renderer.faultMode) {
      if (renderer.viewMode !== '2d') {
        renderer.viewMode = '2d';
        btn2D.classList.add('active');
        btn3D.classList.remove('active');
      }
      showToast('⚡ COSMIC RAY MODE: Click any cell on the silicon die to flip bit 0!', true);
    }
  });

  // Dock tabs
  document.querySelectorAll('.dock-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = (tab as HTMLElement).dataset.tab!;
      document.querySelectorAll('.dock-tab').forEach((t) => t.classList.toggle('active', t === tab));
      document
        .querySelectorAll('.dock-panel')
        .forEach((p) => p.classList.toggle('active', p.id === `panel-${target}`));
    });
  });

  // Live L1 Cache Reconfiguration
  function applyCacheConfig(): void {
    const size = Number(cacheSizeSel.value);
    const ways = Number(cacheWaysSel.value);
    const line = Number(cacheLineSel.value);
    vm.reconfigureCache(size, line, ways);
    refreshInspector();
    showToast(`L1 Cache reconfigured: ${size / 1024} KiB · ${ways}-way · ${line}B lines`);
  }
  cacheSizeSel.addEventListener('change', applyCacheConfig);
  cacheWaysSel.addEventListener('change', applyCacheConfig);
  cacheLineSel.addEventListener('change', applyCacheConfig);

  // Live Assembly Editor
  btnAssemble.addEventListener('click', () => {
    try {
      vm.loadAssembly(asmEditor.value);
      asmError.style.display = 'none';
      renderer.clearThermal();
      syncMmioCanvas(true);
      playing = true;
      updatePlayButton();
      refreshInspector();
      showToast('Assembled & loaded custom RV32IM program!');
    } catch (err) {
      asmError.textContent = String(err instanceof Error ? err.message : err);
      asmError.style.display = 'block';
    }
  });

  // ELF32 Upload & Drag-and-Drop
  async function handleElfFile(file: File): Promise<void> {
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      vm.loadElf(buf);
      renderer.clearThermal();
      syncMmioCanvas(true);
      playing = true;
      updatePlayButton();
      refreshInspector();
      showToast(`Loaded ELF32 binary: ${file.name} (${buf.byteLength.toLocaleString()} B)`);
    } catch (err) {
      showToast(`ELF Error: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  }
  btnElf.addEventListener('click', () => elfInput.click());
  elfInput.addEventListener('change', () => {
    const f = elfInput.files?.[0];
    if (f) void handleElfFile(f);
    elfInput.value = '';
  });

  window.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropOverlay.classList.add('active');
  });
  window.addEventListener('dragleave', (e) => {
    if (e.relatedTarget === null) dropOverlay.classList.remove('active');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dropOverlay.classList.remove('active');
    const f = e.dataTransfer?.files?.[0];
    if (f) void handleElfFile(f);
  });

  // Transport & Time-Travel Scrubber
  btnPlay.addEventListener('click', () => {
    if (vm.halted() || vm.trapped()) {
      vm.seek(0);
      renderer.clearThermal();
      syncMmioCanvas(true);
    }
    playing = !playing;
    updatePlayButton();
    refreshInspector();
  });

  btnReset.addEventListener('click', () => {
    playing = false;
    vm.seek(0);
    renderer.clearThermal();
    syncMmioCanvas(true);
    updatePlayButton();
    refreshInspector();
  });

  btnStepFwd.addEventListener('click', () => {
    playing = false;
    updatePlayButton();
    const rc = vm.step();
    if (rc < 0) {
      showToast(`CPU TRAP: ${vm.trapMessage() || vm.lastError()}`, true);
    }
    syncMmioCanvas();
    refreshInspector();
  });

  btnStepBack.addEventListener('click', () => {
    playing = false;
    updatePlayButton();
    vm.stepBack();
    syncMmioCanvas(true);
    refreshInspector();
  });

  speedSelect.addEventListener('change', () => {
    cyclesPerFrame = Number(speedSelect.value);
  });

  cycleSlider.addEventListener('input', () => {
    playing = false;
    updatePlayButton();
    const target = Number(cycleSlider.value);
    vm.seek(target);
    syncMmioCanvas(true);
    refreshInspector();
  });

  // Canvas Pan / Zoom / Pinch-to-Zoom / 3D Orbit / Hover Picking / Cosmic-Ray Bit-Flip
  const activePointers = new Map<number, { x: number; y: number }>();
  let dragMoved = false;
  let lastPinchDist = 0;

  waferCanvas.addEventListener('pointerdown', (e) => {
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointers.size === 1) {
      dragMoved = false;
    } else if (activePointers.size === 2) {
      dragMoved = true;
      const pts = Array.from(activePointers.values());
      lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    }
    waferCanvas.classList.add('dragging');
    waferCanvas.setPointerCapture(e.pointerId);
  });

  waferCanvas.addEventListener('pointermove', (e) => {
    if (activePointers.has(e.pointerId)) {
      const prev = activePointers.get(e.pointerId)!;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size === 2) {
        // True 2-finger pinch-to-zoom for iPhone / trackpad touchscreens!
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        if (lastPinchDist > 4 && dist > 4) {
          const factor = dist / lastPinchDist;
          if (renderer.viewMode === '2d') {
            renderer.camera.zoom = Math.max(0.5, Math.min(48, renderer.camera.zoom * factor));
          } else {
            renderer.camera.distance = Math.max(0.9, Math.min(6.5, renderer.camera.distance / factor));
          }
        }
        lastPinchDist = dist;
        return;
      }

      if (Math.hypot(dx, dy) > 2) dragMoved = true;

      if (renderer.viewMode === '2d') {
        const minDim = Math.min(waferCanvas.clientWidth, waferCanvas.clientHeight) || 1;
        renderer.camera.panX -= dx / (minDim * renderer.camera.zoom);
        renderer.camera.panY -= dy / (minDim * renderer.camera.zoom);
      } else {
        renderer.camera.yaw -= dx * 0.008;
        renderer.camera.pitch = Math.max(0.15, Math.min(1.48, renderer.camera.pitch + dy * 0.008));
      }
      return;
    }

    if (e.pointerType === 'touch') return;
    const hit = renderer.screenToWafer(e.clientX, e.clientY);
    if (hit) {
      renderer.hoverCell = [hit.cellX, hit.cellY];
      const word = vm.readWord(hit.addr);
      const page = hit.addr >>> 12;
      hoverTip.style.display = 'block';
      hoverTip.style.left = `${Math.min(e.clientX + 16, window.innerWidth - 560)}px`;
      hoverTip.style.top = `${Math.max(58, e.clientY - 12)}px`;
      hoverTip.classList.toggle('fault', renderer.faultMode);
      hoverTip.innerHTML = `
        <div style="color:${renderer.faultMode ? '#ff2d4f' : '#ffd37d'};font-weight:600;">
          ${renderer.faultMode ? '⚡ CLICK TO FLIP BIT 0 @ ' : ''}0x${hit.addr.toString(16).padStart(6, '0')}
        </div>
        <div>WORD: <b>0x${word.toString(16).padStart(8, '0')}</b> (${word | 0})</div>
        <div style="color:#8b9bb4;">PAGE #${page} · ${describeMemoryRegion(hit.addr)}</div>
      `;
    } else {
      renderer.hoverCell = null;
      hoverTip.style.display = 'none';
    }
  });

  function endPointer(e: PointerEvent): void {
    const wasSingle = activePointers.size === 1 && activePointers.has(e.pointerId);
    activePointers.delete(e.pointerId);
    if (activePointers.size === 0) {
      waferCanvas.classList.remove('dragging');
      lastPinchDist = 0;
    }
    if (waferCanvas.hasPointerCapture(e.pointerId)) {
      waferCanvas.releasePointerCapture(e.pointerId);
    }

    // Cosmic-Ray Fault Injection on clean tap/click!
    if (wasSingle && !dragMoved && renderer.faultMode) {
      const hit = renderer.screenToWafer(e.clientX, e.clientY);
      if (hit) {
        try {
          const { oldByte, newByte } = vm.injectBitFlip(hit.addr, 0);
          showToast(
            `⚡ COSMIC RAY @ cycle ${vm.cycle().toLocaleString()}: 0x${hit.addr.toString(16)} (0x${oldByte.toString(16)} → 0x${newByte.toString(16)})`,
            true,
          );
          refreshInspector();
        } catch (err) {
          showToast(String(err), true);
        }
      }
    }
  }

  waferCanvas.addEventListener('pointerup', endPointer);
  waferCanvas.addEventListener('pointercancel', endPointer);

  waferCanvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
      if (renderer.viewMode === '2d') {
        renderer.camera.zoom = Math.max(0.5, Math.min(48, renderer.camera.zoom * factor));
      } else {
        renderer.camera.distance = Math.max(0.9, Math.min(6.5, renderer.camera.distance / factor));
      }
    },
    { passive: false },
  );

  // Benchmark Modal
  btnBench.addEventListener('click', () => benchModal.classList.add('open'));
  btnCloseBench.addEventListener('click', () => benchModal.classList.remove('open'));
  benchModal.addEventListener('click', (e) => {
    if (e.target === benchModal) benchModal.classList.remove('open');
  });

  btnRunBench.addEventListener('click', async () => {
    btnRunBench.textContent = 'RUNNING SHOOTOUT...';
    (btnRunBench as HTMLButtonElement).disabled = true;
    try {
      const r = await runLiveBenchmark(wasmUrl, renderer);
      const vmHeadline =
        r.vmRatio >= 1.0
          ? `${r.vmRatio.toFixed(2)}× FASTER`
          : `${(1 / r.vmRatio).toFixed(2)}× SLOWER`;
      const vmColor = r.vmRatio >= 1.0 ? '#34d399' : '#d9a75a';
      const gpuHeadline =
        r.backend !== 'webgpu'
          ? 'N/A (2D)'
          : r.gpuRatio >= 1.0
            ? `${r.gpuRatio.toFixed(1)}× FASTER`
            : `${(1 / r.gpuRatio).toFixed(1)}× SLOWER`;
      benchBody.innerHTML = `
        <div class="bench-grid">
          <div class="bench-card">
            <div class="metric-label">RUST-WASM VS EQUIVALENT JS VM</div>
            <div class="bench-big" style="color:${vmColor}">${vmHeadline}</div>
            <div style="color:#8b9bb4;line-height:1.6;">
              Rust-WASM: <b style="color:#22d3ee">${r.wasmVmMips.toFixed(1)} MIPS</b> (${r.wasmVmMs.toFixed(2)} ms)<br/>
              Pure JS VM: <b>${r.jsVmMips.toFixed(1)} MIPS</b> (${r.jsVmMs.toFixed(2)} ms)<br/>
              Workload: ${r.workloadCycles.toLocaleString()} cycles · Checksum: ${r.checksumMatch ? 'MATCH' : 'DIFF'}
            </div>
          </div>
          <div class="bench-card">
            <div class="metric-label">WEBGPU VS CANVAS 2D (512² HILBERT)</div>
            <div class="bench-big">${gpuHeadline}</div>
            <div style="color:#8b9bb4;line-height:1.6;">
              WebGPU (completed): <b style="color:#ffd37d">${r.webgpuMsPerFrame.toFixed(2)} ms/frame</b><br/>
              Canvas 2D (LUT): <b>${r.canvas2dMsPerFrame.toFixed(2)} ms/frame</b><br/>
              Timed via <code>queue.onSubmittedWorkDone()</code>
            </div>
          </div>
        </div>
        <div style="font-size:10.5px;color:#8b9bb4;">
          Both VMs execute the exact same assembled 32×32 MatMul RV32IM binary with 4-way LRU L1 cache, 4 KiB CoW paged RAM, heat map, keyframes, and delta logging.
        </div>
      `;
    } finally {
      btnRunBench.textContent = '▶ RUN LIVE BENCHMARK';
      (btnRunBench as HTMLButtonElement).disabled = false;
    }
  });

  // Load initial demo (MatMul Naive -> dramatic crimson L1 cache visualization immediately!)
  loadDemoByIndex(0);

  // --- 60 FPS Main Loop ---
  function frame(now: number): void {
    const dt = Math.max(1, now - lastFrameTime);
    lastFrameTime = now;
    fpsSmooth = fpsSmooth * 0.9 + (1000 / dt) * 0.1;

    let executed = 0;
    const tW0 = performance.now();
    if (playing && !vm.halted() && !vm.trapped()) {
      executed = vm.runCycles(cyclesPerFrame);
      if (vm.trapped()) {
        playing = false;
        updatePlayButton();
        inspectorDirty = true;
        refreshInspector();
        showToast(`CPU TRAP: ${vm.trapMessage() || vm.lastError()}`, true);
      } else if (vm.halted()) {
        playing = false;
        updatePlayButton();
        inspectorDirty = true;
        refreshInspector();
        showToast(`Halted cleanly at cycle ${vm.cycle().toLocaleString()}`);
      }
    }
    const wasmMs = performance.now() - tW0;
    wasmMsSmooth = wasmMsSmooth * 0.85 + wasmMs * 0.15;
    if (executed > 0 && wasmMs > 0.005) {
      const mips = executed / (wasmMs * 1000);
      mipsSmooth = mipsSmooth * 0.85 + mips * 0.15;
    }

    // Zero-copy WASM -> WebGPU upload & render (skip 1 MiB upload when paused!)
    const hasNewHeat = executed > 0;
    const heat = vm.getHeatMapView();
    renderer.render(heat, vm.pc(), hasNewHeat);
    if (hasNewHeat) {
      vm.clearHeatMap();
      inspectorDirty = true;
    }
    syncMmioCanvas();

    // Update profiler & DOM inspector at ~10 Hz while running, or once when dirty!
    uiTick++;
    if (uiTick % 6 === 0) {
      profFps.textContent = `${Math.round(fpsSmooth)} FPS`;
      profWasm.textContent = `${wasmMsSmooth.toFixed(2)} ms`;
      profGpu.textContent = `${renderer.gpuFrameMs().toFixed(2)} ms`;
      profMips.textContent = `${mipsSmooth.toFixed(1)} MIPS`;
      if (inspectorDirty) {
        refreshInspector();
      }
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function buildLayoutHTML(demos: DemoMeta[], wasmBytes: number): string {
  const demoOptions = demos
    .map((d) => `<option value="${d.index}">${escapeHtml(d.title)}</option>`)
    .join('');

  return `
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark"></div>
        <span class="brand-title">SILICA</span>
        <span id="gpu-pill" class="pill">INIT...</span>
        <span class="pill">WASM ${(wasmBytes / 1024).toFixed(0)} KB</span>
      </div>

      <div class="controls-group">
        <select id="demo-select" title="Select Built-In RV32IM Showcase Demo">${demoOptions}</select>

        <div class="seg">
          <button id="btn-hilbert" class="active">HILBERT</button>
          <button id="btn-linear">LINEAR</button>
        </div>

        <div class="seg">
          <button id="btn-2d" class="active">2D DIE</button>
          <button id="btn-3d">3D RELIEF</button>
        </div>

        <button id="btn-reset-cam" title="Reset Viewport Camera">FIT</button>
        <button id="btn-fault" title="Click RAM cells to inject deterministic single-bit cosmic rays">⚡ COSMIC RAY</button>
        <button id="btn-elf" title="Load a real RV32IM ELF32 binary">LOAD .ELF</button>
        <input id="elf-input" type="file" accept=".elf,.bin,*" style="display:none" />
        <button id="btn-bench" class="primary">BENCHMARK</button>
        <button id="btn-mobile-dock" class="mobile-only">INSPECTOR</button>
      </div>
    </header>

    <main class="workspace">
      <section class="viewport-wrap">
        <canvas id="wafer-canvas"></canvas>

        <div class="hud-overlay">
          <div class="hud-card">
            <div id="demo-subtitle" class="demo-subtitle"></div>
            <div class="profiler-grid">
              <div class="metric"><span class="metric-label">FRAME RATE</span><span id="prof-fps" class="metric-val emerald">60 FPS</span></div>
              <div class="metric"><span class="metric-label">WASM STEP</span><span id="prof-wasm" class="metric-val cyan">0.00 ms</span></div>
              <div class="metric"><span class="metric-label">GPU RENDER</span><span id="prof-gpu" class="metric-val gold">0.00 ms</span></div>
              <div class="metric"><span class="metric-label">THROUGHPUT</span><span id="prof-mips" class="metric-val">0.0 MIPS</span></div>
              <div class="metric"><span class="metric-label">COW SNAPSHOTS</span><span id="prof-cow" class="metric-val">1 KF / 4 KB</span></div>
            </div>
          </div>

          <div class="hud-card legend-bar">
            <span><i class="swatch" style="background:#22d3ee"></i>READ</span>
            <span><i class="swatch" style="background:#ffaa2e"></i>WRITE</span>
            <span><i class="swatch" style="background:#ff2d4f"></i>L1 MISS</span>
            <span><i class="swatch" style="background:#ffd37d"></i>PC</span>
            <span class="legend-hint" style="color:#56657f;">| SCROLL TO ZOOM · DRAG TO PAN/ORBIT</span>
          </div>
        </div>

        <div class="mmio-pip">
          <div class="mmio-header">
            <span>MMIO DISPLAY</span>
            <span>0x1000_0000 · 128²</span>
          </div>
          <canvas id="mmio-canvas" width="128" height="128"></canvas>
        </div>

        <div id="hover-tip" class="hover-tip"></div>
        <div id="toast" class="toast"></div>
      </section>

      <aside id="inspector-dock" class="dock">
        <div class="dock-tabs">
          <button class="dock-tab active" data-tab="inspect">INSPECTOR</button>
          <button class="dock-tab" data-tab="editor">ASM EDITOR</button>
        </div>

        <div class="dock-body">
          <div id="panel-inspect" class="dock-panel active">
            <div>
              <div class="section-hdr">
                <span>L1 SET-ASSOCIATIVE CACHE</span>
                <span id="cache-hit-pct" style="color:#34d399">100.00% HIT</span>
              </div>
              <div class="cache-bar-track"><div id="cache-bar-fill" class="cache-bar-fill"></div></div>
              <div class="cache-stats-row">
                <div class="mini-stat"><span class="k">DATA HITS</span><span id="cache-hits" class="v" style="color:#34d399">0</span></div>
                <div class="mini-stat"><span class="k">DATA MISSES</span><span id="cache-misses" class="v" style="color:#ff2d4f">0</span></div>
                <div class="mini-stat"><span class="k">EVICTIONS</span><span id="cache-evict" class="v" style="color:#d9a75a">0</span></div>
              </div>
              <div class="cache-config-grid">
                <label>CAPACITY
                  <select id="cache-size">
                    <option value="1024">1 KiB</option>
                    <option value="2048">2 KiB</option>
                    <option value="4096" selected>4 KiB</option>
                    <option value="8192">8 KiB</option>
                    <option value="16384">16 KiB</option>
                  </select>
                </label>
                <label>ASSOC
                  <select id="cache-ways">
                    <option value="1">1-way (DM)</option>
                    <option value="2">2-way</option>
                    <option value="4" selected>4-way</option>
                    <option value="8">8-way</option>
                  </select>
                </label>
                <label>LINE SIZE
                  <select id="cache-line">
                    <option value="16">16 B</option>
                    <option value="32" selected>32 B</option>
                    <option value="64">64 B</option>
                  </select>
                </label>
              </div>
            </div>

            <div>
              <div class="section-hdr"><span>LIVE DISASSEMBLY (RV32IM)</span><span>PC WINDOW</span></div>
              <div id="disasm-box" class="disasm-box"></div>
            </div>

            <div>
              <div class="section-hdr"><span>REGISTERS (x0–x31)</span><span>WASM VIEW</span></div>
              <div id="regs-grid" class="regs-grid"></div>
            </div>
          </div>

          <div id="panel-editor" class="dock-panel">
            <div class="section-hdr"><span>TWO-PASS RV32IM ASSEMBLER</span><span>LIVE EDIT</span></div>
            <div id="asm-error" class="asm-error"></div>
            <textarea id="asm-editor" class="asm-textarea" spellcheck="false"></textarea>
            <button id="btn-assemble" class="primary">▶ ASSEMBLE &amp; LOAD INTO SILICA</button>
          </div>
        </div>
      </aside>
    </main>

    <footer class="dvr-deck">
      <div class="transport">
        <button id="btn-reset" title="Rewind to Cycle 0">⏮</button>
        <button id="btn-step-back" title="O(1) Step Backward 1 Cycle">◀ -1</button>
        <button id="btn-play" class="primary">⏸ PAUSE</button>
        <button id="btn-step-fwd" title="Step Forward 1 Cycle">+1 ▶</button>
      </div>

      <div class="scrubber-wrap">
        <div class="scrubber-meta">
          <span id="cycle-readout">CYCLE 0 / 0</span>
          <span id="status-badge" style="color:#ffd37d;">RUNNING</span>
        </div>
        <input id="cycle-slider" class="cycle-slider" type="range" min="0" max="1" value="0" />
      </div>

      <div>
        <select id="speed-select" title="Cycles executed per animation frame">
          <option value="1">1 cyc/f (Slow)</option>
          <option value="250">250 cyc/f</option>
          <option value="1500">1.5K cyc/f</option>
          <option value="3000">3K cyc/f</option>
          <option value="4000" selected>4K cyc/f</option>
          <option value="12000">12K cyc/f</option>
          <option value="40000">40K cyc/f (Turbo)</option>
        </select>
      </div>
    </footer>
  </div>

  <div id="bench-modal" class="modal-backdrop">
    <div class="modal">
      <h2>LIVE HARDWARE BENCHMARK</h2>
      <p>
        Compares SILICA's zero-dependency <b>Rust → WebAssembly</b> RV32IM engine against a pure JavaScript reference VM, and our <b>WebGPU WGSL</b> shader against CPU Canvas 2D across all 262,144 Hilbert RAM cells.
      </p>
      <div id="bench-body">
        <div style="color:#8b9bb4;padding:10px 0;">Click below to run a live 370K+ cycle MatMul shootout directly on your hardware.</div>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px;">
        <button id="btn-close-bench">CLOSE</button>
        <button id="btn-run-bench" class="primary">▶ RUN LIVE BENCHMARK</button>
      </div>
    </div>
  </div>

  <div id="drop-overlay" class="drop-overlay">DROP RV32IM .ELF BINARY TO LOAD INTO SILICA</div>
  `;
}

void boot();
