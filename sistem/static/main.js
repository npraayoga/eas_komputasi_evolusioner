/* main.js — Frontend logic untuk OptiRute */

let previewMap   = null;
let previewMarkers = [];
let currentMode  = 'surabaya';
let locationsData = null;

// ── Inisialisasi halaman ───────────────────────────────────────────────────
function initPage(data) {
  locationsData = data;

  // Inisialisasi peta preview
  previewMap = L.map('map-preview').setView([-7.27, 112.73], 13);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap contributors'
  }).addTo(previewMap);

  // Render daftar lokasi
  renderLocationList(data.locations);

  // Pilih semua secara default
  selectAll();

  // Handler klik algo card
  document.querySelectorAll('.algo-card').forEach(card => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.algo-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      card.querySelector('input').checked = true;
    });
  });
}

// ── Render daftar lokasi minimarket ──────────────────────────────────────────
function renderLocationList(locations) {
  const container = document.getElementById('location-list');
  container.innerHTML = '';
  locations.forEach(loc => {
    const item = document.createElement('label');
    item.className = 'location-item';
    item.innerHTML = `
      <input type="checkbox" name="loc" value="${loc.id}" onchange="updatePreviewMap()">
      <span>${loc.name}</span>
      <span class="loc-type">${loc.type}</span>
    `;
    item.addEventListener('change', () => {
      item.classList.toggle('checked', item.querySelector('input').checked);
    });
    container.appendChild(item);
  });
}

// ── Select all / none ─────────────────────────────────────────────────────
function selectAll() {
  document.querySelectorAll('[name="loc"]').forEach(cb => {
    cb.checked = true;
    cb.closest('.location-item').classList.add('checked');
  });
  updatePreviewMap();
}

function selectNone() {
  document.querySelectorAll('[name="loc"]').forEach(cb => {
    cb.checked = false;
    cb.closest('.location-item').classList.remove('checked');
  });
  updatePreviewMap();
}

// ── Update peta preview sesuai pilihan ────────────────────────────────────
function updatePreviewMap() {
  if (!previewMap) return;
  previewMarkers.forEach(m => m.remove());
  previewMarkers = [];

  const selected = getSelectedIds();
  updateSelectCount(selected.length);

  if (!locationsData) return;
  locationsData.locations
    .filter(loc => selected.includes(loc.id))
    .forEach((loc, idx) => {
      const icon = L.divIcon({
        html: `<div style="background:#1a6fa8;color:white;border-radius:50%;width:22px;height:22px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;border:2px solid white;box-shadow:0 1px 4px rgba(0,0,0,0.3)">${idx+1}</div>`,
        className: '', iconSize: [22,22], iconAnchor: [11,11]
      });
      const m = L.marker([loc.lat, loc.lng], { icon })
        .addTo(previewMap)
        .bindTooltip(loc.name, { permanent: false });
      previewMarkers.push(m);
    });
}

function updateSelectCount(n) {
  const el = document.getElementById('select-count');
  if (el) el.textContent = `${n} titik dipilih`;
}

// ── Mode toggle ────────────────────────────────────────────────────────────
function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll('.mode-tab').forEach((t, i) => {
    t.classList.toggle('active', (i === 0 && mode === 'surabaya') || (i === 1 && mode === 'custom'));
  });
  document.getElementById('mode-surabaya').style.display = mode === 'surabaya' ? '' : 'none';
  document.getElementById('mode-custom').style.display   = mode === 'custom'   ? '' : 'none';
}

// ── Custom point ───────────────────────────────────────────────────────────
let customPoints = [];

function addCustomPoint() {
  const idx = customPoints.length;
  customPoints.push({ id: idx, name: `Titik ${idx+1}`, lat: -7.27, lng: 112.73, type: 'Custom' });
  renderCustomList();
}

function renderCustomList() {
  const container = document.getElementById('custom-points-list');
  container.innerHTML = customPoints.map((p, i) => `
    <div style="display:flex;gap:6px;align-items:center;margin-bottom:6px">
      <input type="text" value="${p.name}" placeholder="Nama" style="flex:2;padding:5px 8px;border:1px solid #e5e7eb;border-radius:6px;font-size:12px"
        onchange="customPoints[${i}].name=this.value">
      <input type="number" value="${p.lat}" step="0.0001" style="flex:1;padding:5px 8px;border:1px solid #e5e7eb;border-radius:6px;font-size:12px"
        onchange="customPoints[${i}].lat=parseFloat(this.value)">
      <input type="number" value="${p.lng}" step="0.0001" style="flex:1;padding:5px 8px;border:1px solid #e5e7eb;border-radius:6px;font-size:12px"
        onchange="customPoints[${i}].lng=parseFloat(this.value)">
      <button onclick="customPoints.splice(${i},1);renderCustomList()" style="background:none;border:none;cursor:pointer;color:#d44a3a;font-size:16px">×</button>
    </div>
  `).join('');
}

// ── Ambil pilihan user ─────────────────────────────────────────────────────
function getSelectedIds() {
  return Array.from(document.querySelectorAll('[name="loc"]:checked'))
              .map(cb => parseInt(cb.value));
}

function getSelectedAlgo() {
  const checked = document.querySelector('[name="algorithm"]:checked');
  return checked ? checked.value : 'ACO';
}

// ── Demo cepat ─────────────────────────────────────────────────────────────
function runDemo() {
  // Pilih ACO, pilih semua titik
  document.querySelectorAll('.algo-card').forEach(c => c.classList.remove('selected'));
  const acoCard = document.querySelector('[data-algo="ACO"]');
  if (acoCard) { acoCard.classList.add('selected'); acoCard.querySelector('input').checked = true; }
  selectAll();
  runOptimization();
}

// ── Jalankan optimasi ──────────────────────────────────────────────────────
async function runOptimization() {
  const algo     = getSelectedAlgo();
  const ids      = getSelectedIds();
  const mode     = currentMode;

  if (mode === 'surabaya' && ids.length < 3) {
    alert('Pilih minimal 3 titik lokasi untuk menjalankan optimasi.');
    return;
  }
  if (mode === 'custom' && customPoints.length < 3) {
    alert('Tambahkan minimal 3 titik lokasi kustom.');
    return;
  }

  // Tampilkan loading
  const loading     = document.getElementById('loading');
  const loadingText = document.getElementById('loading-text');
  const btnRun      = document.getElementById('btn-run');
  loading.style.display = 'flex';
  loadingText.textContent = `Menjalankan ${algo}... (mungkin 5–30 detik)`;
  if (btnRun) btnRun.disabled = true;

  try {
    const body = {
      algorithm:     algo,
      mode:          mode,
      selected_ids:  mode === 'surabaya' ? ids : [],
      custom_points: mode === 'custom'   ? customPoints : [],
    };

    const res  = await fetch('/api/run', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(body),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Terjadi kesalahan pada server.');
    }

    const data = await res.json();

    // Simpan hasil ke sessionStorage lalu navigasi ke halaman result
    sessionStorage.setItem('optirute_result', JSON.stringify(data));
    window.location.href = '/result';

  } catch(e) {
    alert('Error: ' + e.message);
  } finally {
    loading.style.display = 'none';
    if (btnRun) btnRun.disabled = false;
  }
}
