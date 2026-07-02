import os, json, time
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask.json.provider import DefaultJSONProvider

# ── Import semua engine algoritma ──────────────────────────────────────────
from engines.aco import AntColonySystem,  ACSConfig
from engines.ga  import GeneticAlgorithm, GAConfig
from engines.pso import PSO,              PSOConfig
from engines.es  import ES,               ESConfig
from engines.gp  import GP,               GPConfig
from engines.bco import RobustHybridBCO,  BCOConfig

# ── Fix: custom JSON provider agar numpy types bisa di-serialize ────────────
class NumpyJSONProvider(DefaultJSONProvider):
    @staticmethod
    def default(obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return DefaultJSONProvider.default(obj)

# ── Fix proper: subclass Flask agar json_provider_class terset sebelum __init__ ──
class NumpyFlask(Flask):
    json_provider_class = NumpyJSONProvider

app = NumpyFlask(__name__)

# ── Path ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR  = os.path.join(BASE_DIR, '..', 'output')  # folder output dari notebook

# ── Utilitas ──────────────────────────────────────────────────────────────────
def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Hitung matriks jarak Euclidean (untuk TSPLIB) atau Haversine (untuk GPS)."""
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def haversine_matrix(latlng: list) -> np.ndarray:
    """Hitung matriks jarak Haversine (km) antar titik GPS."""
    R   = 6371.0
    n   = len(latlng)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            lat1, lng1 = np.radians(latlng[i][0]), np.radians(latlng[i][1])
            lat2, lng2 = np.radians(latlng[j][0]), np.radians(latlng[j][1])
            dlat = lat2 - lat1; dlng = lng2 - lng1
            a    = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlng/2)**2
            mat[i][j] = R * 2 * np.arcsin(np.sqrt(a))
    return mat


ALGO_MAP = {
    'ACO': (AntColonySystem,  ACSConfig),
    'GA':  (GeneticAlgorithm, GAConfig),
    'PSO': (PSO,              PSOConfig),
    'ES':  (ES,               ESConfig),
    'GP':  (GP,               GPConfig),
    'BCO': (RobustHybridBCO,  BCOConfig),
}

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Halaman utama — input titik dan pilih algoritma."""
    with open(os.path.join(DATA_DIR, 'surabaya_minimarket.json'), encoding='utf-8') as f:
        minimarket_data = json.load(f)
    return render_template('index.html', data=minimarket_data)


@app.route('/api/locations')
def get_locations():
    """Endpoint: ambil data lokasi minimarket Surabaya."""
    with open(os.path.join(DATA_DIR, 'surabaya_minimarket.json'), encoding='utf-8') as f:
        data = json.load(f)
    return jsonify(data)


@app.route('/api/run', methods=['POST'])
def run_algorithm():
    """
    Endpoint utama: terima titik + algoritma, jalankan optimasi, kembalikan hasil.

    Request JSON:
    {
        "algorithm": "ACO",
        "mode": "surabaya" | "custom",
        "selected_ids": [0, 1, 2, ...],   // untuk mode surabaya
        "custom_points": [                 // untuk mode custom
            {"name": "Toko A", "lat": -7.25, "lng": 112.74},
            ...
        ]
    }
    """
    body      = request.get_json()
    algo_name = body.get('algorithm', 'ACO').upper()
    mode      = body.get('mode', 'surabaya')

    # ── Siapkan data titik ─────────────────────────────────────────────────
    if mode == 'surabaya':
        with open(os.path.join(DATA_DIR, 'surabaya_minimarket.json'), encoding='utf-8') as f:
            raw = json.load(f)
        selected_ids = body.get('selected_ids', list(range(len(raw['locations']))))
        locations    = [raw['locations'][i] for i in selected_ids]
    else:
        locations = body.get('custom_points', [])

    if len(locations) < 3:
        return jsonify({'error': 'Minimal 3 titik lokasi diperlukan.'}), 400

    # ── Hitung distance matrix ─────────────────────────────────────────────
    latlng = [[loc['lat'], loc['lng']] for loc in locations]
    dist   = haversine_matrix(latlng)

    # ── Jalankan algoritma ─────────────────────────────────────────────────
    if algo_name not in ALGO_MAP:
        return jsonify({'error': f'Algoritma {algo_name} tidak dikenal.'}), 400

    AlgoClass, ConfigClass = ALGO_MAP[algo_name]
    cfg    = ConfigClass(seed=42)
    model  = AlgoClass(dist, cfg)

    start  = time.perf_counter()
    result = model.run()
    elapsed = time.perf_counter() - start

    tour      = result['best_tour']
    total_km  = round(result['best_length'], 3)
    history   = result['convergence_history']

    # ── Susun urutan kunjungan ─────────────────────────────────────────────
    ordered_locations = [locations[i] for i in tour] + [locations[tour[0]]]

    return jsonify({
        'algorithm':         algo_name,
        'tour':              tour,
        'total_km':          total_km,
        'elapsed_sec':       round(elapsed, 3),
        'n_iter':            len(history),
        'history':           history,
        'locations':         locations,
        'ordered_locations': ordered_locations,
    })


@app.route('/api/compare')
def get_comparison():
    """Endpoint: muat hasil eksperimen 6 algoritma dari output notebook."""
    results    = {}
    algo_names = ['ACO', 'BCO', 'GA', 'PSO', 'ES', 'GP']
    for algo in algo_names:
        path = os.path.join(OUTPUT_DIR, f'results_{algo.lower()}.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                results[algo] = json.load(f)['instances']
        else:
            results[algo] = None
    return jsonify(results)


@app.route('/result')
def result_page():
    """Halaman hasil rute."""
    return render_template('result.html')


@app.route('/compare')
def compare_page():
    """Halaman perbandingan 6 algoritma."""
    return render_template('compare.html')


if __name__ == '__main__':
    print("=" * 55)
    print("  Sistem Optimasi Rute Distribusi Barang")
    print("  Berbasis Komputasi Evolusioner")
    print("=" * 55)
    print("  Buka browser: http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, port=5000)