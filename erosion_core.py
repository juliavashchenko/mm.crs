import math
import time
from bisect import bisect_left, bisect_right
from collections import deque
from array import array
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

# Optional JIT; original NumPy path remains available without Numba.
try:
    from numba import njit
except ImportError:
    njit = None

def _ray_hits_impl(h, states, u, tau, offsets, dq, x0, y0, wx, wy, elapsed, sea):
    n = h.shape[0]
    count = states.size
    changed = np.empty(count, np.int64)
    old = np.empty(count, np.int8)
    hits = np.empty(count, np.int64)
    nc = nh = 0
    for j in range(count):
        before = states[j]
        if before == 2:
            continue
        state = before
        for k in range(offsets.size):
            q = (elapsed + offsets[k]) * dq
            lat = u[j] + tau[j] * q
            r = int(np.rint(y0 + wy * q + wx * lat))
            c = int(np.rint(x0 + wx * q - wy * lat))
            if r < 0 or r >= n or c < 0 or c >= n:
                continue
            land = h[r, c] > 0
            if state == 0:
                sea_entry = ((sea == 0 and c == 0) or (sea == 1 and c == n-1) or (sea == 2 and r == 0) or (sea == 3 and r == n-1))
                if land and not sea_entry:
                    state = 2
                    break
                state = 1
            if land:
                hits[nh] = r * n + c
                nh += 1
                state = 2
                break
        if state != before:
            changed[nc] = j
            old[nc] = before
            nc += 1
            states[j] = state
    return changed[:nc], old[:nc], hits[:nh]

def _water_counts_impl(h, rows, cols):
    n = h.shape[0]
    out = np.zeros(rows.size, np.int32)
    for i in range(rows.size):
        for a in range(-1, 2):
            for b in range(-1, 2):
                if a or b:
                    r, c = rows[i]+a, cols[i]+b
                    if 0 <= r < n and 0 <= c < n and h[r,c] <= 0:
                        out[i] += 1
    return out

def _water_fractions_impl(sat, rows, cols, radius, n):
    out = np.empty((5, rows.size), np.float64)
    for i in range(rows.size):
        r, c = rows[i], cols[i]
        r0, r1 = max(0,r-radius), min(n,r+radius+1)
        c0, c1 = max(0,c-radius), min(n,c+radius+1)
        for j in range(5):
            a,b,d,e = r0,r1,c0,c1
            if j == 1: d = min(n,c+1)
            elif j == 2: e = c
            elif j == 3: a = min(n,r+1)
            elif j == 4: b = r
            water = sat[b,e]-sat[a,e]-sat[b,d]+sat[a,d]
            out[j,i] = water/max((b-a)*(e-d),1)
    return out

if njit is not None:
    _ray_hits_jit = njit(cache=True)(_ray_hits_impl)
    _water_counts_jit = njit(cache=True)(_water_counts_impl)
    _water_fractions_jit = njit(cache=True)(_water_fractions_impl)
else:
    _ray_hits_jit = _water_counts_jit = _water_fractions_jit = None

MAIN_ANGLE = {"right": 0, "down": 90, "left": 180, "up": 270}

BASE_HARDNESS = (1, 100)
LAYER_WEIGHT = 0.6
ROCK_RANGE = (0.6, 1.4)
ROCK_MODES = (("uniform", "однорідна"), ("layered", "шарувата"), ("random", "випадкова"), ("mixed", "змішана"))
ROCK_WEIGHT = {"layered": 1.0, "random": 0.0, "mixed": LAYER_WEIGHT}
ROCK_DEFAULT = "mixed"
ROCK_TINT = 0.4

WAVE_TICKS = 60
WAVE_JITTER = 0.2
ANGLE_SIGMA, ANGLE_MAX = 30.0, 75.0
RAY_SPACING = 0.4
RAY_SCATTER = 1.5
SCATTER_CORR = 20.0
SAMPLE_STEP = 0.5
ENERGY_SIGMA, ENERGY_CAP = 0.8, 8.0
HEIGHT_ATTEN_SCALE = 60.0
HEIGHT_ATTEN_POWER = 0.6

EXPO_RADIUS = 10
OPEN_RANGE = (0.2, 1.5)
COS_MIN = 0.2
EXPO_POWER = 0.5
UNDERCUT_MAX = 3.0
UNDERCUT_FROM = 3

DEPOSIT_FRACTION = 0.5
DEPOSIT_MIN_LAND = 3  # сусідство з рівним берегом (3 клітинки) вже достатнє
# Завислі наноси пересуваємо лише раз на кілька модельних кроків.
SEDIMENT_EVERY = 6
SEDIMENT_CURRENT_DRIFT = 0.55
SEDIMENT_WAVE_DRIFT = 0.28
SEDIMENT_COAST_SETTLE = 0.20
SEDIMENT_OPEN_SETTLE = 0.04
SEDIMENT_EPS = 1e-9
SAND_HARDNESS, SAND_Z = 25.0, 3.0

CURRENT_RADIUS = 5.0
CURRENT_LEN_FRAC = 0.1
CURRENT_MIN, CURRENT_MAX = 0.2, 2.0
CURRENT_SMOOTH = 1.0
CURRENT_EVERY = 6
K_CURR = 1.0
V_CRIT = 0.15
V_CARRY = 0.15
CARRY_ALPHA = 25.0
CURRENT_ID = 999_999

BREAKWATER_INDESTRUCTIBLE = True
BREAKWATER_HARDNESS = 80.0
BREAKWATER_RHO = 3.0

MAX_TICKS, MAX_HISTORY = 5_000_000, 5000
WATER_DEEP = np.array((0, 15, 75), np.float32)
WATER_SHALLOW = np.array((35, 120, 165), np.float32)


PARAM_DEFAULTS = {
    "K_CURR": K_CURR, "V_CRIT": V_CRIT, "CURRENT_RADIUS": CURRENT_RADIUS, "V_CARRY": V_CARRY,
    "CARRY_ALPHA": CARRY_ALPHA, "DEPOSIT_FRACTION": DEPOSIT_FRACTION, "ANGLE_SIGMA": ANGLE_SIGMA,
    "ENERGY_SIGMA": ENERGY_SIGMA, "UNDERCUT_MAX": UNDERCUT_MAX, "SAND_HARDNESS": SAND_HARDNESS,
    "BREAKWATER_INDESTRUCTIBLE": BREAKWATER_INDESTRUCTIBLE, "BREAKWATER_HARDNESS": BREAKWATER_HARDNESS,
    "HARD_MIN": BASE_HARDNESS[0], "HARD_MAX": BASE_HARDNESS[1],
    "ROCK_MIN": ROCK_RANGE[0], "ROCK_MAX": ROCK_RANGE[1], "LAYER_WEIGHT": LAYER_WEIGHT,
}
_TUPLE_KEYS = ("HARD_MIN", "HARD_MAX", "ROCK_MIN", "ROCK_MAX")


def apply_params(p):
    """Записує параметри в константи модуля (викликається і в основному процесі, і в кожному воркері)."""
    p = {**PARAM_DEFAULTS, **p}
    g = globals()
    for k, v in p.items():
        if k not in _TUPLE_KEYS:
            g[k] = v
    g["BASE_HARDNESS"] = (p["HARD_MIN"], max(p["HARD_MAX"], p["HARD_MIN"] + 1))
    g["ROCK_RANGE"] = (p["ROCK_MIN"], max(p["ROCK_MAX"], p["ROCK_MIN"]))
    ROCK_WEIGHT["mixed"] = p["LAYER_WEIGHT"]


def height_attenuation(effective_height):
    """Частка навантаження після впливу ефективної висоти берега (0..1)."""
    return (1.0 + np.maximum(effective_height, 0.0) / HEIGHT_ATTEN_SCALE) ** (-HEIGHT_ATTEN_POWER)


def fclip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def fractal_noise(shape, rng, base_cells=3, max_cells=96, persistence=0.55):
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    total, amp, norm, cells = np.zeros(shape, np.float32), 1.0, 0.0, base_cells
    while cells <= max(base_cells, min(max_cells, min(h, w) // 3)):
        coarse = rng.random((cells + 1, cells + 1))
        total += amp * ndimage.map_coordinates(coarse, [yy * cells, xx * cells],
                                               order=3, mode="nearest")
        norm += amp
        amp *= persistence
        cells *= 2
    total /= norm
    return (total - total.min()) / (total.max() - total.min() + 1e-9)


def make_layers(shape, rng):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]] / max(shape)
    angle = rng.uniform(0, np.pi)
    along = xx * np.cos(angle) + yy * np.sin(angle)
    warp = fractal_noise(shape, rng, max_cells=12)
    bands = 0.5 + 0.5 * np.sin(2 * np.pi * (rng.uniform(2.5, 5) * along + 1.2 * warp))
    return bands.astype(np.float32)


def rock_mix(rock, layers, white):
    if rock == "uniform":
        return np.full(white.shape, 0.5, np.float32)
    w = ROCK_WEIGHT[rock]
    return w * layers + (1 - w) * white


def fill_land(matrix, sea_side, k=1.0, layers=None, rng=None, rock=ROCK_DEFAULT):
    rng = np.random.default_rng() if rng is None else rng
    matrix[matrix == 2] = 0
    hardness = np.zeros(matrix.shape, np.float32)
    boundary = matrix == 1
    if not boundary.any():
        return hardness, hardness

    labels, _ = ndimage.label(~boundary)
    edge = {"top": labels[0, :], "bottom": labels[-1, :],
            "left": labels[:, 0], "right": labels[:, -1]}[sea_side]
    sea_ids = np.unique(edge[edge > 0])
    if sea_ids.size == 0:
        return hardness, hardness
    enclosed = ~boundary & ~np.isin(labels, sea_ids)
    matrix[enclosed] = 2

    dist, (iy, ix) = ndimage.distance_transform_edt(~boundary, return_indices=True)
    layers = np.full(matrix.shape, 0.5, np.float32) if layers is None else layers
    white = rng.random(matrix.shape)[iy, ix]
    mix = rock_mix(rock, layers, white)
    ref = LAYER_WEIGHT * layers + (1 - LAYER_WEIGHT) * white
    base = BASE_HARDNESS[0] + (BASE_HARDNESS[1] - BASE_HARDNESS[0]) * mix
    base_ref = BASE_HARDNESS[0] + (BASE_HARDNESS[1] - BASE_HARDNESS[0]) * ref
    land = boundary | enclosed
    hardness[land] = (base + k * dist)[land]
    shape = np.zeros(matrix.shape, np.float32)
    shape[land] = (base_ref + dist)[land]
    return hardness, shape


# Орієнтири повзунка: 0 — рівнина, 33 — пагорби, 66 — змішаний, 100 — гори.
# Це КОЕФІЦІЄНТ характеру рельєфу, а не гарантований відсоток гірських клітинок.
RELIEF_ANCHORS = (0, 33, 66, 100)
RELIEF_NAMES = ("рівнинний", "пагорбистий", "змішаний", "гірський")


RELIEF_ALGORITHM = "v4"


def coastal_profile(land, base, field, ruggedness):
    """Неоднорідні схили: широкі пляжі, короткі схили та круті урвища.

    Поле характеру узбережжя задається окремо від базового рельєфу.
    """
    n = max(land.shape)
    g = float(fclip(ruggedness, 0, 100)) / 100
    inward = ndimage.distance_transform_edt(land)
    # Просторово плавний показник характеру узбережжя. Нормування саме
    # на прибережній смузі дозволяє отримати різні схили й на малих островах.
    band = land & (inward <= max(1.5, 0.045 * n))
    if not band.any():
        band = land
    lo, hi = np.quantile(field[band], (0.10, 0.90))
    score = fclip(0.5 + (field - (lo + hi) / 2) / max(float(hi - lo), 0.15), 0, 1)
    cliff = fclip((score - (0.55 - 0.35 * g)) / 0.42, 0, 1)
    cliff = cliff * cliff * (3 - 2 * cliff) * (0.15 + 0.85 * g)
    # На вузьких островах смуга не повинна займати всю ширину суші.
    wide = max(1.5, min(0.065 * n, 0.70 * float(inward.max())))
    width = np.maximum(1.0, wide * (1 - 0.85 * cliff))
    # Частка внутрішньої висоти, яка зберігається біля самої води.
    # Пологі ділянки опускаються низько, урвища можуть доходити до моря.
    floor = 0.02 + 0.90 * cliff ** 1.15
    t = fclip((inward - 0.5) / width, 0, 1)
    coast = floor + (1 - floor) * t * t * (3 - 2 * t)
    land_f = land.astype(np.float32)
    sigma = max(0.6, n / 380)
    # Згладжування лише по суші: нульові висоти води не створюють
    # додаткового однакового зниження вздовж усієї берегової лінії.
    weight = ndimage.gaussian_filter(land_f, sigma)
    return ndimage.gaussian_filter(base * coast * land_f, sigma) / np.maximum(weight, 1e-6) * land_f


def build_relief(matrix, hardness, layers=None, rng=None, rock=ROCK_DEFAULT,
                 ruggedness=45, algorithm=RELIEF_ALGORITHM):
    """Генерація плавного рельєфу незалежно від твердості й режиму породи.

    Однакові seed, геометрія та ruggedness => однакові висоти. Значення
    повзунка безперервно змінює розміри гірських зон, вираженість хребтів
    і пагорбів, а не просто множить готову висоту на число.
    """
    land = (hardness > 0) & (matrix > 0)
    if not land.any():
        return None
    n = max(matrix.shape)
    rng = np.random.default_rng() if rng is None else rng
    land_f = land.astype(np.float32)
    ruggedness = float(fclip(ruggedness, 0, 100))

    broad = fractal_noise(matrix.shape, rng, base_cells=2, max_cells=12, persistence=0.60)
    middle = fractal_noise(matrix.shape, rng, base_cells=4, max_cells=48, persistence=0.55)
    detail = fractal_noise(matrix.shape, rng, base_cells=8, max_cells=96, persistence=0.48)
    # Просторова маска утворює ЦІЛІСНІ гірські масиви, а не клітинковий шум.
    broad_weight = 0.8 if algorithm == RELIEF_ALGORITHM else 0.78
    middle_weight = 0.2 if algorithm == RELIEF_ALGORITHM else 0.22
    region = ndimage.gaussian_filter(broad_weight * broad + middle_weight * middle,
                                     sigma=max(0.75, n / 110))
    shares = (0.0, 0.06, 0.38, 0.82)
    target_share = float(np.interp(ruggedness, RELIEF_ANCHORS, shares))
    if target_share <= 0:
        highland = np.zeros_like(region)
    else:
        cutoff = float(np.quantile(region[land], 1 - target_share))
        highland = fclip((region - cutoff + 0.035) / 0.12, 0, 1)
        highland = highland * highland * (3 - 2 * highland)
    ridges = 1 - np.abs(2 * middle - 1)
    plain = 0.027 + 0.075 * (0.72 * broad + 0.28 * middle)
    hills = 0.095 + 0.32 * (0.65 * middle + 0.35 * detail)
    mixed = hills + highland * (0.40 + 0.22 * ridges)
    mountains = hills + highland * (0.57 + 0.24 * ridges)
    elev_base = np.interp(ruggedness, RELIEF_ANCHORS, [0, 1, 2, 3])
    profiles = (plain, hills, mixed, mountains)
    idx = min(2, int(elev_base))
    blend = elev_base - idx
    base = (1 - blend) * profiles[idx] + blend * profiles[idx + 1]

    d_water = ndimage.distance_transform_edt(~land)
    k = 0.85 * np.exp(-d_water / (0.03 * n))
    water = WATER_DEEP + (WATER_SHALLOW - WATER_DEEP) * k[..., None]
    water *= (0.93 + 0.14 * broad)[..., None]
    foam = 0.22 * fclip(1.6 - d_water, 0, 1)[..., None]
    water = water * (1 - foam) + 240 * foam

    grain = ndimage.gaussian_filter(rng.random(matrix.shape).astype(np.float32), 0.8)
    grain = (grain - grain.mean()) / (grain.std() + 1e-6)
    eroded = (WATER_DEEP + (WATER_SHALLOW - WATER_DEEP) * 0.85) * (0.93 + 0.14 * broad)[..., None]

    layers = np.full(matrix.shape, 0.5, np.float32) if layers is None else layers
    mix = rock_mix(rock, layers, rng.random(matrix.shape))
    rho = ROCK_RANGE[0] + (ROCK_RANGE[1] - ROCK_RANGE[0]) * mix

    if algorithm == "v2":
        # Точне відновлення збережених карт попередньої версії.
        inward = ndimage.distance_transform_edt(land)
        coast = fclip(inward / max(1.5, 0.025 * n), 0, 1)
        coast = coast * coast * (3 - 2 * coast)
        elev = ndimage.gaussian_filter(base * coast * land_f,
                                      sigma=max(0.6, n / 380)) * land_f
    elif algorithm == "v3":
        # Старі слоти зберігають попередню кореляцію схилів і гір.
        elev = coastal_profile(land, base, 0.35 * broad + 0.65 * middle, ruggedness)
    elif algorithm == RELIEF_ALGORITHM:
        # Окремий потік шуму; попередні поля породи та кольору не змінюються.
        coast_rng = np.random.default_rng(int(rng.integers(0, 2**63)))
        coast_noise = fractal_noise(matrix.shape, coast_rng, base_cells=4,
                                    max_cells=48, persistence=0.55)
        elev = coastal_profile(land, base, coast_noise, ruggedness)
    else:
        raise ValueError(f"Невідомий алгоритм рельєфу: {algorithm}")
    elev = fclip(elev, 0, 1).astype(np.float32)

    return {"elev": elev, "land": land, "n": n, "rho": rho.astype(np.float32),
            "rock": mix.astype(np.float32), "ruggedness": ruggedness,
            "water": water.astype(np.float32), "grain": grain,
            "eroded": fclip(eroded, 0, 255).astype(np.uint8)}


# Для старих слотів без поля relief_algorithm: відтворюємо ПОПЕРЕДНІ
# початкові висоти без перегенерації новим алгоритмом.

def build_relief_legacy(matrix, hardness, layers=None, rng=None, rock=ROCK_DEFAULT):
    land = (hardness > 0) & (matrix > 0)
    if not land.any():
        return None
    n = max(matrix.shape)
    rng = np.random.default_rng() if rng is None else rng
    land_f = land.astype(np.float32)

    sigma = max(1.0, n / 150)
    smooth = ndimage.gaussian_filter(hardness * land_f, sigma) / (
        ndimage.gaussian_filter(land_f, sigma) + 1e-6)
    noise = fractal_noise(matrix.shape, rng)
    base = 0.6 * fclip(smooth / (0.18 * n), 0, 1) + 0.4 * noise
    dist_in = ndimage.gaussian_filter(ndimage.distance_transform_edt(land), max(1.0, n / 200))
    cf = fclip(dist_in / max(2.0, 0.05 * n), 0, 1)
    cf = cf * cf * (3 - 2 * cf)
    elev = ndimage.gaussian_filter(base * cf * land_f, max(1.0, n / 250)) * land_f

    d_water = ndimage.distance_transform_edt(~land)
    k = 0.85 * np.exp(-d_water / (0.03 * n))
    water = WATER_DEEP + (WATER_SHALLOW - WATER_DEEP) * k[..., None]
    water *= (0.93 + 0.14 * noise)[..., None]
    foam = 0.22 * fclip(1.6 - d_water, 0, 1)[..., None]
    water = water * (1 - foam) + 240 * foam

    grain = ndimage.gaussian_filter(rng.random(matrix.shape).astype(np.float32), 0.8)
    grain = (grain - grain.mean()) / (grain.std() + 1e-6)
    eroded = (WATER_DEEP + (WATER_SHALLOW - WATER_DEEP) * 0.85) * (0.93 + 0.14 * noise)[..., None]

    layers = np.full(matrix.shape, 0.5, np.float32) if layers is None else layers
    mix = rock_mix(rock, layers, rng.random(matrix.shape))
    rho = ROCK_RANGE[0] + (ROCK_RANGE[1] - ROCK_RANGE[0]) * mix

    return {"ruggedness": None, "elev": elev.astype(np.float32), "land": land, "n": n, "rho": rho.astype(np.float32),
            "rock": mix.astype(np.float32),
            "water": water.astype(np.float32), "grain": grain,
            "eroded": fclip(eroded, 0, 255).astype(np.uint8)}


def relief_statistics(relief, min_h, max_h, sim=None):
    """Об'єктивні показники рельєфу і частки втрат за ПОЧАТКОВИМИ висотами.

    Схил у метрах на клітинку — це перепад висоти в модельній сітці,
    а не фізичний кут у градусах (розмір клітинки в метрах невідомий).
    """
    if relief is None or not np.any(relief['land']):
        return None
    land = relief['land']
    elev = relief['elev']
    values = min_h + elev[land] * (max_h - min_h)
    h = np.where(land, min_h + elev * (max_h - min_h), float(min_h))
    dy, dx = np.gradient(h)
    slope = np.hypot(dx, dy)
    shore = land & (ndimage.distance_transform_edt(land) <= 2.5)
    # Класифікація ВІДНОСНА до вказаного діапазону висот; це не абсолютний
    # геоморфологічний стандарт, а відтворюваний числовий критерій моделі.
    counts = np.array([np.count_nonzero(land & (elev < .22)),
                       np.count_nonzero(land & (elev >= .22) & (elev < .58)),
                       np.count_nonzero(land & (elev >= .58))], dtype=int)
    edges = np.linspace(min_h, max_h, 7)
    height_counts = np.histogram(values, bins=edges)[0]
    lost = np.zeros(land.shape, dtype=bool)
    if sim is not None:
        lost = land & ((sim.h <= 0) | sim.sand)
    lost_counts = np.histogram(h[lost], bins=edges)[0]
    percent_lost = np.divide(100 * lost_counts, height_counts,
                             out=np.full(6, np.nan), where=height_counts > 0)
    slope_edges = (0, 50, 200, float('inf'))
    shore_counts = np.zeros(3, np.int64)
    shore_lost = np.zeros(3, np.int64)
    for i in range(3):
        group = shore & (slope >= slope_edges[i]) & (slope < slope_edges[i+1])
        shore_counts[i] = np.count_nonzero(group)
        shore_lost[i] = np.count_nonzero(group & lost)
    shore_erosion = np.divide(100 * shore_lost, shore_counts,
                             out=np.full(3, np.nan), where=shore_counts > 0)
    return dict(average_height=float(np.mean(values)), max_height=float(np.max(values)),
                min_height=float(np.min(values)), height_range=float(np.ptp(values)),
                average_slope=float(np.mean(slope[land])),
                coastal_slope=float(np.mean(slope[shore])) if shore.any() else 0.0,
                shares=100 * counts / max(1, land.sum()),
                edges=edges, height_counts=height_counts,
                height_percent=100 * height_counts / max(1, land.sum()),
                lost_counts=lost_counts, erosion_percent=percent_lost,
                shore_counts=shore_counts, shore_erosion=shore_erosion,
                land_total=int(land.sum()), shore_total=int(shore.sum()))


CELLS = ("h", "g", "h0", "z", "et", "sand", "hits", "en")
# Як часто (у кроках) оновлюється облік часу, проведеного клітинкою на березі.
EXPO_EVERY = 20


def coastline_length(sim):
    """Довжина берега в ребрах клітинок: лише внутрішній контакт суші та води.

    Хвилерізи не належать ні до суші, ні до води; зовнішній контур карти
    не додається до довжини берегової лінії.
    """
    land = (sim.h > 0) & (sim.g != 3)
    water = sim.h <= 0
    return int(np.count_nonzero(land[1:] & water[:-1]) +
               np.count_nonzero(land[:-1] & water[1:]) +
               np.count_nonzero(land[:, 1:] & water[:, :-1]) +
               np.count_nonzero(land[:, :-1] & water[:, 1:]))


class TraceRecorder:
    """Точний журнал змін на межах модельних кроків, без прорідження.

    Незмінні значення між записами не дублюються; кінцевий крок
    фіксується примусово. Числові буфери замість списків Python-об'єктів.
    """
    FIELDS = ('ticks', 'total', 'original', 'sand', 'coast', 'contacts', 'waves')

    def __init__(self, sim, interval=20, max_points=800):
        for name in self.FIELDS:
            setattr(self, name, array('d' if name in ('total', 'original', 'sand')
                                      else 'q' if name == 'contacts' else 'I'))
        self.record(sim, force=True)

    def rewind(self, tick):
        keep = bisect_right(self.ticks, tick)
        for name in self.FIELDS:
            del getattr(self, name)[keep:]

    def record(self, sim, force=False):
        t = sim.tick
        if self.ticks and t < self.ticks[-1]:
            self.rewind(t)
        a = sim.land_area_stats()
        denom = max(1, a['initial'])
        values = (100 * a['total'] / denom,
                  100 * a['remaining_original'] / denom,
                  100 * a['new_sand'] / denom, sim.cached_coastline(),
                  sim.contact_total,
                  bisect_left(sim.starts, t) if sim.waves_on else 0)
        if self.ticks and self.ticks[-1] == t:
            for key, val in zip(self.FIELDS[1:], values):
                getattr(self, key)[-1] = val
            return
        if not force and self.ticks and all(getattr(self, k)[-1] == v
                                            for k, v in zip(self.FIELDS[1:], values)):
            return
        self.ticks.append(t)
        for key, val in zip(self.FIELDS[1:], values):
            getattr(self, key).append(val)

    def snapshot(self):
        return SimpleNamespace(**{k: np.array(getattr(self, k), copy=True) for k in self.FIELDS})


def wave_rose(sim, sectors=16):
    """Гістограма напрямків НАДХОДЖЕННЯ хвиль (0° = північ).

    Рахуємо лише хвилі, чий старт був до поточного кроку; активні
    хвилі враховуються один раз, а не на кожному кроці їхнього руху.
    """
    counts = np.zeros(sectors, np.float64)
    power = np.zeros(sectors, np.float64)
    if not sim.waves_on or sim.tick <= 0:
        return counts, power
    for i in range(bisect_left(sim.starts, sim.tick)):
        direction = sim._at(sim.starts[i])[0]
        bearing = (MAIN_ANGLE[direction] + float(sim.jitters[i]) + 270) % 360
        j = int(((bearing + 180 / sectors) % 360) / 360 * sectors) % sectors
        counts[j] += 1
        power[j] += float(sim.energy(i))
    return counts, power


class ErosionSim:
    def __init__(self, grid, hardness, direction, rho, z, seed, period, intensity, sea_side):
        self.n = grid.shape[0]
        self.g, self.h = grid, hardness
        self.g_init, self.h_init = grid.copy(), hardness.copy()
        self.h0 = hardness.copy()
        self.et = np.full(grid.shape, -1, np.int32)
        # sed — матеріал на дні; susp — матеріал, що переноситься водою.
        self.sed = np.zeros(grid.shape, np.float64)
        self.susp = np.zeros(grid.shape, np.float64)
        self.sed_generated = 0.0
        self.sed_exported = 0.0
        self.sand = np.zeros(grid.shape, bool)
        self.hits = np.zeros(grid.shape, np.int32)
        self.en = np.zeros(grid.shape, np.float32)
        self.expo = np.zeros(grid.shape, np.int32)
        self.rho = rho.astype(np.float32)
        self.z = np.zeros(grid.shape, np.float32)
        self.set_heights(z)
        self.land0 = int(np.count_nonzero(hardness > 0))
        self.direction, self.seed, self.sea_side = direction, seed, sea_side
        self.period, self.intensity = period, intensity
        self.arrows, self.powers, self.cur_box = [], [], None
        self._flow_geometry = None
        self.waves_on, self.stalled = True, False
        self.history = deque(maxlen=MAX_HISTORY)
        self.keep_history = True
        self.reset()

    def set_heights(self, z):
        self.z[...] = z
        self.z_init = self.z.copy()

    def touch(self):
        self.sat = None
        self._flow = None
        self._geometry_stats = None
        self._coast_length = None
        self._neighbours = None
        self._current_targets = None
        self._shore = None

    def _clear_waves(self):
        self.starts, self.raws, self.jitters = [], [], []
        self.rays = {}

    def _at(self, t):
        return next(e[1:] for e in reversed(self.regime) if e[0] <= t)

    def set_regime(self, direction=None, period=None, intensity=None):
        self.direction = direction or self.direction
        self.period = period if period is not None else self.period
        self.intensity = intensity if intensity is not None else self.intensity
        T = self.tick
        self.regime = [e for e in self.regime if e[0] < T] + [(T, self.direction, self.period, self.intensity)]
        keep = bisect_left(self.starts, T)
        del self.starts[keep:], self.raws[keep:], self.jitters[keep:]
        for i in [i for i in self.rays if i >= keep]:
            del self.rays[i]

    def energy(self, i):
        return self.raws[i] * self._at(self.starts[i])[2]

    def reset(self):
        self.g[...], self.h[...] = self.g_init, self.h_init
        self.h0[...], self.z[...] = self.h_init, self.z_init
        self.et.fill(-1)
        self.sed.fill(0)
        self.susp.fill(0)
        self.sed_generated = 0.0
        self.sed_exported = 0.0
        self.sand.fill(False)
        self.hits.fill(0)
        self.contact_total = 0
        self.en.fill(0)
        self.expo.fill(0)
        self.history.clear()
        self.stalled = False
        self.regime = [(0, self.direction, self.period, self.intensity)]
        self._clear_waves()
        self.touch()
        self.tick, self.finished, self.land_left = 0, False, self.land0

    def count_land(self):
        return int(np.count_nonzero((self.h > 0) & (self.g != 3)))

    def _snap(self, fields, flat):
        return ("cells", fields, flat, [getattr(self, f).flat[flat] for f in fields])

    def _save(self, undo, fields, flat):
        if self.keep_history:
            undo.append(self._snap(fields, flat))

    def _restore(self, snap):
        _, fields, flat, values = snap
        for f, v in zip(fields, values):
            getattr(self, f).flat[flat] = v

    def _frac(self, r0, r1, c0, c1):
        if self.sat is None:
            self.sat = np.zeros((self.n + 1, self.n + 1), np.int32)
            self.sat[1:, 1:] = (self.h <= 0).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        s = self.sat
        r0, r1, c0, c1 = (fclip(v, 0, self.n) for v in (r0, r1, c0, c1))
        water = s[r1, c1] - s[r0, c1] - s[r1, c0] + s[r0, c0]
        return water / np.maximum((r1 - r0) * (c1 - c0), 1)

    def exposure(self, rows, cols, wx, wy):
        if _water_fractions_jit is not None:
            if self.sat is None:
                self.sat = np.zeros((self.n + 1, self.n + 1), np.int32)
                self.sat[1:, 1:] = (self.h <= 0).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
            fractions = _water_fractions_jit(self.sat, rows, cols, EXPO_RADIUS, self.n)
            openness = fclip(2 * fractions[0], *OPEN_RANGE)
            gx = fractions[1] - fractions[2]
            gy = fractions[3] - fractions[4]
            return (openness * fclip(-(wx * gx + wy * gy), COS_MIN, 1)) ** EXPO_POWER
        R = EXPO_RADIUS
        r0, r1, c0, c1 = rows - R, rows + R + 1, cols - R, cols + R + 1
        openness = fclip(2 * self._frac(r0, r1, c0, c1), *OPEN_RANGE)
        gx = self._frac(r0, r1, cols + 1, c1) - self._frac(r0, r1, c0, cols)
        gy = self._frac(rows + 1, r1, c0, c1) - self._frac(r0, rows, c0, c1)
        return (openness * fclip(-(wx * gx + wy * gy), COS_MIN, 1)) ** EXPO_POWER

    def _track_exposure(self, undo):
        """Скільки кроків клітинка суші межує з водою. На ерозію не впливає."""
        if self._shore is None:
            wet = ndimage.binary_dilation(self.h <= 0, np.ones((3, 3), bool))
            self._shore = np.flatnonzero(wet & (self.h > 0) & (self.g != 3))
        self._save(undo, ("expo",), self._shore)
        self.expo.ravel()[self._shore] += EXPO_EVERY

    def undercut(self, rows, cols):
        if _water_counts_jit is not None:
            water = _water_counts_jit(self.h, rows, cols)
        else:
            n, h, water = self.n, self.h, np.zeros(rows.size, np.int32)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a or b:
                        r, c = rows + a, cols + b
                        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
                        water += ok & (h[fclip(r, 0, n - 1), fclip(c, 0, n - 1)] <= 0)
        x = fclip((water - UNDERCUT_FROM) / (8 - UNDERCUT_FROM), 0, 1)
        return 1 + (UNDERCUT_MAX - 1) * x * x

    def set_arrows(self, arrows):
        n = self.n
        self.arrows = [tuple(float(v) for v in a) for a in arrows if math.hypot(a[2] - a[0], a[3] - a[1]) >= 2]
        self.powers = [float(fclip(math.hypot(a[2] - a[0], a[3] - a[1]) / (CURRENT_LEN_FRAC * n),
                                     CURRENT_MIN, CURRENT_MAX)) for a in self.arrows]
        if self.arrows:
            m = int(np.ceil(CURRENT_RADIUS)) + 2
            xs = [v for a in self.arrows for v in (a[0], a[2])]
            ys = [v for a in self.arrows for v in (a[1], a[3])]
            self.cur_box = (max(int(min(ys)) - m, 0), min(int(max(ys)) + m + 1, n),
                            max(int(min(xs)) - m, 0), min(int(max(xs)) + m + 1, n))
        self._flow_geometry = None
        self.touch()

    def _stop(self, x1, y1, ux, uy, length):
        n, k = self.n, np.arange(0, length + CURRENT_RADIUS, 0.5)
        r, c = np.rint(y1 + uy * k).astype(int), np.rint(x1 + ux * k).astype(int)
        inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        blocked = np.flatnonzero(inside & (self.h[fclip(r, 0, n - 1), fclip(c, 0, n - 1)] > 0))
        return k[blocked[0]] if blocked.size else length + CURRENT_RADIUS

    def flow_field(self):
        if self._flow is None:
            self._flow = self._compute_flow()
        return self._flow

    def _compute_flow(self):
        out = np.zeros((self.n, self.n, 2), np.float32)
        if not self.arrows:
            return out
        r0, r1, c0, c1 = self.cur_box
        water = self.h[r0:r1, c0:c1] <= 0
        # Геометрія стрілок не залежить від руйнування берега. Зберігаємо
        # лише клітинки ненульової ваги, напрямок та відстань уздовж стрілки.
        # Після зміни суші знову визначаємо першу перешкоду і згладжуємо поле.
        if self._flow_geometry is None:
            yy, xx = np.mgrid[r0:r1, c0:c1]
            geometry = []
            for (x1, y1, x2, y2), power in zip(self.arrows, self.powers):
                length = math.hypot(x2 - x1, y2 - y1)
                ux, uy = (x2 - x1) / length, (y2 - y1) / length
                px, py = xx - x1, yy - y1
                t = px * ux + py * uy
                tc = fclip(t, 0, length)
                d = np.hypot(px - tc * ux, py - tc * uy)
                weight = fclip(1 - d / CURRENT_RADIUS, 0, 1)
                indices = np.flatnonzero(weight)
                contributions = (power * weight.ravel()[indices])[:, None] * np.array((ux, uy), np.float32)
                geometry.append((x1, y1, ux, uy, length, indices, t.ravel()[indices], contributions))
            self._flow_geometry = geometry
        total = np.zeros(water.shape + (2,), np.float32)
        flat = total.reshape(-1, 2)
        for x1, y1, ux, uy, length, indices, t, contributions in self._flow_geometry:
            active = t <= self._stop(x1, y1, ux, uy, length)
            flat[indices[active]] += contributions[active]
        mag = np.hypot(total[..., 0], total[..., 1])
        total *= np.minimum(1, CURRENT_MAX / np.maximum(mag, 1e-6))[..., None]
        total *= water[..., None]
        wet = ndimage.gaussian_filter(water.astype(np.float32), CURRENT_SMOOTH)
        denom = np.maximum(wet, 1e-3)
        for k in (0, 1):
            total[..., k] = ndimage.gaussian_filter(total[..., k], CURRENT_SMOOTH) / denom
        total *= water[..., None]
        out[r0:r1, c0:c1] = total
        return out

    def _current_step(self, t, undo):
        if not self.arrows or t % CURRENT_EVERY:
            return 0, 0
        n = self.n
        if self._current_targets is None:
            F, n = self.flow_field(), self.n
            r0, r1, c0, c1 = self.cur_box
            h = self.h[r0:r1, c0:c1]
            wet = np.pad(h <= 0, 1)
            fx, fy = np.pad(F[r0:r1, c0:c1, 0], 1), np.pad(F[r0:r1, c0:c1, 1], 1)
            nbrs = ((slice(None, -2), slice(1, -1)), (slice(2, None), slice(1, -1)),
                    (slice(1, -1), slice(None, -2)), (slice(1, -1), slice(2, None)))
            count = sum(wet[s_].astype(np.int32) for s_ in nbrs)
            mx, my = sum(fx[s_] for s_ in nbrs), sum(fy[s_] for s_ in nbrs)
            mag = np.hypot(mx, my) / np.maximum(count, 1)
            shore = (h > 0) & (self.g[r0:r1, c0:c1] != 3) & (count > 0) & (mag > V_CRIT)
            rows, cols = np.nonzero(shore)
            self._current_targets = (rows + r0, cols + c0, mag[shore])
        R, C, magnitudes = self._current_targets
        self.stalled = not R.size
        if not R.size:
            return 0, 0
        self._save(undo, ('h', 'hits', 'en'), R * n + C)
        old_h = self.h[R, C]
        fz = height_attenuation(self.z[R, C] * old_h / self.h0[R, C])
        force = K_CURR * CURRENT_EVERY * (magnitudes - V_CRIT) ** 2 * fz
        self.contact_total += R.size
        self.hits[R, C] += 1
        self.en[R, C] += force
        damage = force / self.rho[R, C]
        return self._apply(R, C, np.maximum(old_h - damage, 0), t, CURRENT_ID, undo)

    def _ensure(self, t):
        while not self.starts or self.starts[-1] <= t:
            i = len(self.starts)
            rng = np.random.default_rng([self.seed, i])
            need = 1 + rng.uniform(-WAVE_JITTER, WAVE_JITTER)
            raw = min(ENERGY_CAP, rng.lognormal(-ENERGY_SIGMA ** 2 / 2, ENERGY_SIGMA))
            jitter = fclip(rng.normal(0, ANGLE_SIGMA), -ANGLE_MAX, ANGLE_MAX)
            start, acc = (self.starts[-1] if i else 0), 0.0
            while i and acc < need:
                start += 1
                acc += 1 / self._at(start)[1]
            self.starts.append(start)
            self.raws.append(raw)
            self.jitters.append(jitter)

    def _ray(self, i):
        if i not in self.rays:
            n = self.n
            a = np.radians(MAIN_ANGLE[self._at(self.starts[i])[0]] + self.jitters[i])
            wx, wy = np.cos(a), np.sin(a)
            length = n * (abs(wx) + abs(wy))
            count = int(length / RAY_SPACING) + 2
            noise = np.random.default_rng([self.seed, i, 1]).normal(0, 1, count)
            smooth = ndimage.gaussian_filter1d(noise, SCATTER_CORR, mode="reflect")
            tau = smooth * np.tan(np.radians(RAY_SCATTER)) * np.sqrt(2 * np.sqrt(np.pi) * SCATTER_CORR)
            dq = length / WAVE_TICKS
            K = max(1, int(np.ceil(dq / SAMPLE_STEP)))
            self.rays[i] = SimpleNamespace(
                dq=dq, offsets=(np.arange(K) + 0.5) / K,
                wx=wx, wy=wy, length=length, tau=tau, state=np.zeros(count, np.int8),
                u=(np.arange(count) - (count - 1) / 2) * RAY_SPACING,
                x0=(n - 1) / 2 - wx * length / 2, y0=(n - 1) / 2 - wy * length / 2)
        return self.rays[i]

    def active_waves(self, t):
        self._ensure(t)
        out = []
        for i in range(bisect_right(self.starts, t) - 1, -1, -1):
            if self.starts[i] + WAVE_TICKS <= t:
                break
            out.append(i)
        return out

    def waves_launched(self):
        self._ensure(self.tick)
        return bisect_right(self.starts, self.tick)

    def wave_progress(self):
        i = self.waves_launched() - 1
        return 1.0 if i < 0 else min(1.0, (self.tick - self.starts[i]) / WAVE_TICKS)

    def fronts(self):
        out, n = [], self.n
        for i in self.active_waves(self.tick):
            ray = self._ray(i)
            q = (self.tick - self.starts[i]) * ray.length / WAVE_TICKS
            x, y = ray.x0 + ray.wx * q - ray.wy * ray.u, ray.y0 + ray.wy * q + ray.wx * ray.u
            ok = (ray.state != 2) & (x >= -0.5) & (x < n - 0.5) & (y >= -0.5) & (y < n - 0.5)
            edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
            out += [np.column_stack((x[a:b], y[a:b])) for a, b in zip(edges[::2], edges[1::2]) if b - a > 1]
        return out

    def land_fraction(self):
        return self.land_left / max(1, self.land0)

    def land_area_stats(self):
        """Склад поточної суші: вціліла початкова порода й нова піщана суша.

        Нова піщана клітинка рахується як нова навіть у точці, де колись
        була початкова суша. Хвилерізи до площі суші не зараховуються.
        """
        if self._geometry_stats is None:
            land_now = (self.h > 0) & (self.g != 3)
            new_sand = land_now & self.sand
            initial_land = (self.h_init > 0) & (self.g_init != 3)
            original = land_now & initial_land & ~self.sand
            self._geometry_stats = {
                "initial": self.land0,
                "remaining_original": int(np.count_nonzero(original)),
                "new_sand": int(np.count_nonzero(new_sand)),
                "total": int(np.count_nonzero(land_now)),
            }
        return self._geometry_stats

    def cached_coastline(self):
        if self._coast_length is None:
            self._coast_length = coastline_length(self)
        return self._coast_length

    def sediment_totals(self):
        """Баланс модельованої частки наносів (без решти розмитої породи)."""
        return dict(generated=self.sed_generated, suspended=float(self.susp.sum()),
                    deposited=float(self.sed.sum()), sand=int(self.sand.sum()),
                    exported=self.sed_exported)

    def _wave_drift(self, t):
        """Середній напрямок активних хвиль із фактичним кутовим розкидом."""
        if not self.waves_on:
            return 0.0, 0.0
        active = self.active_waves(t)
        if not active:
            return 0.0, 0.0
        vx = vy = weight = 0.0
        for i in active:
            direction = self._at(self.starts[i])[0]
            angle = math.radians(MAIN_ANGLE[direction] + self.jitters[i])
            power = self.energy(i)
            vx += power * math.cos(angle)
            vy += power * math.sin(angle)
            weight += power
        # Інтенсивніші хвилі переносять більше матеріалу за один підкрок.
        return vx / len(active), vy / len(active)

    def _sediment_step(self, t, undo):
        """Перенесення суспензії, осідання на дно і нарощування піщаної суші."""
        n = self.n
        source = np.flatnonzero(self.susp.ravel() > 0)
        if not source.size:
            return 0
        row, col = source // n, source % n
        flow = self.flow_field()
        wx, wy = self._wave_drift(t)
        speed = np.hypot(flow[row, col, 0], flow[row, col, 1])
        # Старі налаштування «Поріг переносу» і «Дальність переносу»
        # продовжують керувати саме переносом, а не силою ерозії.
        carrying = np.where(speed >= V_CARRY, SEDIMENT_CURRENT_DRIFT * CARRY_ALPHA / 25.0, 0.0)
        fx = carrying * flow[row, col, 0] + SEDIMENT_WAVE_DRIFT * wx
        fy = carrying * flow[row, col, 1] + SEDIMENT_WAVE_DRIFT * wy
        # За один підкрок не переносимо більше 90% вмісту клітинки:
        # це запобігає негативним значенням і зберігає матеріальний баланс.
        share_x = np.minimum(np.abs(fx), 0.45)
        share_y = np.minimum(np.abs(fy), 0.45)
        original = self.susp.ravel()[source].copy()
        amounts = (original * share_x, original * share_y)
        targets, valid, blocked, outside = [], [], [], []
        for nr, nc, amount in ((row, col + np.sign(fx).astype(np.int32), amounts[0]),
                               (row + np.sign(fy).astype(np.int32), col, amounts[1])):
            out = (nr < 0) | (nr >= n) | (nc < 0) | (nc >= n)
            tr = np.clip(nr, 0, n - 1)
            tc = np.clip(nc, 0, n - 1)
            solid = ~out & (self.h[tr, tc] > 0)
            good = ~out & ~solid & (amount > 0)
            targets.append(tr * n + tc)
            valid.append(good)
            blocked.append(solid)
            outside.append(out)
        affected = np.unique(np.concatenate([source] +
                             [dest[good] for dest, good in zip(targets, valid)]))
        self._save(undo, ("susp", "sed"), affected)

        susp = self.susp.ravel()
        susp[source] = original - amounts[0] - amounts[1]
        for amount, dest, good, solid, out in zip(amounts, targets, valid, blocked, outside):
            susp[source] += amount * solid
            if good.any():
                np.add.at(susp, dest[good], amount[good])
            self.sed_exported += float(amount[out].sum())

        # Осідання уповільнюється за сильнішого руху води. Біля берега
        # ймовірність осідання вища; за межами берега нанос не зникає.
        ar, ac = affected // n, affected % n
        if self._neighbours is None:
            self._neighbours = ndimage.convolve((self.h > 0).astype(np.uint8),
                                                np.ones((3, 3), np.uint8), mode="constant")
        neighbours = self._neighbours
        flow_speed = np.hypot(flow[ar, ac, 0] + wx * SEDIMENT_WAVE_DRIFT,
                              flow[ar, ac, 1] + wy * SEDIMENT_WAVE_DRIFT)
        propensity = np.where(neighbours[ar, ac] > 0, SEDIMENT_COAST_SETTLE,
                              SEDIMENT_OPEN_SETTLE) / (1 + 2.5 * flow_speed)
        settling = susp[affected] * propensity
        susp[affected] -= settling
        # Матеріал осідає в поточній або сусідній водній клітинці,
        # віддаючи перевагу захищеній прибережній ділянці та наявній мілині.
        # Перенесення локальне (не більш як на одну клітинку), не миттєве.
        bed_target = affected.copy()
        score = neighbours[ar, ac] + 2.0 * np.minimum(self.sed[ar, ac], 1.0)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            br, bc = ar + dy, ac + dx
            inside = (br >= 0) & (br < n) & (bc >= 0) & (bc < n)
            br = np.clip(br, 0, n - 1)
            bc = np.clip(bc, 0, n - 1)
            candidate = neighbours[br, bc] + 2.0 * np.minimum(self.sed[br, bc], 1.0) - 0.1
            take = inside & (self.h[br, bc] <= 0) & (candidate > score)
            bed_target[take] = (br * n + bc)[take]
            score[take] = candidate[take]
        # Додаткові донні клітинки теж включаємо в історію відкату.
        self._save(undo, ("sed",), np.unique(bed_target))
        np.add.at(self.sed.ravel(), bed_target, settling)
        # Дуже малі залишки переносимо на дно, а не відкидаємо.
        tiny = susp[affected] < SEDIMENT_EPS
        if tiny.any():
            self.sed.ravel()[affected[tiny]] += susp[affected[tiny]]
            susp[affected[tiny]] = 0.0

        # Нові піщані клітинки можливі лише поблизу існуючого берега.
        deposit_sites = np.union1d(affected, bed_target)
        born = deposit_sites[(self.h.ravel()[deposit_sites] <= 0) &
                             (neighbours.ravel()[deposit_sites] >= DEPOSIT_MIN_LAND) &
                             (self.sed.ravel()[deposit_sites] >= 1.0)]
        if born.size:
            self._save(undo, ('h', 'g', 'h0', 'z', 'sand'), born)
            bed = self.sed.ravel()
            bed[born] -= 1.0
            # Якщо нова суша утворилась під суспензією, надлишок
            # залишається в її донних відкладах (баланс не губиться).
            bed[born] += susp[born]
            susp[born] = 0.0
            self.h.ravel()[born] = SAND_HARDNESS
            self.h0.ravel()[born] = SAND_HARDNESS
            self.g.ravel()[born] = 2
            self.z.ravel()[born] = SAND_Z
            self.sand.ravel()[born] = True
            self.touch()
        return int(born.size)

    def _apply(self, R, C, new_h, t, wid, undo):
        self.h[R, C] = new_h
        dead = new_h <= 0
        if not dead.any():
            return 0, 0
        dr, dc = R[dead], C[dead]
        rock = self.g[dr, dc] != 3
        old_sand = self.sand[dr, dc].copy()
        self._save(undo, ('g', 'sand', 'et'), dr * self.n + dc)
        self.g[dr, dc], self.sand[dr, dc], self.et[dr, dc] = 0, False, t
        self.touch()
        if rock.any():
            sr, sc = dr[rock], dc[rock]
            flat = sr * self.n + sc
            self._save(undo, ("susp", "sed"), flat)
            # Початкова порода утворює задану частку наносів.
            # Повторне руйнування піщаної клітинки повертає всю її масу.
            sand_before = old_sand[rock]
            produced = np.where(sand_before, 1.0, DEPOSIT_FRACTION)
            self.sed_generated += float((~sand_before).sum() * DEPOSIT_FRACTION)
            self.susp[sr, sc] += produced + self.sed[sr, sc]
            self.sed[sr, sc] = 0.0
        return int(rock.sum()), 0

    def step_forward(self):
        if self.finished:
            return False
        t, n, h = self.tick, self.n, self.h
        undo, dead_total, born_total = [], 0, 0
        if self.keep_history:
            undo.append(("sed_stats", self.sed_generated, self.sed_exported, self.stalled))
        if t % EXPO_EVERY == 0:
            self._track_exposure(undo)
        for i in (self.active_waves(t) if self.waves_on else ()):
            ray = self._ray(i)
            if _ray_hits_jit is not None:
                sea = {"left": 0, "right": 1, "top": 2, "bottom": 3}[self.sea_side]
                changed, old_state, hits = _ray_hits_jit(h, ray.state, ray.u, ray.tau, ray.offsets, ray.dq, ray.x0, ray.y0, ray.wx, ray.wy, t-self.starts[i], sea)
                if self.keep_history and changed.size:
                    undo.append(("ray", i, changed, old_state))
                if not hits.size:
                    continue
                flat = np.unique(hits)
            else:
                live = np.flatnonzero(ray.state != 2)
                if not live.size:
                    continue
                q = (t - self.starts[i] + ray.offsets) * ray.dq
                lat = ray.u[live, None] + ray.tau[live, None] * q
                r = np.rint(ray.y0 + ray.wy * q + ray.wx * lat).astype(np.int32)
                c = np.rint(ray.x0 + ray.wx * q - ray.wy * lat).astype(np.int32)
                inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
                if not inside.any():
                    continue
                np.clip(r, 0, n - 1, out=r)
                np.clip(c, 0, n - 1, out=c)
                land = inside & (h[r, c] > 0)

                state = ray.state[live]
                old_state = state.copy()
                fresh_rows = np.flatnonzero((state == 0) & inside.any(1))
                if fresh_rows.size:
                    first = inside[fresh_rows].argmax(1)
                    er, ec = r[fresh_rows, first], c[fresh_rows, first]
                    if self.sea_side == "left":
                        sea = ec == 0
                    elif self.sea_side == "right":
                        sea = ec == n - 1
                    elif self.sea_side == "top":
                        sea = er == 0
                    else:
                        sea = er == n - 1
                    blocked = land[fresh_rows, first] & ~sea
                    land[fresh_rows[blocked]] = False
                    state[fresh_rows] = np.where(blocked, 2, 1)
                hit = land.any(1)
                state[hit] = 2
                changed = state != old_state
                if changed.any():
                    if self.keep_history:
                        undo.append(("ray", i, live[changed], old_state[changed]))
                    ray.state[live] = state
                if not hit.any():
                    continue

                k = land.argmax(1)[hit]
                flat = np.unique(r[hit, k] * n + c[hit, k])
            R, C = flat // n, flat % n
            self._save(undo, ('h', 'hits', 'en'), flat)
            old_h = h[R, C]
            bw = self.g[R, C] == 3
            strength = old_h / self.h0[R, C]
            fz = np.where(bw, 1.0, height_attenuation(self.z[R, C] * strength))
            force = (self.energy(i) * self.exposure(R, C, ray.wx, ray.wy) * fz
                     * np.where(bw, 1.0, self.undercut(R, C)))
            self.contact_total += R.size
            self.hits[R, C] += 1
            self.en[R, C] += force
            damage = force / np.where(bw, BREAKWATER_RHO, self.rho[R, C])
            if BREAKWATER_INDESTRUCTIBLE:
                damage[bw] = 0
            d, b = self._apply(R, C, np.maximum(old_h - damage, 0), t, i, undo)
            dead_total, born_total = dead_total + d, born_total + b

        d, b = self._current_step(t, undo)
        dead_total, born_total = dead_total + d, born_total + b
        if t % SEDIMENT_EVERY == 0:
            born_total += self._sediment_step(t, undo)

        if self.keep_history:
            self.history.append(undo)
        self.tick += 1
        # Промені завершених хвиль потрібні тільки в межах доступного відкату.
        # Рідкісне очищення не додає роботи на кожному кроці.
        if self.tick % 256 == 0:
            oldest = self.tick - len(self.history) if self.keep_history else self.tick
            expired = bisect_right(self.starts, oldest - WAVE_TICKS)
            for i in tuple(self.rays):
                if i < expired:
                    del self.rays[i]
        self.direction, self.period, self.intensity = self._at(self.tick)
        self.land_left += born_total - dead_total
        # Без хвиль і дієвої течії завершуємо достроково лише тоді,
        # коли вже немає завислих наносів, які ще можуть пересуватися.
        self.finished = (self.land_left <= 0 or self.tick >= MAX_TICKS
                         or (not self.waves_on and (not self.arrows or self.stalled)
                             and born_total == 0 and not self.susp.any()))
        return True

    def step_back(self):
        if self.tick == 0 or not self.history:
            return False
        for e in reversed(self.history.pop()):
            if e[0] == "ray":
                self.rays[e[1]].state[e[2]] = e[3]
            elif e[0] == "sed_stats":
                self.sed_generated, self.sed_exported, self.stalled = e[1], e[2], e[3]
            else:
                self._restore(e)
        self.tick -= 1
        self.direction, self.period, self.intensity = self._at(self.tick)
        self.land_left = self.count_land()
        self.contact_total = int(self.hits.sum(dtype=np.int64))
        self.finished = False
        self.touch()
        return True

    def undo_wave(self):
        self._ensure(self.tick)
        began = bisect_left(self.starts, self.tick)
        target = self.starts[began - 1] if began else 0
        while self.tick > target and self.step_back():
            pass


def original_target_left(sim, threshold):
    """Максимальна кількість збережених початкових клітинок для порогу втрат.

    Цілочисельне обчислення не пропускає точний поріг через округлення float.
    Нульове значення порогу вимикає цю умову.
    """
    return sim.land0 * (100 - int(threshold)) // 100 if threshold > 0 else -1


def original_threshold_reached(sim, target_left):
    return (target_left >= 0 and
            sim.land_area_stats()['remaining_original'] <= target_left)


def run_chunk(sim, n_steps, target_left=-1, deadline=None, recorder=None):
    done = 0
    if original_threshold_reached(sim, target_left):
        return done, True
    while done < n_steps and not sim.finished:
        sim.step_forward()
        done += 1
        if recorder is not None:
            recorder.record(sim)
        if original_threshold_reached(sim, target_left):
            return done, True
        if deadline is not None and not done & 3 and time.perf_counter() > deadline:
            break
    return done, False


def summarize(sim, land, idx, t_hit, recorder=None):
    # «Розмито хоч раз» і «залишилось водою наприкінці» — різні події:
    # розмита клітинка може знову стати сушею завдяки наносам.
    if recorder is not None:
        recorder.record(sim, force=True)
    rose_counts, rose_power = wave_rose(sim)
    return SimpleNamespace(idx=idx, lost=(sim.et >= 0) & land,
                           lost_final=land & (sim.h <= 0),
                           en=sim.en.copy(), expo=sim.expo.copy(), frac=sim.land_fraction(),
                           t_hit=t_hit, ticks=sim.tick,
                           original_loss=100 * (sim.land0 - sim.land_area_stats()['remaining_original']) / max(1, sim.land0),
                           contacts=int(sim.contact_total), waves=int(rose_counts.sum()),
                           curve=recorder.snapshot() if recorder is not None else None,
                           rose_counts=rose_counts, rose_power=rose_power)


def run_job(job):
    apply_params(job.get("params", {}))
    sim = ErosionSim(job["grid"].copy(), job["hard"].copy(), job["direction"], job["rho"], job["z"],
                     job["seed"], job["period"], job["intensity"], job["sea_side"])
    sim.land0 = job["land0"]
    sim.keep_history = False
    sim.waves_on = job.get("waves_on", True)
    if job["arrows"]:
        sim.set_arrows(job["arrows"])
    sim.reset()
    thr = job["thr"]
    target = original_target_left(sim, thr)
    recorder = TraceRecorder(sim)
    limit = min(MAX_TICKS, job.get("steps", 0)) if job.get("steps", 0) > 0 else MAX_TICKS
    done, hit = run_chunk(sim, limit, target, recorder=recorder)
    return summarize(sim, job["land"], job["idx"], sim.tick if hit else None, recorder)
