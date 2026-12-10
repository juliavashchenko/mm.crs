import base64
import binascii
import csv
from functools import lru_cache
import json
import itertools
import math
import multiprocessing
import os
import time
import zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pygame
from scipy import ndimage

import erosion_core as core
from erosion_core import (BREAKWATER_HARDNESS, CURRENT_RADIUS, MAX_TICKS, ROCK_DEFAULT, ROCK_MODES, ROCK_TINT,
                          ErosionSim, build_relief, fill_land, make_layers, run_chunk, run_job, summarize)

WORKERS = max(1, (os.cpu_count() or 2) - 1)
FIELD, PA, PB = 600, 230, 290
WIDTH, HEIGHT = FIELD + PA + 2 * PB, FIELD + 170
# Постійна колонка слотів. Інтерфейс малюється у спільних логічних координатах
# і пропорційно масштабується до роздільності екрана без спотворення карти.
SLOT_COUNT, SLOT_W, SLOT_PIC = 20, 228, 42
TOTAL_WIDTH = SLOT_W + WIDTH
SLOT_DIR = Path(__file__).resolve().parent / "saved_initial_conditions"
SLOT_SCHEMA = 1
# Єдина палітра інтерфейсу: темний графіт + синій акцент.
UI_BG = (18, 25, 36)
UI_PANEL = (25, 34, 48)
UI_PANEL_ALT = (34, 46, 64)
UI_HEADER = (22, 32, 46)
UI_BORDER = (62, 81, 105)
UI_TEXT = (246, 249, 255)
UI_MUTED = (212, 224, 240)
UI_ACCENT = (71, 150, 246)
UI_ACCENT_HOVER = (99, 169, 255)
UI_ACCENT_TEXT = (151, 209, 255)
UI_BUTTON = (48, 64, 87)
UI_BUTTON_HOVER = (63, 84, 115)
UI_DISABLED = (34, 44, 60)
UI_DISABLED_TEXT = (205, 217, 232)
UI_WARNING = (255, 196, 99)
UI_ERROR = (244, 131, 132)
UI_SUCCESS = (117, 213, 166)
PANEL_BG, PANEL_GAP = UI_PANEL, UI_BORDER
SIZES = [40, 50, 60, 75, 100, 120, 150, 200, 300]
SEA = [("top", "зверху"), ("bottom", "знизу"), ("left", "ліворуч"), ("right", "праворуч")]
WAVES = [("right", "→"), ("left", "←"), ("down", "↓"), ("up", "↑")]
SEA_TO_WAVE = {"top": "down", "bottom": "up", "left": "right", "right": "left"}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TOOLS = [("coast", "берег"), ("wall", "хвилеріз"), ("current", "течія")]
HEIGHT_STEP, HEIGHT_LIMIT, REF_HEIGHT = 100, 4000, 2000

PART_N, PART_SPEED, PART_TAIL = 300, 0.3, 2.0
FLOW_SHOW = 0.15

FOAM_TICKS = 70
# Розрахунок і відображення незалежні. Короткі пакети залишають
# обробку подій чутливою; графіку оновлюємо за реальним часом.
SIM_FRAME_BUDGET = 0.025
RUN_FRAME_BUDGET = 0.025
MAP_REFRESH = 0.10
CHART_REFRESH = 0.25
IDLE_REFRESH = 1 / 30
NOMINAL_STEPS_PER_SECOND = 60

PALETTE = np.array([(0, 0, 50), (210, 190, 110), (0, 100, 0)], np.uint8)
TERRAIN_STOPS = np.array([0.00, 0.10, 0.28, 0.50, 0.70, 0.85, 1.00], np.float32)
TERRAIN_COLORS = np.array([
    (219, 205, 150), (170, 190, 100), (100, 160, 70), (45, 115, 55),
    (105, 90, 65), (135, 130, 125), (245, 245, 250)], np.float32)
SAND_COLOR = np.array((226, 208, 150), np.float32)
WALL_COLOR = np.array((110, 115, 120), np.float32)
HARD_COLOR = np.array((92, 98, 112), np.float32)
SOFT_COLOR = np.array((222, 182, 112), np.float32)

HEAT_STOPS = np.array([0.0, 0.5, 1.0])
HEAT_COLORS = np.array([(40, 150, 70), (240, 220, 60), (220, 40, 40)], np.float32)
MAP_BLEND = 0.75
RATE_TOP = 15.0

AVG_MODES = ("prob", "prob_final", "mean", "rate_mean", "coast")
SINGLE_MODES = ("time", "energy", "rate", "damage", "sediment")
MAP_LABELS = {
    None: "вимкнена", "time": "час", "energy": "навантаж.",
    "damage": "пошкодж.", "sediment": "наноси",
    "prob": "розмито хоч раз", "prob_final": "кінцева втрата",
    "rate": "інтенсивн.", "rate_mean": "сер. інтенсивн.",
    "mean": "сер. навантаж.", "coast": "берег", "compare": "порівняння",
}
COAST_BAND = (0.1, 0.9)
COAST_COLORS = {"cut": (255, 235, 90), "band": (255, 140, 30), "orig": (225, 225, 235)}
ACC_MODES = AVG_MODES
UIDS = itertools.count()

FIELD_MIN = {"seed": 0, "steps": 0, "runs": 0, "thr": 0}
FIELD_MAX = {"thr": 100}
FIELD_DIGITS = {"seed": 7, "steps": 6, "runs": 3, "thr": 3}

screen = display = font = font_small = font_title = font_section = clock = scaled = overlay = None

# Основні панелі й карта використовують координати сталого макета. Написи,
# навпаки, відкладаємо до останнього етапу: малюємо шрифтом безпосередньо на
# дисплеї у його реальних пікселях. Так smoothscale більше не розмиває літери.
TEXT_DRAW = []
FONT_FAMILY = 'dejavusans'
FONT_BASE_SIZES = {'regular': 17, 'small': 15, 'title': 20, 'section': 17}


def text_role(face):
    if face is font_title:
        return 'title'
    if face is font_section:
        return 'section'
    if face is font_small:
        return 'small'
    return 'regular'


def blit_caption(target, caption, face, ink, position=None, center=None, midleft=None):
    """Зберігає опорну точку тексту, а не приблизну координату його кута.

    Важливо: при масштабуванні шрифт змінює свої реальні метрики. Тому
    вирівнювання по центру виконуємо після растеризації на фізичному дисплеї.
    """
    if center is not None:
        x, y, anchor = *center, 'center'
    elif midleft is not None:
        x, y, anchor = *midleft, 'midleft'
    else:
        x, y, anchor = *position, 'topleft'
    dx = SLOT_W if target is screen else 0
    TEXT_DRAW.append((str(caption), text_role(face), tuple(ink),
                      x + dx, y, anchor))


@lru_cache(maxsize=40)
def screen_font(role, pixel_size):
    return pygame.font.SysFont(FONT_FAMILY, pixel_size, bold=role in ('title', 'section'))


@lru_cache(maxsize=1024)
def cached_glyph(role, pixel_size, caption, ink):
    return screen_font(role, pixel_size).render(caption, True, ink)


def draw_native_text(display_surface, viewport, items):
    """Рендерить написи в пікселях монітора, коректно центруючи кожний."""
    sx, sy = viewport.w / TOTAL_WIDTH, viewport.h / HEIGHT
    scale = min(sx, sy)
    old_clip = display_surface.get_clip()
    display_surface.set_clip(viewport)
    for caption, role, ink, x, y, centered in items:
        size = max(10, round(FONT_BASE_SIZES[role] * scale))
        glyph = cached_glyph(role, size, caption, ink)
        point = (viewport.x + round(x * sx), viewport.y + round(y * sy))
        # Не центрувати за шириною шрифту старого макета: через округлення
        # до цілих пікселів літера могла зсуватися на 1–3 px.
        if centered == 'center':
            dest = glyph.get_rect(center=point)
        elif centered == 'midleft':
            dest = glyph.get_rect(midleft=point)
        else:
            dest = point
        display_surface.blit(glyph, dest)
    display_surface.set_clip(old_clip)



def terrain_color(t):
    return np.stack([np.interp(t, TERRAIN_STOPS, TERRAIN_COLORS[:, c]) for c in range(3)], -1)


def rock_tint(color, rock):
    dev = (rock - 0.5) * 2
    a = (ROCK_TINT * np.abs(dev))[..., None]
    target = np.where((dev > 0)[..., None], HARD_COLOR, SOFT_COLOR)
    return color * (1 - a) + target * a


def render_terrain(relief, min_h, max_h):
    elev, land, n = relief["elev"], relief["land"], relief["n"]
    span = max_h - min_h

    gy, gx = np.gradient(elev * (span / REF_HEIGHT) * (0.12 * n))
    light = np.array((-0.6, -0.6, 0.55))
    light /= np.linalg.norm(light)
    shade = (-gx * light[0] - gy * light[1] + light[2]) / np.sqrt(gx * gx + gy * gy + 1) / light[2]
    factor = np.clip(1 + 0.9 * (shade - 1), 0.55, 1.4)
    relief["light"] = (factor * (1 + 0.04 * relief["grain"])).astype(np.float32)

    base = rock_tint(terrain_color((min_h + elev * span) / REF_HEIGHT), relief["rock"])
    rgb = base * relief["light"][..., None]
    return np.clip(np.where(land[..., None], rgb, relief["water"]), 0, 255).astype(np.uint8)


def colorize(matrix, hardness, terrain):
    if terrain is None:
        rgb = PALETTE[np.minimum(matrix, 2)].copy()
        rgb[matrix == 3] = WALL_COLOR.astype(np.uint8)
        return rgb
    rgb = terrain.copy()
    rgb[(matrix == 1) & (hardness == 0)] = PALETTE[1]
    rgb[matrix == 3] = WALL_COLOR.astype(np.uint8)
    return rgb


def erosion_view(rgb, relief, sim):
    hard, hard0, sand = sim.h.T, sim.h0.T, sim.sand.T
    land = relief["land"].T & ~sand
    damaged = land & (hard > 0) & (hard < hard0)
    if damaged.any():
        t = sim.z.T[damaged] * hard[damaged] / hard0[damaged] / REF_HEIGHT
        col = rock_tint(terrain_color(t), relief["rock"].T[damaged])
        rgb[damaged] = np.clip(col * relief["light"].T[damaged][:, None], 0, 255).astype(np.uint8)
    gone = (hard <= 0) & (sim.et.T >= 0)
    original = gone & land
    if original.any():
        rgb[original] = relief["eroded"].transpose(1, 0, 2)[original]
    if gone.any():
        age = sim.tick - sim.et.T[gone]
        foam = (0.55 * np.clip(1 - age / FOAM_TICKS, 0, 1))[:, None]
        rgb[gone] = (rgb[gone] * (1 - foam) + 255 * foam).astype(np.uint8)
    if sand.any():
        wear = (hard[sand] / hard0[sand])[:, None]
        tone = (1 + 0.04 * relief["grain"].T[sand])[:, None] * (0.7 + 0.3 * wear)
        rgb[sand] = np.clip(SAND_COLOR * tone, 0, 255).astype(np.uint8)
    # Донні відклади та завислі наноси: два різні запаси піску у воді.
    silt_amount = sim.sed.T + sim.susp.T
    silt = (hard <= 0) & (silt_amount > 0.02)
    if silt.any():
        a = np.clip(0.35 * silt_amount[silt], 0, 0.35)[:, None]
        rgb[silt] = (rgb[silt] * (1 - a) + SAND_COLOR * a).astype(np.uint8)
    wall = sim.g.T == 3
    if wall.any():
        wear = (hard[wall] / hard0[wall])[:, None]
        rgb[wall] = np.clip(WALL_COLOR * (0.55 + 0.45 * wear), 0, 255).astype(np.uint8)
    return rgb


def heat_color(v):
    return np.stack([np.interp(v, HEAT_STOPS, HEAT_COLORS[:, c]) for c in range(3)], -1)


def energy_scale(en, land):
    e = np.log1p(en)
    hit = e[land & (en > 0)]
    top = float(np.percentile(hit, 95)) if hit.size else 0.0
    return np.clip(e / top, 0, 1) if top > 0 else np.zeros(land.shape)


def rate_top():
    """Верх шкали інтенсивності: однаковий для всіх етапів за тих самих хвиль."""
    return RATE_TOP * s.intensity * 40 / s.period


def rate_values(en, expo):
    """Навантаження на 1000 кроків, поки клітинка межувала з водою."""
    return 1000 * en / np.maximum(expo, core.EXPO_EVERY)


def vulnerability_values(relief, sim, mode, avg=None):
    land = relief["land"]
    if mode == "rate":
        return np.clip(rate_values(sim.en, sim.expo) / rate_top(), 0, 1)
    if mode == "rate_mean":
        return np.clip(rate_values(avg.en, avg.expo) / rate_top(), 0, 1)
    if mode == "prob":
        return avg.dead / avg.n
    if mode == "prob_final":
        return avg.final_dead / avg.n
    if mode == "damage":
        original = land & (sim.g_init != 3)
        remaining = original & (sim.h > 0) & ~sim.sand
        damage = np.ones(sim.h.shape, np.float32)
        np.divide(sim.h, np.maximum(sim.h_init, 1e-6), out=damage, where=remaining)
        return np.clip(1.0 - damage, 0.0, 1.0) * remaining + (original & ~remaining)
    if mode == "mean":
        return energy_scale(avg.en / avg.n, land)
    if mode == "energy":
        return energy_scale(sim.en, land)
    v = np.where(sim.h > 0, 0.3 * np.clip(1 - sim.h / np.maximum(sim.h0, 1e-6), 0, 1), 0.0)
    dead = (sim.et >= 0) & land
    early = np.clip(1 - sim.et / max(sim.tick, 1), 0, 1)
    return np.where(dead, 0.35 + 0.65 * early, v)


def coast_view(rgb, relief, sim, avg, cut):
    land = relief["land"].T
    # Берег ПІСЛЯ серії: використовуємо кінцеву втрату, а не історію розмиву.
    p = (avg.final_dead / avg.n).T
    keep = land & (p < cut / 100 - 1e-9)
    lost = land & ~keep
    if lost.any():
        rgb[lost] = relief["eroded"].transpose(1, 0, 2)[lost]
    low, high = COAST_BAND
    safe, reach = land & (p < low), land & (p < high)
    band = reach & ~safe
    if band.any():
        rgb[band] = (0.7 * rgb[band] + 0.3 * np.array(COAST_COLORS["band"])).astype(np.uint8)
    solid = sim.g_init.T == 3

    def edge(mask):
        return mask & ~ndimage.binary_erosion(mask | solid, border_value=1)

    xx, yy = np.indices(land.shape)
    dashed = edge(land) & ((xx + yy) % 2 == 0)
    rgb[dashed] = COAST_COLORS["orig"]
    for mask, color in ((safe, "band"), (reach, "band"), (keep, "cut")):
        rgb[edge(mask)] = COAST_COLORS[color]
    return rgb


def sediment_view(rgb, sim):
    """Блакитний — завислі наноси, жовтий — донні; шкала 0..1 од. у клітинці."""
    water = sim.h.T <= 0
    suspension = np.clip(sim.susp.T, 0.0, 1.0)
    bed = np.clip(sim.sed.T, 0.0, 1.0)
    total = suspension + bed
    active = water & (total > 0.001)
    if active.any():
        sus, dep = suspension[active], bed[active]
        col = (sus[:, None] * np.array([40, 215, 255]) +
               dep[:, None] * np.array([255, 193, 65])) / (sus + dep)[:, None]
        alpha = (0.9 * np.clip(sus + dep, 0, 1))[:, None]
        rgb[active] = np.clip(rgb[active] * (1 - alpha) + col * alpha, 0, 255).astype(np.uint8)
    return rgb


def final_loss(sim, land):
    """Клітинки початкової суші, які зараз є водою (не новим піском)."""
    return land & (sim.h <= 0)


def geo_key():
    """Незмінні умови, необхідні для порівняння однієї геометрії."""
    return (s.n, s.built, s.sea, s.k, s.rock, s.minh, s.maxh,
            tuple((k, s.par[k]) for k in ("HARD_MIN", "HARD_MAX", "ROCK_MIN",
                                          "ROCK_MAX", "LAYER_WEIGHT")))


def comparable_geometry():
    ref = s.reference
    return (ref is not None and have() and not needs_fill() and
            geo_key() == ref.geometry and
            np.array_equal(s.relief["land"], ref.land))


def comparison_data():
    """Значення A-B: додатне = захист кращий у B; від'ємне = гірший."""
    ref = s.reference
    if ref is None or not comparable_geometry():
        return None
    if ref.kind == "series":
        if not (s.avg and s.avg.n and s.avg.uid != ref.avg_uid and s.thr == ref.thr
                and s.steps == ref.steps):
            return None
        current = s.avg.final_dead / s.avg.n
    else:
        if s.compare_B is None or s.compare_B.ref_uid != ref.uid:
            return None
        current = s.compare_B.lost
    return np.asarray(ref.lost - current, dtype=np.float32)


def compare_view(rgb, relief):
    diff = comparison_data()
    if diff is None:
        return rgb
    land = relief["land"].T
    d = diff.T[land]
    # Захищено у B = зелений, гірше у B = червоний, без різниці = без кольору.
    col = np.where((d >= 0)[:, None], np.array([45, 230, 90]), np.array([245, 65, 55]))
    a = (MAP_BLEND * np.abs(d))[:, None]
    rgb[land] = np.clip(rgb[land] * (1 - a) + col * a, 0, 255).astype(np.uint8)
    return rgb


def vulnerability_view(rgb, relief, sim, mode, avg=None):
    if mode == "coast":
        return coast_view(rgb, relief, sim, avg, s.pcut)
    if mode == "sediment":
        return sediment_view(rgb, sim)
    if mode == "compare":
        return compare_view(rgb, relief)
    land = relief["land"].T
    color = heat_color(vulnerability_values(relief, sim, mode, avg).T[land])
    alpha = MAP_BLEND
    rgb[land] = np.clip((1 - alpha) * rgb[land] + alpha * color, 0, 255).astype(np.uint8)
    return rgb


s = SimpleNamespace(size_i=len(SIZES) - 1, sea=0, wave=2, speed=5, minh=0, maxh=2000,
                    playing=False, acc=0.0, dirty=True, prev=None,
                    period=40, intensity=1.0, k=0.1, pcut=50,
                    rock=[r for r, _ in ROCK_MODES].index(ROCK_DEFAULT),
                    ruggedness=45, relief_algorithm=core.RELIEF_ALGORITHM, slider_drag=False,
                    relief_summary=None, relief_cache=None,
                    seed=1, built=None,
                    vmap=None, reference=None, compare_B=None,
                    steps=0, runs=0, run_left=0,
                    avg=None, batch=None,
                    thr=0, msg="", pool=None, parallel_ok=True,
                    last_draw=0.0, hit=None, hit_why="",
                    focus=None, edit="", fresh=False,
                    tool="coast",
                    pen=None, strokes=[], stroke=[],
                    arrows=[], arrow_a=None, cur_only=False, par=dict(core.PARAM_DEFAULTS),
                    flow_seen=None, flow_pts=np.zeros((0, 2), int), parts=None,
                    rng=np.random.default_rng(),
                    relief=None, terrain=None, sim=None,
                    view="model", charts_page="erosion", trace=None, rose_mode="count", series_metric="total",
                    graph_last=0.0, graph_cache=None, rose_cache=None, rose_last=0.0,
                    series_page=0, series_export_msg="",
                    slots=[None] * SLOT_COUNT, slot_images=[None] * SLOT_COUNT,
                    slot_menu=None, slot_menu_pos=(0, 0), dialog=None, popup=None,
                    legend_pos=None, legend_rect=None, legend_drag=None,
                    marks=[], marks_show=True, marks_edit=False, mark_input=None)

have = lambda: s.sim is not None
started = lambda: s.sim is not None and s.sim.tick > 0

def coast_needs_fill():
    return (have() and not started() and
            bool(np.any((s.grid == 1) != (s.sim.g_init == 1))))


def sea_needs_fill():
    return have() and SEA[s.sea][0] != s.sim.sea_side


def needs_fill():
    return coast_needs_fill() or sea_needs_fill()


can_play = lambda: s.sim is not None and not s.sim.finished and s.hit is None and not needs_fill()
busy = lambda: s.batch is not None
can_edit = lambda: not started() and not busy()
can_undo_line = lambda: not started() and not busy() and bool(s.strokes)
map_ok = lambda: started() or bool(s.avg and s.avg.n)


def map_visible():
    if s.vmap in AVG_MODES:
        return bool(s.avg and s.avg.n)
    if s.vmap == "compare":
        return s.reference is not None and map_ok()
    return bool(s.vmap) and started()


def stop():
    s.playing, s.acc, s.dirty, s.hit = False, 0.0, True, None
    cancel_batch()


def clear(size_i=None):
    if size_i is not None:
        s.size_i = size_i
        n = SIZES[size_i]
        s.grid, s.hard = np.zeros((n, n), np.uint8), np.zeros((n, n), np.float32)
        s.surf = pygame.Surface((n, n))
    else:
        s.grid.fill(0)
        s.hard.fill(0)
    s.n = SIZES[s.size_i]
    s.cell = FIELD // s.n
    s.relief = s.terrain = s.sim = s.prev = s.pen = s.parts = s.built = s.avg = s.vmap = None
    s.reference = s.compare_B = None
    s.trace, s.graph_cache = None, None
    s.relief_summary, s.relief_cache = None, None
    s.slider_drag = False
    s.relief_algorithm = core.RELIEF_ALGORITHM
    s.strokes, s.arrows = [], []
    s.marks, s.mark_input = [], None
    stop()


def heights():
    return s.minh + s.relief["elev"] * (s.maxh - s.minh)


def waves_off():
    return s.cur_only and bool(s.arrows)


def sync_arrows():
    if s.sim:
        s.sim.set_arrows(s.arrows)
        s.sim.waves_on = not waves_off()
    s.dirty = True


# (ключ, назва, опис, мін, макс, крок); RUN_PARAMS діють після скидання, BUILD_PARAMS перебудовують сушу
RUN_PARAMS = [
    ("K_CURR", "Сила течії", "руйнування берега течією", 0, 5, 0.25),
    ("V_CRIT", "Поріг течії", "слабша течія берег не руйнує", 0, 1, 0.05),
    ("CURRENT_RADIUS", "Ширина течії, кл.", "відстань дії від стрілки", 2, 15, 1),
    ("V_CARRY", "Поріг переносу", "мін. швидкість для зносу піску", 0.05, 1, 0.05),
    ("CARRY_ALPHA", "Дальність переносу", "наскільки далеко тягне пісок", 5, 60, 5),
    ("DEPOSIT_FRACTION", "Частка наносів", "частка розмитої породи, що стає переносним піском", 0, 1, 0.1),
    ("ANGLE_SIGMA", "Розкид кутів хвиль, °", "хаотичність напрямку хвиль", 0, 60, 5),
    ("ENERGY_SIGMA", "Мінливість хвиль", "розкид сили: штиль і шторм", 0, 1.5, 0.1),
    ("UNDERCUT_MAX", "Підмив мисів", "підсилення ударів по мисах", 1, 5, 0.5),
    ("SAND_HARDNESS", "Твердість піску", "міцність нанесеного піску", 5, 100, 5),
]
BUILD_PARAMS = [
    ("HARD_MIN", "Твердість: мін.", "найм'якші ділянки породи", 1, 100, 5),
    ("HARD_MAX", "Твердість: макс.", "найтвердіші ділянки породи", 20, 300, 10),
    ("ROCK_MIN", "Опір породи: мін.", "менше — руйнується швидше", 0.2, 1, 0.1),
    ("ROCK_MAX", "Опір породи: макс.", "більше — руйнується повільніше", 1, 3, 0.1),
    ("LAYER_WEIGHT", "Шаруватість", "частка шарів (порода «змішана»)", 0, 1, 0.1),
    ("BREAKWATER_HARDNESS", "Твердість хвилерізу", "міцність стінки хвилерізу", 20, 300, 20),
]
PARAM_LIMITS = {p[0]: p[3:] for p in RUN_PARAMS + BUILD_PARAMS}


def apply_par(refill):
    core.apply_params(s.par)
    if refill and have():
        fill(keep_walls=True)
    elif s.sim:
        s.sim.reset()
        s.trace = core.TraceRecorder(s.sim)
        sync_arrows()
    s.dirty = True


def change_par(name, d):
    lo, hi, step = PARAM_LIMITS[name]
    s.par[name] = round(min(hi, max(lo, s.par[name] + d * step)), 3)
    apply_par(name in {q[0] for q in BUILD_PARAMS})


def toggle_wall_break():
    s.par["BREAKWATER_INDESTRUCTIBLE"] = not s.par["BREAKWATER_INDESTRUCTIBLE"]
    apply_par(False)


def reset_par():
    s.par.clear()
    s.par.update(core.PARAM_DEFAULTS)
    s.ruggedness = 45
    s.relief_algorithm = core.RELIEF_ALGORITHM
    apply_par(True)


def toggle_cur_only():
    s.cur_only = not s.cur_only
    sync_arrows()


def storm_seed(master, run=0):
    return int(np.random.default_rng([master, 1, run]).integers(2 ** 31))


def fill(keep_walls=False):
    if started():
        s.sim.reset()
    stop()
    s.strokes = []
    walls = np.argwhere(s.grid == 3) if keep_walls else None
    s.grid[s.grid == 3] = 0
    rng = np.random.default_rng([s.seed, 0])
    layers = make_layers(s.grid.shape, rng)
    rock = ROCK_MODES[s.rock][0]
    s.hard, shape = fill_land(s.grid, SEA[s.sea][0], s.k, layers, rng, rock)
    # Старі слоти (до повзунка) відновлюємо за попередньою формулою.
    # Для нового алгоритму RNG окремий: гористість не змінює породу/контур.
    if s.relief_algorithm == "legacy":
        s.relief = core.build_relief_legacy(s.grid, shape, layers, rng, rock)
    else:
        relief_rng = np.random.default_rng([s.seed, 2])
        s.relief = build_relief(s.grid, shape, layers, relief_rng, rock, s.ruggedness,
                                algorithm=s.relief_algorithm)
    if s.relief is None:
        s.terrain = s.sim = s.built = s.avg = s.vmap = s.trace = None
        s.compare_B = s.relief_summary = s.relief_cache = None
        return
    s.built = s.seed
    s.compare_B = None
    s.terrain = render_terrain(s.relief, s.minh, s.maxh)
    s.relief_summary = core.relief_statistics(s.relief, s.minh, s.maxh)
    s.relief_cache = None
    s.sim = ErosionSim(s.grid, s.hard, WAVES[s.wave][0], s.relief["rho"],
                       heights(), storm_seed(s.seed), s.period, s.intensity, SEA[s.sea][0])
    sync_arrows()
    if walls is not None and len(walls):
        s.grid[walls[:, 0], walls[:, 1]] = 3
        sync_walls(walls[:, 0], walls[:, 1])
    s.trace = core.TraceRecorder(s.sim)
    s.graph_cache = None


def resize(d):
    i = max(0, min(len(SIZES) - 1, s.size_i + d))
    if i != s.size_i:
        clear(i)


def change_height(which, d):
    if started() or busy():
        return
    if which == "max":
        s.maxh = max(s.minh + HEIGHT_STEP, min(HEIGHT_LIMIT, s.maxh + d))
    else:
        s.minh = max(0, min(s.maxh - HEIGHT_STEP, s.minh + d))
    if s.relief is not None:
        s.terrain = render_terrain(s.relief, s.minh, s.maxh)
        s.sim.set_heights(heights())
        s.relief_summary = core.relief_statistics(s.relief, s.minh, s.maxh)
        s.relief_cache = None
        s.dirty = True


def change_param(name, d, step, lo, hi):
    setattr(s, name, round(min(hi, max(lo, getattr(s, name) + d * step)), 2))
    if name == "k":
        if have():
            fill(keep_walls=True)
    elif s.sim:
        s.sim.set_regime(period=s.period, intensity=s.intensity)


def change_seed(d):
    s.seed = max(0, s.seed + d)


def random_seed():
    s.seed = int(np.random.default_rng().integers(1_000_000))


def field_ok(name):
    return True


def begin_edit(name):
    commit_edit()
    s.focus, s.fresh = name, True
    s.edit = str(getattr(s, name))


def commit_edit():
    if s.focus and (s.edit or s.focus in ("steps", "runs", "thr")):
        setattr(s, s.focus, min(FIELD_MAX.get(s.focus, 10 ** 9), max(FIELD_MIN[s.focus], int(s.edit or 0))))
    s.focus = None
    if s.hit is not None and s.sim and not stop_reason():
        s.hit = None


def type_key(e):
    if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
        commit_edit()
    elif e.key == pygame.K_ESCAPE:
        s.focus = None
    elif e.key == pygame.K_BACKSPACE:
        s.edit = "" if s.fresh else s.edit[:-1]
        s.fresh = False
    elif len(e.unicode) == 1 and e.unicode in "0123456789":
        if s.fresh:
            s.edit, s.fresh = "", False
        if len(s.edit) < FIELD_DIGITS[s.focus]:
            s.edit += e.unicode


def cond_key():
    return (s.built, s.n, s.sea, s.wave, s.period, s.intensity, s.k, s.rock, s.ruggedness, s.relief_algorithm,
            s.minh, s.maxh, s.thr, s.steps,
            tuple(s.arrows), waves_off(), tuple(sorted(s.par.items())), hash(s.sim.g_init.tobytes()))


def initial_geometry_stats(sim):
    """Точні початкові показники, незалежні від поточного кроку."""
    initial = SimpleNamespace(h=sim.h_init, g=sim.g_init)
    area = int(np.count_nonzero((initial.h > 0) & (initial.g != 3)))
    return SimpleNamespace(area=area, coast=core.coastline_length(initial),
                           percent=100 * area / initial.h.size)


def new_avg():
    return SimpleNamespace(key=cond_key(), n=0, geometry=initial_geometry_stats(s.sim), dead=np.zeros((s.n, s.n), np.int32),
                           final_dead=np.zeros((s.n, s.n), np.int32),
                           en=np.zeros((s.n, s.n), np.float64),
                           expo=np.zeros((s.n, s.n), np.float64), fracs=[], delta=None,
                           times=[], rows=[], threshold=s.thr, limit=s.steps,
                           intensity=s.intensity, period=s.period, seed=s.built,
                           uid=next(UIDS),
                           curves=[], rose_counts=np.zeros(16, np.float64),
                           rose_power=np.zeros(16, np.float64))


def drop_avg():
    cancel_batch()
    s.avg = None
    if s.vmap in ACC_MODES:
        s.vmap = None
    s.dirty = True


def accumulate(res):
    a, land = s.avg, s.relief["land"]
    old = a.dead / a.n if a.n else None
    a.dead += res.lost
    a.final_dead += res.lost_final
    a.en += res.en
    a.expo += res.expo
    a.n += 1
    a.fracs.append(res.frac)
    a.times.append(res.t_hit)
    a.rows.append(SimpleNamespace(number=res.idx + 1, seed=storm_seed(a.seed, res.idx),
                                  ticks=res.ticks, hit=res.t_hit, loss=res.original_loss,
                                  total_loss=100 * (1 - res.frac), waves=res.waves,
                                  contacts=res.contacts,
                                  final_total=float(res.curve.total[-1]),
                                  final_coast=int(res.curve.coast[-1]),
                                  final_sand=float(res.curve.sand[-1])))
    if res.curve is not None:
        a.curves.append(res.curve)
    a.rose_counts += res.rose_counts
    a.rose_power += res.rose_power
    s.graph_cache = None
    a.delta = float(np.abs(a.dead / a.n - old)[land].mean()) if old is not None else None
    if s.vmap not in AVG_MODES:
        s.vmap = "prob"
    s.dirty = True


def target_left():
    return core.original_target_left(s.sim, s.thr)


def stop_reason():
    if core.original_threshold_reached(s.sim, target_left()):
        return "Поріг"
    if s.steps > 0 and s.sim.tick >= s.steps:
        return "Ліміт кроків"
    return None


def kill_pool():
    pool, s.pool = s.pool, None
    if pool:
        for proc in list(getattr(pool, "_processes", {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)


def cancel_batch():
    b = s.batch
    s.batch, s.run_left = None, 0
    if s.sim:
        s.sim.keep_history = True
    if b is not None and b.parallel:
        kill_pool()


def finish_batch():
    s.batch = None
    if s.sim:
        s.sim.keep_history = True


def ensure_pool():
    if WORKERS <= 0:
        return None
    if s.pool is None:
        try:
            s.pool = ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"))
        except Exception:
            return None
    return s.pool


def make_job(idx):
    sim = s.sim
    return dict(grid=sim.g_init, hard=sim.h_init, rho=sim.rho, z=sim.z_init, land=s.relief["land"],
                direction=WAVES[s.wave][0], period=s.period, intensity=s.intensity, sea_side=sim.sea_side,
                arrows=list(sim.arrows), waves_on=not waves_off(), params=dict(s.par), land0=sim.land0, seed=storm_seed(s.built, idx),
                thr=s.thr, steps=s.steps, idx=idx)


def toggle_run():
    commit_edit()
    if s.batch:
        cancel_batch()
    elif have() and (s.thr > 0 or s.steps > 0) and not needs_fill():
        if s.avg is not None and s.avg.key != cond_key():
            s.avg = None
        if s.avg is None:
            s.avg = new_avg()
            s.series_page, s.series_export_msg = 0, ""
        s.playing, s.msg = False, ""
        s.trace = None
        pool = ensure_pool() if s.parallel_ok else None
        s.batch = SimpleNamespace(total=max(1, s.runs), done=0, parallel=pool is not None,
                                  first=s.avg.n, nxt=s.avg.n, inflight={}, ready={})
        s.run_left = 0
        if pool is not None:
            s.sim.seed = storm_seed(s.built)
            s.sim.reset()
            s.dirty = True


def advance_pool():
    b = s.batch
    try:
        for f in [f for f in b.inflight if f.done()]:
            b.ready[b.inflight.pop(f)] = f.result()
        while s.avg.n in b.ready:
            result = b.ready.pop(s.avg.n)
            accumulate(result)
            s.trace = result.curve
            b.done += 1
        pool = ensure_pool()
        if pool is None:
            raise RuntimeError("пул процесів недоступний")
        while len(b.inflight) + len(b.ready) < 2 * WORKERS and b.nxt < b.first + b.total:
            b.inflight[pool.submit(run_job, make_job(b.nxt))] = b.nxt
            b.nxt += 1
    except Exception:
        kill_pool()
        s.parallel_ok, b.parallel, b.inflight, b.ready = False, False, {}, {}
        s.msg = "процеси недоступні: рахуємо послідовно"
        return
    if b.done >= b.total:
        finish_batch()


def advance_batch():
    b, sim = s.batch, s.sim
    now = time.perf_counter()
    deadline, moved = now + RUN_FRAME_BUDGET, False
    while s.batch and time.perf_counter() < deadline:
        if s.run_left == 0:
            if b.done >= b.total:
                finish_batch()
                break
            sim.seed = storm_seed(s.built, s.avg.n)
            sim.keep_history = False
            sim.reset()
            b.trace = core.TraceRecorder(sim)
            s.run_left = min(MAX_TICKS, s.steps) if s.steps > 0 else MAX_TICKS
        done, hit = run_chunk(sim, s.run_left, target_left(), deadline, recorder=b.trace)
        s.run_left -= done
        moved |= done > 0
        if hit or s.run_left == 0 or sim.finished:
            accumulate(summarize(sim, s.relief["land"], s.avg.n,
                                 sim.tick if hit else None, b.trace))
            s.trace = b.trace.snapshot()
            b.done += 1
            s.run_left = 0
    if moved and time.perf_counter() - s.last_draw > 0.25:
        s.dirty, s.last_draw = True, time.perf_counter()


def play_pause():
    if s.batch:
        cancel_batch()
    elif can_play():
        if not s.playing and stop_reason():
            s.hit, s.hit_why = s.sim.tick, stop_reason()
            return
        if not s.playing and isinstance(s.trace, core.TraceRecorder):
            s.trace.record(s.sim, force=True)
        s.playing = not s.playing


def start_stop():
    commit_edit()
    if s.batch:
        cancel_batch()
    elif s.runs > 0:
        if have():
            toggle_run()
    else:
        play_pause()


def run_label():
    if s.batch:
        return "Стоп"
    if needs_fill():
        return "Заповніть сушу"
    if s.runs > 0:
        return "Старт серії" if s.thr > 0 or s.steps > 0 else "Кроки або втрата"
    if s.playing:
        return "Пауза"
    return "Продовжити" if started() and can_play() else "Старт"


def run_ok():
    return s.batch is not None or (have() and not needs_fill() and
            ((s.runs > 0 and (s.thr > 0 or s.steps > 0)) or (s.runs == 0 and can_play())))


def reset():
    if s.sim:
        s.compare_B = None
        s.sim.seed = storm_seed(s.built)
        s.sim.keep_history = True
        s.sim.reset()
        s.trace = core.TraceRecorder(s.sim)
        s.graph_cache = None
        stop()


def change_speed(d):
    s.speed = max(0, min(len(SPEEDS) - 1, s.speed + d))


def change_sea():
    if not can_edit() or s.playing:
        return
    s.sea = (s.sea + 1) % len(SEA)
    s.wave = [w for w, _ in WAVES].index(SEA_TO_WAVE[SEA[s.sea][0]])
    if s.sim:
        # До повторного заповнення море в симуляції лишається попереднім.
        # Напрямок хвиль оновлюємо, щоб відкат сторони моря не лишав старий режим.
        s.sim.set_regime(direction=WAVES[s.wave][0])
    s.dirty = True


def change_wave():
    if busy():
        return
    s.wave = (s.wave + 1) % len(WAVES)
    if s.sim:
        s.sim.set_regime(direction=WAVES[s.wave][0])
    s.dirty = True


def change_map():
    order = ([None] + (list(SINGLE_MODES) if started() else []) +
             (list(AVG_MODES) if s.avg and s.avg.n else []) +
             (["compare"] if s.reference and map_ok() else []))
    if len(order) == 1:
        return
    nxt = order.index(s.vmap) + 1 if s.vmap in order else 1
    s.vmap = order[nxt % len(order)]
    s.dirty = True


def save_reference():
    """Зафіксувати A у пам'яті. Наступний запуск/серія — варіант B."""
    if busy() or not have():
        return
    use_series = s.vmap in AVG_MODES and s.avg is not None and s.avg.n > 0
    if not use_series and not started():
        return
    if use_series:
        ref_lost = s.avg.final_dead / s.avg.n
    else:
        ref_lost = final_loss(s.sim, s.relief["land"]).astype(np.float32)
    s.reference = SimpleNamespace(uid=next(UIDS),
                                  kind="series" if use_series else "single",
                                  geometry=geo_key(), land=s.relief["land"].copy(),
                                  lost=np.array(ref_lost, np.float32, copy=True),
                                  tick=s.sim.tick if not use_series else None,
                                  thr=s.thr if use_series else None,
                                  steps=s.steps if use_series else None,
                                  n=s.avg.n if use_series else 1,
                                  avg_uid=s.avg.uid if use_series else None)
    s.compare_B = None
    s.msg = (f"Еталон A: серія N={s.reference.n}" if use_series else
             f"Еталон A: крок {s.reference.tick}")
    s.dirty = True


def sample_comparison():
    """Знімаємо результат B рівно на кроці A, навіть якщо B біжить далі."""
    ref = s.reference
    if (ref is None or ref.kind != "single" or s.compare_B is not None or
            s.sim.tick != ref.tick or not comparable_geometry()):
        return
    s.compare_B = SimpleNamespace(ref_uid=ref.uid,
                                  lost=final_loss(s.sim, ref.land).astype(np.float32))
    s.dirty = True


def change_ruggedness_at(x):
    """Проміжні значення 0..100, чотири позначки — лише орієнтири."""
    start = TERRAIN_SLIDER.x + 12
    end = TERRAIN_SLIDER.right - 12
    value = int(round(100 * (x - start) / max(1, end - start)))
    new_value = max(0, min(100, value))
    if new_value != s.ruggedness or s.relief_algorithm != core.RELIEF_ALGORITHM:
        s.ruggedness = new_value
        s.relief_algorithm = core.RELIEF_ALGORITHM
        s.dirty = True


def finish_ruggedness_drag():
    s.slider_drag = False
    # Перебудовуємо ОДИН раз після відпускання ЛКМ, а не кожен піксель руху.
    if have() and not started() and not busy():
        fill(keep_walls=True)
    s.dirty = True


def set_charts_page(page):
    """Пряме перемикання між розділами графіків і статистики."""
    if page not in ("erosion", "relief", "tempo", "series"):
        raise ValueError(f"Невідомий розділ графіків: {page}")
    s.charts_page = page


SERIES_PAGE_SIZE = 10


def series_page_count():
    return max(1, math.ceil(len(s.avg.rows) / SERIES_PAGE_SIZE)) if s.avg else 1


def change_series_page(delta):
    s.series_page = max(0, min(series_page_count() - 1, s.series_page + delta))


def series_stop_label(row, avg):
    if row.hit is not None:
        return "Поріг"
    if avg.limit and row.ticks >= avg.limit:
        return "Ліміт кроків"
    if row.ticks >= MAX_TICKS:
        return "Макс. кроків"
    return "Завершено моделлю"


def export_series():
    """Окремий файл результатів; початкові слоти не змінюються."""
    if not s.avg or not s.avg.rows or busy():
        return
    a = s.avg
    try:
        folder = Path(__file__).resolve().parent / "series_results"
        folder.mkdir(exist_ok=True)
        path = folder / f"series_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**9:09d}.csv"
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["Прогін", "Seed території", "Seed хвиль", "Інтенсивність", "Інтервал",
                             "Поріг втрати поч. суші, %", "Ліміт кроків (0 = не задано)",
                             "Кроків", "Крок до порогу", "Причина завершення",
                             "Втрата поч. суші, %", "Втрата загальної суші, %", "Хвиль", "Контактів",
                             "Початкова площа, кл.", "Початкова довжина берега, ребер",
                             "Кінцева загальна площа, % від початкової", "Кінцева довжина берега, ребер",
                             "Кінцева нова піщана суша, % від початкової"])
            decimal = lambda x: str(x).replace(".", ",")
            for row in a.rows:
                writer.writerow([row.number, a.seed, row.seed, decimal(a.intensity), a.period,
                                 a.threshold, a.limit, row.ticks, row.hit if row.hit is not None else "",
                                 series_stop_label(row, a), decimal(f"{row.loss:.8f}"),
                                 decimal(f"{row.total_loss:.8f}"), row.waves, row.contacts,
                                 a.geometry.area, a.geometry.coast, decimal(f"{row.final_total:.8f}"),
                                 row.final_coast, decimal(f"{row.final_sand:.8f}")])
        s.series_export_msg = f"Збережено: series_results/{path.name}"
    except OSError as exc:
        s.series_export_msg = f"Не вдалося зберегти CSV: {exc}"


def current_relief_stats():
    if not have() or s.relief is None:
        return None
    # У ході ерозії оновлюємо зріз кожні 50 кроків, під час паузи
    # та на фінальному кроці (для постійного графічного FPS).
    tick = s.sim.tick
    bucket = tick if not s.playing or s.sim.finished else tick // 50
    key = (id(s.sim), bucket, s.minh, s.maxh)
    if s.relief_cache is None or s.relief_cache[0] != key:
        s.relief_cache = (key, core.relief_statistics(s.relief, s.minh, s.maxh, s.sim))
    return s.relief_cache[1]


def change_rock():
    s.rock = (s.rock + 1) % len(ROCK_MODES)
    if have():
        fill(keep_walls=True)
    s.dirty = True


def change_pcut(d):
    s.pcut = max(5, min(95, s.pcut + 5 * d))
    s.dirty = True


def change_tool():
    names = [t for t, _ in TOOLS]
    s.tool = names[(names.index(s.tool) + 1) % len(names)]


def cell_at(pos):
    return min(max(pos[0] // s.cell, 0), s.n - 1), min(max(pos[1] // s.cell, 0), s.n - 1)


def seg_dist(p, a):
    dx, dy = a[2] - a[0], a[3] - a[1]
    t = min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-9), 0), 1)
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def erase_arrow(pos):
    p = cell_at(pos)
    near = [(seg_dist(p, a), i) for i, a in enumerate(s.arrows) if seg_dist(p, a) <= core.CURRENT_RADIUS]
    if near:
        i = min(near)[1]
        s.strokes.append(("unarrow", i, s.arrows.pop(i)))
        sync_arrows()


def start_pen(kind, pos):
    if started() or busy() or not (0 <= pos[0] < FIELD and 0 <= pos[1] < FIELD):
        return
    if s.tool == "wall" and not have():
        return
    if s.tool == "current":
        if kind == "erase":
            erase_arrow(pos)
        else:
            s.pen, s.arrow_a = "arrow", cell_at(pos)
        return
    s.pen, s.prev, s.stroke = kind, None, []
    s.strokes.append(("cells", s.stroke))


def end_pen(pos):
    if s.pen == "arrow":
        a, b = s.arrow_a, cell_at(pos)
        if math.hypot(b[0] - a[0], b[1] - a[1]) >= 2:
            s.arrows.append((a[0], a[1], b[0], b[1]))
            s.strokes.append(("arrow", s.arrows[-1]))
            sync_arrows()
    elif s.pen and not s.stroke:
        s.strokes.pop()
    s.pen = s.prev = None


def sync_walls(rows, cols):
    sim = s.sim
    if sim is None:
        return
    wall = s.grid[rows, cols] == 3
    change = wall != (sim.g_init[rows, cols] == 3)
    if not change.any():
        return
    r, c, w = rows[change], cols[change], wall[change]
    sim.h[r, c] = sim.h_init[r, c] = sim.h0[r, c] = np.where(w, core.BREAKWATER_HARDNESS, 0)
    sim.g_init[r, c] = np.where(w, 3, 0)
    sim.touch()
    if sim.tick == 0 and isinstance(s.trace, core.TraceRecorder):
        s.trace.record(sim, force=True)


def paint(a, b, erase):
    k = max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1
    cols = np.rint(np.linspace(a[0], b[0], k)).astype(int)
    rows = np.rint(np.linspace(a[1], b[1], k)).astype(int)
    if s.tool == "wall":
        step = (rows[1:] != rows[:-1]) & (cols[1:] != cols[:-1])
        rows, cols = np.r_[rows, rows[:-1][step]], np.r_[cols, cols[1:][step]]
    old = s.grid[rows, cols]
    if s.tool == "wall":
        value, ok = (0, old == 3) if erase else (3, old == 0)
    else:
        value, ok = (0, (old == 1) & (s.hard[rows, cols] == 0)) if erase else (1, (old != 1) & (old != 3))
    rows, cols = rows[ok], cols[ok]
    if rows.size:
        s.stroke.append((rows, cols, old[ok]))
        s.grid[rows, cols] = value
        sync_walls(rows, cols)


def undo_line():
    if not can_undo_line():
        return
    kind, *data = s.strokes.pop()
    if kind == "cells":
        for rows, cols, old in reversed(data[0]):
            s.grid[rows, cols] = old
            sync_walls(rows, cols)
    elif kind == "arrow":
        s.arrows.remove(data[0])
        sync_arrows()
    else:
        s.arrows.insert(data[0], data[1])
        sync_arrows()
    s.dirty = True


def undo_wave():
    if started():
        s.sim.undo_wave()
        sim = s.sim
        s.wave = [w for w, _ in WAVES].index(sim.direction)
        s.period, s.intensity = sim.period, sim.intensity
        if s.hit is not None and sim.tick < s.hit:
            s.hit = None
        if s.trace is not None:
            if isinstance(s.trace, core.TraceRecorder):
                s.trace.rewind(sim.tick)
                s.trace.record(sim, force=True)
            else:
                s.trace = core.TraceRecorder(sim)
        s.graph_cache = None
        s.dirty = True


def right_click(pos):
    if s.batch:
        cancel_batch()
    elif s.playing:
        s.playing = False
    elif started():
        undo_wave()
    else:
        start_pen("erase", pos)


def front_lines():
    return [(pts + 0.5) * s.cell for pts in s.sim.fronts()]


def to_px(x, y):
    return (x + 0.5) * s.cell, (y + 0.5) * s.cell


def draw_arrow(a, color, width=3):
    p0, p1 = to_px(a[0], a[1]), to_px(a[2], a[3])
    pygame.draw.line(overlay, color, p0, p1, width)
    angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    head = [p1] + [(p1[0] - 14 * math.cos(angle + d), p1[1] - 14 * math.sin(angle + d)) for d in (-0.45, 0.45)]
    pygame.draw.polygon(overlay, color, head)


# ---- Мітки зон: окремий прозорий шар над картою, не залежить від режиму карти.
# Координати зберігаються в клітинках, тому мітки не зсуваються при зміні вікна.
MARK_R, MARK_PICK, MARK_NAME_MAX, MARK_LIMIT = 4, 10, 12, 200
MARK_HINT = "Мітки: ПКМ — додати, ЛКМ — видалити, Enter — готово, Esc — скасувати"


def toggle_marks_edit():
    commit_mark()
    s.marks_edit = not s.marks_edit
    if s.marks_edit:
        s.marks_show = True
    s.pen, s.prev = None, None


def toggle_marks_show():
    commit_mark()
    s.marks_show = not s.marks_show
    if not s.marks_show:
        s.marks_edit = False


def clear_marks():
    s.marks, s.mark_input = [], None


def mark_click(e, pos):
    """Клік по карті в режимі міток. True — подію оброблено."""
    if not (s.marks_edit and s.view == "model"
            and 0 <= pos[0] < FIELD and 0 <= pos[1] < FIELD):
        return False
    commit_edit()
    commit_mark()
    if e.button == 3:
        if len(s.marks) < MARK_LIMIT:
            s.mark_input = dict(x=pos[0] / s.cell, y=pos[1] / s.cell, text="")
    elif e.button == 1 and s.marks:
        dist = [math.hypot(m["x"] * s.cell - pos[0], m["y"] * s.cell - pos[1]) for m in s.marks]
        i = int(np.argmin(dist))
        if dist[i] <= MARK_PICK:
            s.marks.pop(i)
    return True


def commit_mark():
    m, s.mark_input = s.mark_input, None
    if m and m["text"].strip():
        s.marks.append(dict(x=m["x"], y=m["y"], name=m["text"].strip()))


def mark_key(e):
    if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
        commit_mark()
    elif e.key == pygame.K_ESCAPE:
        s.mark_input = None
    elif e.key == pygame.K_BACKSPACE:
        s.mark_input["text"] = s.mark_input["text"][:-1]
    elif e.unicode and e.unicode.isprintable() and len(s.mark_input["text"]) < MARK_NAME_MAX:
        s.mark_input["text"] += e.unicode


def draw_mark(x, y, name):
    px, py = int(x * s.cell), int(y * s.cell)
    pygame.draw.circle(screen, (20, 24, 30), (px, py), MARK_R + 1)
    pygame.draw.circle(screen, (255, 255, 255), (px, py), MARK_R)
    if name:
        w, h = font_small.size(name)
        tx = px + MARK_R + 4 if px + MARK_R + 8 + w < FIELD else px - MARK_R - 8 - w
        ty = max(0, min(py - h // 2, FIELD - h))
        pygame.draw.rect(screen, (20, 24, 30), (tx - 3, ty, w + 6, h))
        text(name, tx, ty, (255, 255, 255), small=True)


def draw_marks():
    if not s.marks_show:
        return
    for m in s.marks:
        draw_mark(m["x"], m["y"], m["name"])
    if s.mark_input is not None:
        cursor = "|" if (pygame.time.get_ticks() // 500) % 2 else " "
        draw_mark(s.mark_input["x"], s.mark_input["y"], s.mark_input["text"] + cursor)


def update_particles():
    F = s.sim.flow_field()
    if F is not s.flow_seen:
        s.flow_seen = F
        s.flow_pts = np.argwhere(np.hypot(F[..., 0], F[..., 1]) > FLOW_SHOW)
    if not len(s.flow_pts):
        return None
    if s.parts is None:
        s.parts = SimpleNamespace(x=np.zeros(PART_N), y=np.zeros(PART_N), life=np.zeros(PART_N, int))
    p, n = s.parts, s.n
    r, c = np.clip(np.rint(p.y).astype(int), 0, n - 1), np.clip(np.rint(p.x).astype(int), 0, n - 1)
    v = F[r, c].astype(np.float64)
    p.x, p.y, p.life = p.x + v[:, 0] * PART_SPEED, p.y + v[:, 1] * PART_SPEED, p.life - 1
    gone = (p.life <= 0) | (np.hypot(v[:, 0], v[:, 1]) < 0.05) | (p.x < 0) | (p.x >= n) | (p.y < 0) | (p.y >= n)
    if gone.any():
        pick = s.flow_pts[s.rng.integers(len(s.flow_pts), size=int(gone.sum()))]
        p.y[gone] = pick[:, 0] + s.rng.random(pick.shape[0]) - 0.5
        p.x[gone] = pick[:, 1] + s.rng.random(pick.shape[0]) - 0.5
        p.life[gone] = s.rng.integers(25, 70, size=pick.shape[0])
    return np.column_stack((p.x, p.y)), v


# --------------------- Початкові умови та слоти ---------------------

def sidebar_width():
    return SLOT_W


def content_offset():
    return SLOT_W


def window_width():
    return TOTAL_WIDTH


def slot_rect(i):
    # Два стовпці на всю висоту колонки: усі мініатюри видно постійно.
    col, row = i % 2, i // 2
    return pygame.Rect(10 + col * 108, 88 + row * 67, 100, 64)


def sidebar_help_rect():
    return pygame.Rect(SLOT_W - 37, 12, 27, 27)


def slot_file(i, extension):
    return SLOT_DIR / f"slot_{i + 1:02d}.{extension}"


def snapshot_initial():
    """Забираємо початок, а не стан розмитої карти.

    Якщо є неперезаповнені правки контуру, збережемо їх як незаповнену
    карту: користувач завершить підготовку після відкриття.
    """
    filled = have() and not needs_fill()
    if filled:
        grid = s.sim.g_init.copy()
        wave, period, intensity = s.sim.regime[0][1:]
        seed = int(s.built)
        sea_side = s.sim.sea_side
    else:
        grid = s.grid.copy()
        wave, period, intensity = WAVES[s.wave][0], s.period, s.intensity
        seed, sea_side = s.seed, SEA[s.sea][0]
    if not np.any(grid == 1):
        raise ValueError("Спершу намалюйте берег")
    return {
        "schema": SLOT_SCHEMA,
        "size": int(s.n),
        "grid": base64.b64encode(zlib.compress(grid.astype(np.uint8).tobytes(), 9)).decode('ascii'),
        "grid_format": "zlib-base64-u8",
        "filled": bool(filled),
        "seed": int(seed),
        "sea": sea_side,
        "wave": wave,
        "period": int(period),
        "intensity": float(intensity),
        "k": float(s.k),
        "minh": int(s.minh),
        "maxh": int(s.maxh),
        "rock": ROCK_MODES[s.rock][0],
        "ruggedness": int(s.ruggedness),
        "relief_algorithm": s.relief_algorithm,
        "arrows": [[float(v) for v in a] for a in s.arrows],
        "cur_only": bool(s.cur_only),
        "params": dict(s.par),
        "steps": int(s.steps),
        "runs": int(s.runs),
        "thr": int(s.thr),
        "marks": [[float(m["x"]), float(m["y"]), m["name"]] for m in s.marks],
    }


def validate_snapshot(data):
    """Перевірка JSON перед зміною поточного проєкту."""
    if data.get("schema") != SLOT_SCHEMA:
        raise ValueError("невідома версія збереження")
    n = int(data['size'])
    if n not in SIZES or data.get('grid_format') != 'zlib-base64-u8':
        raise ValueError("невідомий формат карти")
    packed = base64.b64decode(data['grid'], validate=True)
    decompressor = zlib.decompressobj()
    raw = decompressor.decompress(packed, n*n + 1)
    if len(raw) != n*n or not decompressor.eof or decompressor.unconsumed_tail:
        raise ValueError("неправильний розмір карти")
    grid = np.frombuffer(raw, dtype=np.uint8).reshape(n, n).copy()
    if np.any(grid > 3):
        raise ValueError("некоректні типи клітинок")
    if data['sea'] not in dict(SEA) or data['wave'] not in dict(WAVES):
        raise ValueError("некоректні напрямки")
    if data['rock'] not in dict(ROCK_MODES):
        raise ValueError("некоректний тип породи")
    # Старі слоти без цього поля автоматично відкриваються із 45%.
    if not (0 <= int(data.get('ruggedness', 45)) <= 100):
        raise ValueError("некоректна гористість")
    if data.get('relief_algorithm', 'legacy') not in ('legacy', 'v2', 'v3', core.RELIEF_ALGORITHM):
        raise ValueError("невідомий алгоритм рельєфу")
    arrows = data.get('arrows', [])
    if not isinstance(arrows, list) or len(arrows) > 1000:
        raise ValueError("забагато течій")
    for a in arrows:
        if len(a) != 4 or not all(math.isfinite(float(v)) and -1 <= float(v) <= n for v in a):
            raise ValueError("некоректна течія")
    marks = data.get('marks', [])
    if not isinstance(marks, list) or len(marks) > MARK_LIMIT:
        raise ValueError("забагато міток")
    for m in marks:
        if (len(m) != 3 or not isinstance(m[2], str) or len(m[2]) > MARK_NAME_MAX
                or not all(math.isfinite(float(v)) and 0 <= float(v) <= n for v in m[:2])):
            raise ValueError("некоректна мітка")
    par = data.get('params')
    if not isinstance(par, dict) or any(k not in core.PARAM_DEFAULTS for k in par):
        raise ValueError("некоректні параметри")
    if not (0 <= int(data['seed']) <= 2**31-1 and 0 <= int(data['steps']) <= 999999
            and 0 <= int(data['runs']) <= 999 and 0 <= int(data['thr']) <= 100):
        raise ValueError("некоректні ліміти")
    if not (0 <= float(data['k']) <= 2 and 0 <= int(data['minh']) < int(data['maxh']) <= HEIGHT_LIMIT
            and 0.01 <= float(data['intensity']) <= 20 and 1 <= int(data['period']) <= 10000):
        raise ValueError("некоректні умови")
    return grid


def snapshot_preview(data):
    """Мініатюра показує рельєф ДО ерозії, включно з течіями та спорудами."""
    n = data['size']
    grid = validate_snapshot(data)
    if data['filled'] and have() and not needs_fill() and s.n == n:
        rgb = colorize(grid.T, s.sim.h_init.T, s.terrain.transpose(1, 0, 2))
    else:
        rgb = colorize(grid.T, np.zeros_like(grid.T), None)
    raw = pygame.surfarray.make_surface(rgb)
    preview = pygame.transform.smoothscale(raw, (270, 270))
    scale = 270 / n
    for x1, y1, x2, y2 in data['arrows']:
        a = (round((x1 + 0.5) * scale), round((y1 + 0.5) * scale))
        b = (round((x2 + 0.5) * scale), round((y2 + 0.5) * scale))
        pygame.draw.line(preview, (255, 214, 82), a, b, 3)
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        tip = [(b[0] - 9 * math.cos(angle + d), b[1] - 9 * math.sin(angle + d)) for d in (-0.5, 0.5)]
        pygame.draw.polygon(preview, (255, 214, 82), [b, *tip])
    for x, y, _ in data.get('marks', []):
        c = (round(x * scale), round(y * scale))
        pygame.draw.circle(preview, (20, 24, 30), c, 4)
        pygame.draw.circle(preview, (255, 255, 255), c, 3)
    return preview


def cache_slot_image(i):
    try:
        src = pygame.image.load(str(slot_file(i, 'png'))).convert()
        s.slot_images[i] = (pygame.transform.smoothscale(src, (SLOT_PIC, SLOT_PIC)),
                            pygame.transform.smoothscale(src, (270, 270)))
    except (OSError, pygame.error):
        s.slot_images[i] = None


def read_slots():
    for i in range(SLOT_COUNT):
        try:
            path = slot_file(i, 'json')
            if not path.exists():
                s.slots[i], s.slot_images[i] = None, None
                continue
            if path.stat().st_size > 1_000_000:
                raise ValueError('завеликий файл')
            data = json.loads(path.read_text(encoding='utf-8'))
            validate_snapshot(data)
            s.slots[i] = data
            cache_slot_image(i)
        except (OSError, ValueError, KeyError, TypeError, zlib.error, binascii.Error) as ex:
            s.slots[i], s.slot_images[i] = None, None
            s.msg = f"Слот {i+1} не прочитано: {str(ex)[:65]}"


def write_slot(i, data, image=None):
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    path, png = slot_file(i, 'json'), slot_file(i, 'png')
    tmp, tmp_png = SLOT_DIR / f"slot_{i+1:02d}.tmp.json", SLOT_DIR / f"slot_{i+1:02d}.tmp.png"
    try:
        if image is not None:
            pygame.image.save(image, str(tmp_png))
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        if image is not None:
            tmp_png.replace(png)
        tmp.replace(path)
    finally:
        for f in (tmp, tmp_png):
            if f.exists():
                f.unlink()
    s.slots[i] = data
    if image is not None:
        cache_slot_image(i)


def do_save_slot(i):
    data = snapshot_initial()
    data['name'] = s.dialog['text'].strip()[:36] or f"Експеримент {i+1}"
    validate_snapshot(data)
    image = snapshot_preview(data)
    write_slot(i, data, image)
    s.msg = f"Збережено початкові умови: {data['name']}"


def do_rename_slot(i):
    data = dict(s.slots[i])
    data['name'] = s.dialog['text'].strip()[:36] or data.get('name', f'Слот {i+1}')
    write_slot(i, data)
    s.msg = f"Перейменовано слот {i+1}"


def do_delete_slot(i):
    for ext in ('json', 'png'):
        path = slot_file(i, ext)
        if path.exists():
            path.unlink()
    s.slots[i] = s.slot_images[i] = None
    s.msg = f"Слот {i+1} видалено"


def do_load_slot(i):
    data = s.slots[i]
    if data is None:
        return
    # Повторна перевірка до очищення поточного стану.
    grid = validate_snapshot(data)
    if s.batch:
        cancel_batch()
    saved_reference = s.reference  # еталон A лишається в пам'яті для подальшого порівняння
    stop()
    clear(SIZES.index(int(data['size'])))
    s.reference = saved_reference
    s.view = 'model'
    s.par = {**core.PARAM_DEFAULTS, **data['params']}
    core.apply_params(s.par)
    s.seed = int(data['seed'])
    s.sea = [k for k, x in enumerate(SEA) if x[0] == data['sea']][0]
    s.wave = [k for k, x in enumerate(WAVES) if x[0] == data['wave']][0]
    s.rock = [k for k, x in enumerate(ROCK_MODES) if x[0] == data['rock']][0]
    s.ruggedness = int(data.get('ruggedness', 45))
    s.relief_algorithm = data.get('relief_algorithm', 'legacy')
    s.period, s.intensity = int(data['period']), float(data['intensity'])
    s.k, s.minh, s.maxh = float(data['k']), int(data['minh']), int(data['maxh'])
    s.steps, s.runs, s.thr = int(data['steps']), int(data['runs']), int(data['thr'])
    s.arrows = [tuple(float(v) for v in a) for a in data['arrows']]
    s.cur_only = bool(data['cur_only'])
    s.marks = [dict(x=float(x), y=float(y), name=name) for x, y, name in data.get('marks', [])]
    s.grid[...] = grid
    s.tool = 'coast'
    s.focus, s.pen, s.prev = None, None, None
    if data['filled']:
        fill(keep_walls=True)
    else:
        s.dirty = True
    s.msg = f"Відкрито початкові умови: {data.get('name', 'Слот')}"


def open_slot_dialog(kind, i=None):
    commit_edit()
    s.pen, s.prev = None, None
    s.slot_menu = None
    if kind == 'help':
        s.dialog = dict(kind=kind, slot=None, text='')
        return
    if i is None:
        return
    if kind in ('save', 'rename'):
        initial = s.slots[i].get('name', f'Експеримент {i+1}') if kind == 'rename' else f'Експеримент {i+1}'
        s.dialog = dict(kind=kind, slot=i, text=initial, fresh=True)
    elif kind in ('overwrite', 'delete', 'load'):
        s.dialog = dict(kind=kind, slot=i, text='')


def confirm_slot_dialog():
    if s.dialog is None:
        return
    kind, i = s.dialog['kind'], s.dialog.get('slot')
    try:
        if kind == 'save':
            do_save_slot(i)
        elif kind == 'rename':
            do_rename_slot(i)
        elif kind == 'overwrite':
            # Перезапис без редагування назви (назва попереднього слоту зберігається).
            data = snapshot_initial()
            data['name'] = s.slots[i].get('name', f'Експеримент {i+1}')
            validate_snapshot(data)
            write_slot(i, data, snapshot_preview(data))
            s.msg = f"Слот {i+1} перезаписано"
        elif kind == 'delete':
            do_delete_slot(i)
        elif kind == 'load':
            do_load_slot(i)
    except (OSError, ValueError, KeyError, TypeError, zlib.error, binascii.Error, pygame.error) as ex:
        s.msg = f"Помилка збережень: {str(ex)[:75]}"
    s.dialog = None
    s.dirty = True


def dialog_layout():
    width = window_width()
    rect = pygame.Rect(max(8, (width - 550)//2), 174, 550, 355)
    return rect, pygame.Rect(rect.x+18, rect.y+163, rect.w-36, 42), \
           pygame.Rect(rect.x+230, rect.bottom-55, 130, 34), \
           pygame.Rect(rect.right-150, rect.bottom-55, 130, 34)


def handle_dialog_event(e):
    if e.type == pygame.KEYDOWN:
        if e.key == pygame.K_ESCAPE:
            s.dialog = None
        elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            confirm_slot_dialog() if s.dialog['kind'] != 'help' else setattr(s, 'dialog', None)
        elif s.dialog['kind'] in ('save', 'rename'):
            if e.key == pygame.K_BACKSPACE:
                s.dialog['text'] = '' if s.dialog.get('fresh') else s.dialog['text'][:-1]
                s.dialog['fresh'] = False
            elif e.unicode and e.unicode.isprintable():
                if s.dialog.get('fresh'):
                    s.dialog['text'], s.dialog['fresh'] = '', False
                if len(s.dialog['text']) < 36:
                    s.dialog['text'] += e.unicode
    elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
        _, _, cancel_rect, ok_rect = dialog_layout()
        if cancel_rect.collidepoint(e.pos):
            s.dialog = None
        elif ok_rect.collidepoint(e.pos):
            if s.dialog['kind'] == 'help':
                s.dialog = None
            else:
                confirm_slot_dialog()


def popup_rect(pos, w, h):
    """Спливне вікно праворуч від курсора, цілком у межах макета."""
    x, y = pos[0] + 14, pos[1] + 8
    if x + w > TOTAL_WIDTH - 6:
        x = pos[0] - w - 8
    return pygame.Rect(max(6, x), max(6, min(y, HEIGHT - h - 6)), w, h)


SLOT_MENU = (('load', 'Відкрити'), ('rename', 'Перейменувати'),
             ('overwrite', 'Перезаписати'), ('delete', 'Видалити'))


def menu_box():
    return popup_rect(s.slot_menu_pos, 190, 34 + 36 * len(SLOT_MENU))


def menu_layout():
    """Пункти меню під назвою слота, біля місця правого кліку."""
    box = menu_box()
    return [(kind, label, pygame.Rect(box.x + 5, box.y + 30 + z * 36, box.w - 10, 33))
            for z, (kind, label) in enumerate(SLOT_MENU)]


def handle_sidebar_event(e):
    """Обробляємо кліки тільки в постійній колонці збережень та її меню."""
    if e.type != pygame.MOUSEBUTTONDOWN:
        return False
    if s.slot_menu is not None:
        i, box = s.slot_menu, menu_box()
        if box.collidepoint(e.pos):
            kind = next((k for k, _, rect in menu_layout() if rect.collidepoint(e.pos)), None)
            if kind is not None and e.button == 1:
                open_slot_dialog(kind, i)
            return True
        s.slot_menu = None
        # Правий клік по іншому слоту одразу відкриває його меню.
        if not (e.button == 3 and e.pos[0] < SLOT_W):
            return True
    if e.pos[0] >= SLOT_W:
        return False
    if sidebar_help_rect().collidepoint(e.pos) and e.button == 1:
        open_slot_dialog('help')
        return True
    idx = next((i for i in range(SLOT_COUNT) if slot_rect(i).collidepoint(e.pos)), None)
    if idx is None:
        return True
    if e.button == 1:
        open_slot_dialog('save' if s.slots[idx] is None else 'load', idx)
    elif e.button == 3:
        if s.slots[idx] is None:
            open_slot_dialog('save', idx)
        else:
            s.slot_menu, s.slot_menu_pos = idx, e.pos
    return True


def draw_sidebar(target, physical_mouse):
    """Усі слоти; перегляд і меню спливають біля курсора."""
    pygame.draw.rect(target, UI_PANEL, (0, 0, SLOT_W, HEIGHT))
    pygame.draw.line(target, UI_BORDER, (SLOT_W-1, 0), (SLOT_W-1, HEIGHT), 1)
    help_button = sidebar_help_rect()
    draw_side_button(target, help_button, '?', help_button.collidepoint(physical_mouse))
    draw_side_text(target, 'Збереження', 12, 16, UI_TEXT, font_section, SLOT_W-55)
    draw_side_text(target, f'{SLOT_COUNT} слотів · лише початкові умови', 12, 45,
                   UI_MUTED, font_small, SLOT_W-24)
    draw_side_text(target, 'ЛКМ — відкрити · ПКМ — дії', 12, 66,
                   UI_MUTED, font_small, SLOT_W-24)
    hovered = None
    for i in range(SLOT_COUNT):
        r = slot_rect(i)
        data = s.slots[i]
        is_hovered = r.collidepoint(physical_mouse) and s.dialog is None
        if is_hovered:
            hovered = i
        pygame.draw.rect(target, UI_BUTTON_HOVER if is_hovered else UI_PANEL_ALT, r)
        pygame.draw.rect(target, UI_ACCENT if is_hovered else UI_BORDER, r, 1)
        pic = pygame.Rect(r.x+(r.w-SLOT_PIC)//2, r.y+3, SLOT_PIC, SLOT_PIC)
        if data is None:
            pygame.draw.rect(target, UI_DISABLED, pic)
            blit_caption(target, '+', font_title, UI_ACCENT_TEXT, center=pic.center)
        elif s.slot_images[i] is not None:
            # Мініатюра без спотворення пропорцій.
            target.blit(s.slot_images[i][0], pic.topleft)
        else:
            pygame.draw.rect(target, UI_DISABLED, pic)
        short = data.get('name', 'Слот') if data else 'Зберегти'
        short = fit_label(f'{i+1}. {short}', font_small, r.w-8)
        blit_caption(target, short, font_small, UI_TEXT if data else UI_MUTED,
                     center=(r.centerx, r.y+54))
    # Запам'ятовуємо межу написів: усе після неї належить спливному вікну.
    start, box = len(TEXT_DRAW), None
    if s.dialog is None and s.slot_menu is not None:
        box = draw_slot_menu(target, s.slot_menu, physical_mouse)
    elif hovered is not None and s.slots[hovered] is not None:
        box = draw_slot_hover(target, hovered, physical_mouse)
    s.popup = None if box is None else (box, start)


def draw_side_text(target, msg, x, y, color, face, max_width=None):
    v = fit_label(msg, face, max_width)
    blit_caption(target, v, face, color, position=(int(x), int(y)))


def draw_side_button(target, rect, label, hover=False):
    pygame.draw.rect(target, UI_BUTTON_HOVER if hover else UI_BUTTON, rect)
    pygame.draw.rect(target, UI_ACCENT if hover else UI_BORDER, rect, 1)
    blit_caption(target, label, font, UI_TEXT, center=rect.center)


def draw_slot_hover(target, i, pos):
    """Збільшена мініатюра слота біля курсора."""
    box = popup_rect(pos, 250, 288)
    pygame.draw.rect(target, UI_HEADER, box)
    pygame.draw.rect(target, UI_ACCENT, box, 1)
    data = s.slots[i]
    if s.slot_images[i] is not None:
        pic = pygame.transform.smoothscale(s.slot_images[i][1], (230, 230))
        target.blit(pic, (box.x + 10, box.y + 10))
    draw_side_text(target, data.get('name', f'Слот {i+1}'),
                   box.x+10, box.y+242, UI_TEXT, font_small, box.w-20)
    draw_side_text(target, f"{data['size']}×{data['size']} · seed {data['seed']}",
                   box.x+10, box.y+262, UI_MUTED, font_small, box.w-20)
    return box


def draw_slot_menu(target, i, pos):
    """Контекстне меню слота біля місця правого кліку."""
    box = menu_box()
    pygame.draw.rect(target, UI_PANEL, box)
    pygame.draw.rect(target, UI_ACCENT, box, 1)
    name = s.slots[i].get('name', f'Слот {i+1}') if s.slots[i] else f'Слот {i+1}'
    draw_side_text(target, f'{i+1}. {name}', box.x+10, box.y+5, UI_ACCENT_TEXT, font_small, box.w-20)
    for kind, label, rect in menu_layout():
        hover = rect.collidepoint(pos)
        pygame.draw.rect(target, (86, 52, 65) if kind == 'delete' and hover else
                         UI_BUTTON_HOVER if hover else UI_HEADER, rect)
        pygame.draw.rect(target, UI_BORDER, rect, 1)
        draw_side_text(target, label, rect.x+10, rect.y+6, UI_TEXT, font_small, rect.w-20)
    return box


def draw_slot_dialog(target):
    if s.dialog is None:
        return
    tint = pygame.Surface(target.get_size(), pygame.SRCALPHA)
    tint.fill((4, 9, 15, 185))
    target.blit(tint, (0, 0))
    rect, field, cancel, ok = dialog_layout()
    # Змінили яскравість написів під затемненням. Ті, що потрапляють
    # під непрозору діалогову панель, більше не виводимо поверх неї.
    TEXT_DRAW[:] = [(message, role,
                     tuple(round(c * 70 / 255 + b * 185 / 255)
                           for c, b in zip(ink, (4, 9, 15))), x, y, centered)
                    for message, role, ink, x, y, centered in TEXT_DRAW
                    if not rect.collidepoint(int(x), int(y))]
    pygame.draw.rect(target, UI_HEADER, rect)
    pygame.draw.rect(target, UI_ACCENT, rect, 2)
    kind, i = s.dialog['kind'], s.dialog.get('slot')
    title = {'save':'Зберегти початкові умови', 'rename':'Перейменувати слот',
             'overwrite':'Перезаписати слот?', 'delete':'Видалити слот?',
             'load':'Відкрити слот?', 'help':'Керування збереженнями'}[kind]
    draw_side_text(target, title, rect.x+18, rect.y+18, UI_TEXT, font_title, rect.w-36)
    if kind == 'help':
        lines = ['ЛКМ на порожньому — зберегти поточний початок.',
                 'ЛКМ на заповненому — відкрити карту з початку.',
                 'ПКМ на слоті — перейменувати, перезаписати, видалити.',
                 'Наведи на слот — збільшена мініатюра карти.',
                 'Слоти завжди видно ліворуч від карти.',
                 'F11 — вікно / весь екран; Esc — вихід з повного екрана.',
                 'Назва вводиться з клавіатури; Enter — підтвердити.',
                 'Зберігаються тільки початкові умови, не результати.']
        for j,line in enumerate(lines):
            draw_side_text(target, line, rect.x+18, rect.y+58+j*27, UI_MUTED, font_small, rect.w-35)
    else:
        name = s.slots[i].get('name','') if s.slots[i] else f'Слот {i+1}'
        descr = ({'save':'Введіть назву нового збереження.',
                  'rename':'Введіть нову назву збереження.',
                  'overwrite':f'Замінити «{name}» поточними початковими умовами?',
                  'delete':f'Видалити «{name}» без можливості відновлення?',
                  'load':f'Поточна симуляція буде скинута. Відкрити «{name}»?'}[kind])
        draw_side_text(target, descr, rect.x+18, rect.y+80, UI_MUTED, font_small, rect.w-35)
        if kind in ('save','rename'):
            pygame.draw.rect(target, UI_BUTTON, field)
            pygame.draw.rect(target, UI_ACCENT, field, 1)
            draw_side_text(target, s.dialog['text']+'|', field.x+9, field.y+10,
                           UI_TEXT, font, field.w-18)
    if kind != 'help':
        draw_side_button(target, cancel, 'Скасувати')
    draw_side_button(target, ok, 'Зрозуміло' if kind=='help' else 'Підтвердити')


buttons = []
chart_buttons = []


def set_view(view):
    commit_edit()
    s.pen, s.prev = None, None
    s.view = view
    s.graph_last, s.graph_cache = 0.0, None
    s.dirty = True


def toggle_rose_mode():
    s.rose_mode = "energy" if s.rose_mode == "count" else "count"


def toggle_series_metric():
    s.series_metric = "coast" if s.series_metric == "total" else "total"
    s.graph_cache = None


XA, FW = FIELD + 15, PA - 30
XB, CW = FIELD + PA + 15, PB - 30
XB2 = XB + PB
LEFT_SHIFT = 18


def btn(x, y, w, h, label, action, ok=lambda: True, variant="normal"):
    buttons.append((pygame.Rect(x, y, w, h), label, action, ok, variant))


def pair(x, y, h, action, ok=lambda: True, width=FW):
    half = (width - 10) // 2
    btn(x, y, half, h, "−", lambda: action(-1), ok)
    btn(x + half + 10, y, half, h, "+", lambda: action(1), ok)


# ---- панель «Керування»: підготовка (поле, море, пензель, суша) -> запуск -> вигляд і база
pair(XA, 48 + LEFT_SHIFT, 28, resize)
btn(XA, 84 + LEFT_SHIFT, FW, 32, lambda: f"Море: {SEA[s.sea][1]}", change_sea,
    lambda: can_edit() and not s.playing)
btn(XA, 120 + LEFT_SHIFT, FW, 32, lambda: f"Хвиля: {WAVES[s.wave][1]}", change_wave,
    lambda: not busy())
btn(XA, 156 + LEFT_SHIFT, FW, 30, lambda: "Тільки течія: " + ("так" if waves_off() else "немає стрілок" if not s.arrows else "ні"),
    toggle_cur_only, lambda: can_edit() and bool(s.arrows))
btn(XA, 194 + LEFT_SHIFT, FW, 32, lambda: "Пензель: " + dict(TOOLS)[s.tool], change_tool, can_edit)
SEED_BOX = pygame.Rect(XA, 254 + LEFT_SHIFT, 66, 30)
btn(XA + 70, 254 + LEFT_SHIFT, 28, 30, "−", lambda: change_seed(-1))
btn(XA + 102, 254 + LEFT_SHIFT, 28, 30, "+", lambda: change_seed(1))
btn(XA + 134, 254 + LEFT_SHIFT, 66, 30, "Випадк.", random_seed)
btn(XA, 292 + LEFT_SHIFT, FW, 32, "Заповнення суші", lambda: fill(keep_walls=True), variant="outline")
btn(XA, 328 + LEFT_SHIFT, FW, 32, "Скасувати лінію", undo_line, can_undo_line)
btn(XA, 364 + LEFT_SHIFT, FW, 32, "Очистити", clear, variant="danger")
pair(XA, 424 + LEFT_SHIFT, 28, change_speed)
STEPS_BOX = pygame.Rect(XA, 478 + LEFT_SHIFT, 70, 30)
RUNS_BOX = pygame.Rect(XA + 76, 478 + LEFT_SHIFT, 50, 30)
THR_BOX = pygame.Rect(XA + 132, 478 + LEFT_SHIFT, 68, 30)
BOXES = (("seed", SEED_BOX), ("steps", STEPS_BOX), ("runs", RUNS_BOX), ("thr", THR_BOX))
btn(XA, 516 + LEFT_SHIFT, FW, 38, run_label, start_stop, run_ok, variant="primary")
btn(XA, 558 + LEFT_SHIFT, FW, 32, "Скинути", reset, started)
btn(XA, 598 + LEFT_SHIFT, FW, 32, lambda: "Карта: " + MAP_LABELS[s.vmap], change_map, map_ok)
PCUT_BOX = pygame.Rect(XA + 32, 654 + LEFT_SHIFT, 60, 28)
coast_on = lambda: s.vmap == "coast" and map_visible()
btn(XA, 654 + LEFT_SHIFT, 28, 28, "−", lambda: change_pcut(-1), coast_on)
btn(XA + 96, 654 + LEFT_SHIFT, 28, 28, "+", lambda: change_pcut(1), coast_on)
btn(XA, 690 + LEFT_SHIFT, FW, 32, "Запам'ятати еталон A", save_reference,
    lambda: not busy() and (started() or bool(s.avg and s.avg.n)))
# Спільні вкладки на обох екранах. Лежать на верхній панелі вікна, а не на карті.
NAV_TABS = [("Моделювання", "model"), ("Графіки та статистика", "charts")]
chart_buttons.extend([
    (pygame.Rect(24, 14, 177, 34), run_label, start_stop, run_ok, "primary"),
    (pygame.Rect(207, 14, 104, 34), "Скинути", reset, lambda: started() and not busy(), "normal"),
    (pygame.Rect(438, 14, 39, 34), "−", lambda: change_speed(-1), lambda: s.speed > 0, "normal"),
    (pygame.Rect(484, 14, 39, 34), "+", lambda: change_speed(1), lambda: s.speed < len(SPEEDS)-1, "normal"),
    (pygame.Rect(470, 414, 202, 29), lambda: "Роза: " + ("частота" if s.rose_mode == "count" else "навантаження"),
     toggle_rose_mode, lambda: True, "normal"),
    (pygame.Rect(1142, 414, 232, 29),
     lambda: "Серія: " + ("площа суші" if s.series_metric == "total" else "довжина берега"),
     toggle_series_metric, lambda: True, "normal"),
    # Прямий вибір розділу; активний позначається синьою рамкою.
    (pygame.Rect(1128, 14, 64, 34), "Ерозія", lambda: set_charts_page("erosion"),
     lambda: True, "page:erosion"),
    (pygame.Rect(1195, 14, 64, 34), "Рельєф", lambda: set_charts_page("relief"),
     lambda: True, "page:relief"),
    (pygame.Rect(1262, 14, 60, 34), "Темп", lambda: set_charts_page("tempo"),
     lambda: True, "page:tempo"),
    (pygame.Rect(1325, 14, 63, 34), "Серія", lambda: set_charts_page("series"),
     lambda: True, "page:series"),
    (pygame.Rect(975, 701, 60, 30), "−", lambda: change_series_page(-1),
     lambda: s.series_page > 0, "series:control"),
    (pygame.Rect(1040, 701, 60, 30), "+", lambda: change_series_page(1),
     lambda: s.series_page + 1 < series_page_count(), "series:control"),
    (pygame.Rect(1142, 701, 230, 30), "Зберегти CSV", export_series,
     lambda: bool(s.avg and s.avg.rows) and not busy(), "series:control"),
])

# ---- дві панелі «Модель»: стиль як у «Керування» (назва зверху, під нею пара широких кнопок −/+)
PINFO = {q[0]: q for q in RUN_PARAMS + BUILD_PARAMS}
PANEL_HEADS = [(XB, "Хвилі і течія", "до старту, крім перших двох"),
               (XB2, "Берег і хвилеріз", "зміна перезаповнює сушу")]
HEADERS, ROWS, TIPS = [], [], []
COLX, TOP = (XB, XB2), 65
# Відокремлюємо підзаголовки панелей від першої секції; висота рядків
# залишається достатньою для читання та поміщається у вікно 770 px.
ROW_STEP, ROW_BTN, ROW_OFF, SECTION_GAP, WIDE_H = 46, 26, 19, 5, 31
cy = [TOP, TOP]


def head(c, name):
    if cy[c] > TOP:
        cy[c] += SECTION_GAP
    HEADERS.append((name, COLX[c], cy[c]))
    cy[c] += 25


def row(c, name, label, desc, act, ok=lambda: True):
    x, y = COLX[c], cy[c]
    ROWS.append((label, x, y))
    TIPS.append((pygame.Rect(x, y, CW, ROW_STEP - 4), f"{name} — {desc}"))
    pair(x, y + ROW_OFF, ROW_BTN, act, ok, CW)
    cy[c] += ROW_STEP


def wide(c, label, action, ok=lambda: True):
    btn(COLX[c], cy[c], CW, WIDE_H, label, action, ok)
    cy[c] += WIDE_H + 4


def prow(c, key):
    _, name, desc, *_ = PINFO[key]
    row(c, name, lambda k=key, n=name: f"{n}: {s.par[k]:g}", desc, lambda d, k=key: change_par(k, d), can_edit)


head(0, "ХВИЛІ")
row(0, "Інтенсивність", lambda: f"Інтенсивність: ×{s.intensity:g}", "сила ударів хвиль",
    lambda d: change_param("intensity", d, 0.25, 0.25, 10))
row(0, "Інтервал T", lambda: f"Інтервал T: {s.period:g} кр.", "кроків між хвилями",
    lambda d: change_param("period", d, 5, 5, 300))
prow(0, "ANGLE_SIGMA")
prow(0, "ENERGY_SIGMA")
head(0, "ТЕЧІЯ")
for _k in ("K_CURR", "V_CRIT", "CURRENT_RADIUS", "V_CARRY", "CARRY_ALPHA"):
    prow(0, _k)
head(0, "НАНОСИ")
prow(0, "DEPOSIT_FRACTION")
prow(0, "SAND_HARDNESS")
head(0, "МІТКИ ЗОН")
TIPS.append((pygame.Rect(COLX[0], cy[0], CW, WIDE_H), MARK_HINT))
wide(0, lambda: "Розстановка міток: " + ("увімк." if s.marks_edit else "вимк."), toggle_marks_edit)
_half = (CW - 10) // 2
btn(COLX[0], cy[0], _half, WIDE_H, lambda: "Показ: " + ("так" if s.marks_show else "ні"), toggle_marks_show)
btn(COLX[0] + _half + 10, cy[0], _half, WIDE_H, "Очистити", clear_marks, lambda: bool(s.marks))
cy[0] += WIDE_H + 4

head(1, "БЕРЕГ")
wide(1, lambda: "Порода: " + ROCK_MODES[s.rock][1], change_rock, can_edit)
# Повзунок над параметрами висоти: чотири опорні позначки, будь-яка позиція 0..100.
TERRAIN_SLIDER = pygame.Rect(COLX[1], cy[1] + 18, CW, 31)
TIPS.append((pygame.Rect(COLX[1], cy[1], CW, 62),
             "Гористість 0..100: рівнини / пагорби / змішаний / гори; не відсоток площі гір"))
cy[1] += 62
row(1, "k вглиб", lambda: f"k вглиб: {s.k:g}", "зростання твердості вглиб суші",
    lambda d: change_param("k", d, 0.05, 0, 2), can_edit)
row(1, "Масштаб висот", lambda: f"Масштаб висот: {s.maxh} м", "верхня межа шкали; справжня вершина зазвичай нижча",
    lambda d: change_height("max", d * HEIGHT_STEP))
row(1, "Мін. висота", lambda: f"Мін. висота: {s.minh} м", "висота біля води",
    lambda d: change_height("min", d * HEIGHT_STEP))
for _k in ("HARD_MIN", "HARD_MAX", "ROCK_MIN", "ROCK_MAX", "LAYER_WEIGHT", "UNDERCUT_MAX"):
    prow(1, _k)
head(1, "ХВИЛЕРІЗ")
wide(1, lambda: "Хвилеріз руйнується: " + ("ні" if s.par["BREAKWATER_INDESTRUCTIBLE"] else "так"),
     toggle_wall_break, can_edit)
prow(1, "BREAKWATER_HARDNESS")
cy[1] += SECTION_GAP
wide(1, "Параметри за замовчуванням", reset_par, can_edit)


hints = ["Течія: потягни стрілку", "ПКМ: гумка / пауза / відкат",
         "Поріг: втрата поч. суші, %", "Кроки або поріг: що раніше"]

HEAT_BAR = heat_color(np.linspace(0, 1, 240))
LEGENDS = {"time": ("Карта: час розмиву", "вціліла", "розмита рано"),
           "energy": ("Карта: ерозійне навантаження", "немає", "відносний максимум"),
           "rate": ("Карта: інтенсивність навантаження", "0", ""),
           "rate_mean": ("Карта: сер. інтенсивність навантаж.", "0", ""),
           "damage": ("Карта: втрата початкової міцності", "0%", "100%"),
           "prob": ("Карта: розмито хоч раз", "0%", "100%"),
           "prob_final": ("Карта: кінцева втрата суші", "0%", "100%"),
           "mean": ("Карта: сер. ерозійне навантаження", "немає", "відносний максимум")}


def fit_label(value, face, width):
    """Не обрізати текст за краями кнопки/панелі навіть на іншій ОС."""
    value = str(value)
    if width is None or face.size(value)[0] <= width:
        return value
    ellipsis = "…"
    while value and face.size(value + ellipsis)[0] > width:
        value = value[:-1]
    return value + ellipsis if value else ellipsis


def text(msg, x, y, color=None, small=False, bold=False, width=None):
    face = font_small if small else font_section if bold else font
    ink = UI_TEXT if color is None else color
    blit_caption(screen, fit_label(msg, face, width), face, ink, position=(int(x), int(y)))


def draw_title(msg, x, y, width=265):
    blit_caption(screen, fit_label(msg, font_title, width), font_title, UI_TEXT,
                 position=(int(x), int(y)))


def draw_section(msg, x, y, width):
    text(msg, x, y + 1, UI_ACCENT_TEXT, bold=True, width=width)
    line_start = x + font_section.size(str(msg))[0] + 12
    if line_start < x + width:
        pygame.draw.line(screen, UI_BORDER, (line_start, y + 11), (x + width, y + 11))


def draw_button(rect, label, enabled=True, hovered=False, variant="normal", selected=False):
    """Один стиль для головного вікна і графіків: гострі кути, спільні кольори."""
    if not enabled:
        fill, border, ink = UI_DISABLED, UI_BORDER, UI_DISABLED_TEXT
    elif selected:
        fill, border, ink = UI_PANEL_ALT, UI_ACCENT, UI_TEXT
    elif variant == "primary":
        fill, border, ink = (UI_ACCENT_HOVER if hovered else UI_ACCENT), UI_ACCENT_HOVER, (14, 25, 42)
    elif variant == "danger":
        fill, border, ink = (76, 55, 65) if hovered else UI_BUTTON, (121, 83, 91), UI_TEXT
    elif variant == "outline":
        fill, border, ink = (37, 66, 96) if hovered else UI_BUTTON, UI_ACCENT, UI_TEXT
    else:
        fill, border, ink = (UI_BUTTON_HOVER if hovered else UI_BUTTON), UI_BORDER, UI_TEXT
    pygame.draw.rect(screen, fill, rect)
    pygame.draw.rect(screen, border, rect, 1)
    if selected:
        pygame.draw.rect(screen, UI_ACCENT, (rect.x, rect.bottom - 3, rect.w, 3))
    caption = label() if callable(label) else label
    face = font_small if rect.w < 115 else font
    caption = fit_label(caption, face, rect.w - 12)
    blit_caption(screen, caption, face, ink, center=rect.center)


def draw_input(rect, value, active=False, disabled=False):
    fill = UI_DISABLED if disabled else UI_PANEL_ALT if active else UI_BUTTON
    border = UI_BORDER if disabled else UI_ACCENT if active else UI_BORDER
    pygame.draw.rect(screen, fill, rect)
    pygame.draw.rect(screen, border, rect, 2 if active else 1)
    ink = UI_DISABLED_TEXT if disabled else UI_TEXT
    caption = fit_label(value, font, rect.w - 14)
    blit_caption(screen, caption, font, ink, midleft=(rect.x + 7, rect.centery))


def draw_parameter_label(label, x, y, width):
    """Назва зліва, світле значення справа, без перетину навіть за довгої назви."""
    if ": " in label:
        name, value = label.rsplit(": ", 1)
        value_w = font_small.size(value)[0]
        gap = 14
        if value_w < width * 0.53:
            name_width = width - value_w - gap
            if name_width > 36:
                text(name, x, y + 2, UI_TEXT, small=True, width=name_width)
                text(value, x + width - value_w, y + 2, UI_ACCENT_TEXT, small=True)
                return
    text(label, x, y + 2, UI_TEXT, small=True, width=width)


def draw_ruggedness_slider():
    x, y, w = TERRAIN_SLIDER.x, TERRAIN_SLIDER.y, TERRAIN_SLIDER.w
    title_y = y - 18
    text("Гористість рельєфу" if s.relief_algorithm == core.RELIEF_ALGORITHM else
         "Старий рельєф (рух = новий)", x, title_y, UI_TEXT, small=True,
         width=w - font_small.size("100%")[0] - 8)
    v = f"{s.ruggedness}%"
    text(v, x + w - font_small.size(v)[0], title_y, UI_ACCENT_TEXT, small=True)
    start, end, middle = x + 12, x + w - 12, y + 9
    pygame.draw.line(screen, UI_BORDER, (start, middle), (end, middle), 5)
    amount = start + round((end - start) * s.ruggedness / 100)
    pygame.draw.line(screen, UI_ACCENT, (start, middle), (amount, middle), 5)
    anchors = ((0, "Рівн."), (33, "Паг."), (66, "Зміш."), (100, "Гори"))
    for value, label in anchors:
        px = start + round((end - start) * value / 100)
        pygame.draw.line(screen, UI_MUTED, (px, middle - 6), (px, middle + 6), 1)
        text(label, max(x, min(px - font_small.size(label)[0] // 2,
                               x + w - font_small.size(label)[0])),
             y + 16, UI_MUTED, small=True)
    pygame.draw.circle(screen, UI_TEXT if can_edit() else UI_DISABLED_TEXT,
                       (amount, middle), 7)


def clamp_legend_position(pos, size):
    """Легенда не виходить за карту."""
    x, y = pos
    w, h = size
    return (max(8, min(int(x), FIELD - w - 8)),
            max(8, min(int(y), FIELD - h - 8)))


def legend_box(width, height):
    pos = s.legend_pos if s.legend_pos is not None else (8, FIELD - height - 8)
    box = pygame.Rect(clamp_legend_position(pos, (width, height)), (width, height))
    s.legend_rect = box
    return box


def drag_legend(pos):
    if s.legend_drag is not None and s.legend_rect is not None:
        dx, dy = s.legend_drag
        s.legend_pos = clamp_legend_position((pos[0] - dx, pos[1] - dy), s.legend_rect.size)
        s.legend_rect.topleft = s.legend_pos


def draw_coast_legend():
    land = s.relief["land"]
    p = s.avg.final_dead / s.avg.n
    total = max(int(land.sum()), 1)
    kept = 100 * int((land & (p < s.pcut / 100 - 1e-9)).sum()) / total
    band = 100 * int((land & (p >= COAST_BAND[0]) & (p < COAST_BAND[1])).sum()) / total
    fr = np.array(s.avg.fracs) * 100
    title = f"Берег після серії, N={s.avg.n}"
    notes = [f"жовта: кінцева втрата менш ніж у {s.pcut}% прогонів", "помаранч.: межі 10% і 90% прогонів",
             f"лишилось {kept:.0f}% суші, у смузі {band:.0f}%",
             f"середнє за прогонами: {fr.mean():.0f} ± {fr.std():.0f}%", "пунктир: початковий берег"]
    height = 30 + 16 * len(notes)
    box = legend_box(330, height)
    shade = pygame.Surface(box.size, pygame.SRCALPHA)
    shade.fill((15, 23, 35, 223))
    screen.blit(shade, box)
    text(title, box.x + 8, box.y + 4, small=True)
    for k, line in enumerate(notes):
        text(line, box.x + 8, box.y + 26 + 16 * k, UI_MUTED, True)


def draw_legend(mode):
    if mode == "coast":
        draw_coast_legend()
        return
    notes = []
    if mode == "sediment":
        title = f"Карта: наноси, крок {s.sim.tick}"
        notes = ["блакитний: завислі у воді", "жовтий: донні відклади",
                 "інтенсивність: від 0 до 1+ од./клітинку"]
        box = legend_box(320, 100)
        shade = pygame.Surface(box.size, pygame.SRCALPHA)
        shade.fill((15, 23, 35, 223))
        screen.blit(shade, box)
        text(title, box.x + 8, box.y + 4, small=True)
        for k, line in enumerate(notes):
            text(line, box.x + 8, box.y + 28 + 21 * k, UI_MUTED, True)
        return
    if mode == "compare":
        ref = s.reference
        diff = comparison_data()
        if not comparable_geometry():
            notes = ["Інша геометрія/seed: не можна порівняти"]
        elif ref.kind == "series":
            if diff is None:
                notes = ["Потрібна нова серія B за тими самими умовами",
                         "A і B: однакові кроки та поріг втрати"]
            else:
                notes = [f"A: {ref.n} прогонів, B: {s.avg.n} прогонів",
                         "порівнюються кінцеві стани (не час)"]
        elif diff is None:
            notes = [f"Запусти B щонайменше до кроку {ref.tick}",
                     "порівняння за однаковий час"]
        else:
            notes = [f"A і B на кроці {ref.tick}"]
        if diff is not None:
            vals = diff[ref.land]
            notes.append(f"середня різниця: {100 * vals.mean():+.1f} в.п.")
        height = 77 + 16 * len(notes)
        box = legend_box(350, height)
        shade = pygame.Surface(box.size, pygame.SRCALPHA)
        shade.fill((15, 23, 35, 223))
        screen.blit(shade, box)
        text("Порівняння: B проти еталону A", box.x + 8, box.y + 4, small=True)
        colors = np.vstack((np.linspace([230, 45, 45], [180, 180, 180], 120),
                            np.linspace([180, 180, 180], [50, 210, 85], 120)))
        for i, color in enumerate(colors):
            pygame.draw.line(screen, color, (box.x + 8 + i, box.y + 26),
                             (box.x + 8 + i, box.y + 36))
        text("гірше у B", box.x + 8, box.y + 40, UI_MUTED, True)
        text("краще у B", box.x + 248 - font_small.size("краще у B")[0],
             box.y + 40, UI_MUTED, True)
        for k, line in enumerate(notes):
            text(line, box.x + 8, box.y + 58 + 16 * k, UI_MUTED, True)
        return

    bar = HEAT_BAR
    title, low, high = LEGENDS[mode]
    if mode in ("rate", "rate_mean"):
        high = f"≥{rate_top():.3g} на 1000 кр."
    if mode in AVG_MODES:
        fr = np.array(s.avg.fracs) * 100
        title += f", N={s.avg.n}"
        info = f"суші лишилось {fr.mean():.0f} ± {fr.std():.0f}%"
        if s.avg.delta is not None:
            info += f", зміна карти {s.avg.delta * 100:.1f}%"
        notes = [info]
        if s.thr > 0:
            hit = [t for t in s.avg.times if t is not None]
            if hit:
                notes.append(f"до порогу {s.thr}%: {np.mean(hit):.0f} ± {np.std(hit):.0f} кр. ({len(hit)} з {s.avg.n})")
            else:
                notes.append(f"поріг {s.thr}% не досягнуто")
    else:
        title += f", крок {s.sim.tick}"
    height = 62 + 16 * len(notes)
    box = legend_box(340, height)
    shade = pygame.Surface(box.size, pygame.SRCALPHA)
    shade.fill((15, 23, 35, 223))
    screen.blit(shade, box)
    text(title, box.x + 8, box.y + 4, small=True)
    for i, color in enumerate(bar):
        pygame.draw.line(screen, color, (box.x + 8 + i, box.y + 26), (box.x + 8 + i, box.y + 36))
    text(low, box.x + 8, box.y + 40, UI_MUTED, True)
    text(high, box.x + 248 - font_small.size(high)[0], box.y + 40, UI_MUTED, True)
    for k, line in enumerate(notes):
        text(line, box.x + 8, box.y + 58 + 16 * k, UI_MUTED, True)


# ---- Друга вкладка. Всі графіки малюються засобами pygame, без matplotlib.
GRAPH_BG = UI_PANEL_ALT
GRAPH_GRID = UI_BORDER
GRAPH_TEXT = UI_TEXT
GRAPH_AREA = ((94, 178, 255), (245, 187, 105), (115, 216, 173))


def draw_small(msg, x, y, color=GRAPH_TEXT):
    blit_caption(screen, str(msg), font_small, color, position=(int(x), int(y)))


def graph_panel(rect, title):
    pygame.draw.rect(screen, GRAPH_BG, rect)
    pygame.draw.rect(screen, UI_BORDER, rect, 1)
    pygame.draw.rect(screen, UI_ACCENT, (rect.x + 1, rect.y + 1, 3, 34))
    text(title, rect.x + 16, rect.y + 10, UI_TEXT, bold=True, width=rect.w - 32)


def graph_lines(rect, curves, unit, y_zero=False, band=None, placeholder="Ще немає даних"):
    """curves: [(label, x, y, rgb)], optional band: (x, low, high)."""
    # Вісь Y має власний відступ для чисел; верхню частину звільняємо
    # від конфлікту з легендою та одиницями вимірювання.
    left, top = rect.x + 64, rect.y + 86
    w, h = rect.w - 88, rect.h - 130
    if not curves or not any(len(c[1]) for c in curves):
        draw_small(placeholder, rect.x + 25, rect.y + rect.h // 2, UI_MUTED)
        return
    xs = [np.asarray(c[1], dtype=float) for c in curves if len(c[1])]
    ys = [np.asarray(c[2], dtype=float) for c in curves if len(c[2])]
    x_min, x_max = 0, max(float(v[-1]) for v in xs)
    all_y = np.concatenate(ys)
    valid_y = all_y[np.isfinite(all_y)]
    if band is not None:
        for edge in band[1:]:
            edge = np.asarray(edge, dtype=float)
            valid_y = np.concatenate((valid_y, edge[np.isfinite(edge)]))
    if not valid_y.size:
        draw_small(placeholder, rect.x + 25, rect.y + rect.h // 2, UI_MUTED)
        return
    data_min, data_max = float(valid_y.min()), float(valid_y.max())
    if unit == "%":
        # Площа відносно початкової суші: до 100% — шкала 0..100,
        # але при прирості суші понад 100% не обрізаємо графік.
        y_min = 0.0
        y_max = max(100.0, 25.0 * math.ceil(data_max / 25.0))
    else:
        y_min = min(0.0, data_min) if y_zero else data_min
        y_max = data_max
        if y_zero:
            y_max = max(y_max * 1.12, 1.0)
        else:
            span = max(y_max - y_min, 1.0)
            y_min = max(0, y_min - 0.12 * span)
            y_max += 0.12 * span
        if y_max <= y_min:
            y_max = y_min + 1
    x_max = max(x_max, 1.0)

    def coords(x, y):
        px = left + (np.asarray(x) - x_min) * w / (x_max - x_min)
        py = top + h - (np.asarray(y) - y_min) * h / (y_max - y_min)
        return np.column_stack((np.rint(px).astype(int), np.rint(py).astype(int)))

    for i in range(5):
        yy = top + round(h * i / 4)
        pygame.draw.line(screen, GRAPH_GRID, (left, yy), (left + w, yy), 1)
        val = y_max - (y_max - y_min) * i / 4
        tick = f"{val:.0f}"
        tick_x = left - 12 - font_small.size(tick)[0]
        tick_y = yy - font_small.get_height() // 2
        draw_small(tick, tick_x, tick_y, UI_MUTED)
        xx = left + round(w * i / 4)
        pygame.draw.line(screen, GRAPH_GRID, (xx, top), (xx, top + h), 1)
        x_tick = f"{x_max * i / 4:.0f}"
        tick_x = max(rect.x + 8, min(xx - font_small.size(x_tick)[0] // 2,
                                     rect.right - 8 - font_small.size(x_tick)[0]))
        draw_small(x_tick, tick_x, top + h + 5, UI_MUTED)
    # Назву одиниць відображаємо в рядку легенди, НЕ поруч із верхньою
    # поділкою осі Y (раніше "%" накладався на число 112).
    if unit:
        draw_small(unit, rect.right - 18 - font_small.size(unit)[0], rect.y + 38, UI_MUTED)
    draw_small("Модельні кроки", left + max(0, w // 2 - 50), top + h + 23,
               UI_MUTED)

    if band is not None and len(band[0]) > 1:
        x, low, high = band
        poly = np.vstack([coords(x, low), coords(x[::-1], high[::-1])])
        surface = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        loc = [(int(pt[0] - rect.x), int(pt[1] - rect.y)) for pt in poly]
        pygame.draw.polygon(surface, (134, 143, 164, 42), loc)
        screen.blit(surface, rect.topleft)

    legend_x = rect.x + 18
    for label, x, y, color in curves:
        if not len(x):
            continue
        pts = coords(x, y)
        if len(pts) >= 2:
            # Усі виміри зберігаються. Для растрового графіка залишаємо
            # першу, останню і крайні точки в кожній колонці пікселів.
            # Це зберігає короткі піки навіть на дуже довгих рядах.
            if len(pts) > 4 * w:
                edges = np.r_[0, np.flatnonzero(np.diff(pts[:, 0])) + 1, len(pts)]
                keep = []
                for a, b in zip(edges[:-1], edges[1:]):
                    yy = pts[a:b, 1]
                    keep.extend(sorted({int(a), int(b-1), int(a + yy.argmin()), int(a + yy.argmax())}))
                pts = pts[keep]
            stairs = np.empty((2 * len(pts) - 1, 2), dtype=pts.dtype)
            stairs[::2] = pts
            stairs[1::2, 0] = pts[1:, 0]
            stairs[1::2, 1] = pts[:-1, 1]
            pygame.draw.lines(screen, color, False,
                              [(int(p[0]), int(p[1])) for p in stairs], 2)
        else:
            pygame.draw.circle(screen, color, (int(pts[0][0]), int(pts[0][1])), 3)
        pygame.draw.line(screen, color, (legend_x, rect.y + 46), (legend_x + 15, rect.y + 46), 3)
        draw_small(label, legend_x + 21, rect.y + 38)
        legend_x += 30 + font_small.size(label)[0] + 17


def series_stat_data(avg, attr):
    if not avg or not avg.curves:
        return None
    max_tick = max(float(c.ticks[-1]) for c in avg.curves)
    # Порівнюємо значення на однакових цілих кроках, не інтерполюємо
    # між подіями. Повні журнали кожного прогону залишаються в avg.curves.
    # Для типових серій рахуємо статистику на кожному цілому кроці.
    # Для дуже великих серій обмежуємо лише точки відображення, не журнал.
    if (int(max_tick) + 1) * len(avg.curves) <= 2_000_000:
        times = np.arange(int(max_tick) + 1, dtype=float)
    else:
        times = np.unique(np.r_[np.rint(np.linspace(0, max_tick, min(int(max_tick) + 1, 600))),
                                [c.ticks[-1] for c in avg.curves]])
    vals = []
    for c in avg.curves:
        ix = np.maximum(0, np.searchsorted(c.ticks, times, side="right") - 1)
        values = np.asarray(getattr(c, attr), dtype=float)[ix]
        values[times > float(c.ticks[-1])] = np.nan  # не продовжуємо завершені прогони
        vals.append(values)
    v = np.stack(vals)
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(v, axis=0)
        median = np.nanmedian(v, axis=0)
        low = np.nanmin(v, axis=0)
        high = np.nanmax(v, axis=0)
    return SimpleNamespace(x=times, mean=mean, median=median, low=low, high=high)


def graph_rose(rect, counts, power):
    cx, cy, radius = rect.x + 208, rect.y + 185, 110
    count = float(np.sum(counts))
    if count <= 0:
        draw_small("Хвилі ще не випускалися / режим лише течії", rect.x + 28, rect.y + 150)
        return
    metric = counts if s.rose_mode == "count" else power
    peak = max(1e-9, float(np.max(metric)))
    for frac in (0.25, 0.5, 0.75, 1.0):
        pygame.draw.circle(screen, GRAPH_GRID, (cx, cy), round(radius * frac), 1)
    pygame.draw.line(screen, GRAPH_GRID, (cx, cy - radius), (cx, cy + radius))
    pygame.draw.line(screen, GRAPH_GRID, (cx - radius, cy), (cx + radius, cy))
    for i, value in enumerate(metric):
        if value <= 0:
            continue
        r = radius * (float(value) / peak)
        angle = 2 * math.pi * i / len(metric)
        d = 0.83 * math.pi / len(metric)
        points = [(cx, cy)]
        for a in np.linspace(angle - d, angle + d, 5):
            points.append((round(cx + r * math.sin(a)), round(cy - r * math.cos(a))))
        mean_power = power[i] / max(1, counts[i])
        color = ((90, 179, 228) if mean_power < 1 else
                 (243, 187, 88) if mean_power < 2.5 else (232, 98, 90))
        pygame.draw.polygon(screen, color, points)
    for name, dx, dy in (("Пн", 0, -radius - 23), ("Сх", radius + 14, -9),
                         ("Пд", 0, radius + 7), ("Зх", -radius - 26, -9)):
        draw_small(name, cx + dx - (12 if dx == 0 else 0), cy + dy)
    tx = rect.x + 367
    draw_small(f"Випущено хвиль: {int(count)}", tx, rect.y + 103)
    draw_small(f"Сумарне навант.: {float(power.sum()):.1f}", tx, rect.y + 128)
    draw_small(f"Середня сила: {power.sum() / count:.2f}", tx, rect.y + 153)
    draw_small("Колір = середня сила хвиль", tx, rect.y + 194, UI_MUTED)
    for j, (name, col) in enumerate((("слабкі", (90, 179, 228)),
                                      ("помірні", (243, 187, 88)),
                                      ("сильні", (232, 98, 90)))):
        pygame.draw.rect(screen, col, (tx, rect.y + 218 + 23*j, 12, 12))
        draw_small(name, tx + 20, rect.y + 215 + 23*j)
    draw_small("Сектор 22.5°; напрямок ЗВІДКИ йде хвиля", rect.x + 18,
               rect.bottom - 24, (171, 181, 196))


def chart_button_visible(rect):
    # Кнопки на графіках ерозії не перекривають інструменти аналізу рельєфу.
    if rect.y == 701:
        return s.charts_page == "series"
    return rect.y < 400 or s.charts_page == "erosion"


def draw_chart_buttons(mx, my):
    for rect, label, _, ok, variant in chart_buttons:
        if chart_button_visible(rect) and variant != "series:control":
            is_page = variant.startswith("page:")
            draw_button(rect, label, enabled=ok(), hovered=rect.collidepoint(mx, my),
                        variant="normal" if is_page or variant == "series:control" else variant,
                        selected=is_page and s.charts_page == variant[5:])


def relief_bar_graph(rect, caption, categories, values, color, maximum=None, empty=None):
    graph_panel(rect, caption)
    if values is None:
        draw_small("Заповни сушу, щоб отримати дані", rect.x + 24,
                   rect.y + rect.h // 2, UI_MUTED)
        return
    values = np.asarray(values, dtype=float)
    left, right = rect.x + 66, rect.right - 24
    top, bottom = rect.y + 68, rect.bottom - 57
    width, height = right - left, bottom - top
    if maximum is None:
        maximum = max(1.0, float(np.nanmax(values)) * 1.16) if np.any(np.isfinite(values)) else 1.0
    for step in range(5):
        y = bottom - round(height * step / 4)
        pygame.draw.line(screen, GRAPH_GRID, (left, y), (right, y))
        tick = f"{maximum * step / 4:.0f}"
        draw_small(tick, left - 12 - font_small.size(tick)[0],
                   y - font_small.get_height() // 2, UI_MUTED)
    gap = width / len(values)
    for i, (name, val) in enumerate(zip(categories, values)):
        cx = int(left + (i + 0.5) * gap)
        available = min(50, int(gap * 0.64))
        if np.isfinite(val):
            h = max(1, round(height * min(1.0, max(0, val / maximum)))) if val > 0 else 0
            if h:
                pygame.draw.rect(screen, color, (cx - available // 2, bottom - h, available, h))
            caption_value = f"{val:.1f}%" if maximum == 100 else f"{val:.1f}"
        else:
            caption_value = "—"
        draw_small(caption_value, cx - font_small.size(caption_value)[0] // 2,
                   max(top - 1, bottom - (round(height * min(1, max(0, val / maximum))) if np.isfinite(val) else 0) - 19),
                   UI_MUTED)
        draw_small(name, cx - font_small.size(name)[0] // 2,
                   bottom + 12, UI_MUTED)
    if empty:
        draw_small(empty, rect.x + 20, rect.bottom - 22, UI_MUTED)


def draw_relief_charts():
    a = pygame.Rect(24, 82, 675, 311)
    b = pygame.Rect(712, 82, 675, 311)
    c = pygame.Rect(24, 407, 675, 341)
    d = pygame.Rect(712, 407, 675, 341)
    stats = current_relief_stats()
    labels = None if stats is None else [
        f"{stats['edges'][i]:.0f}–{stats['edges'][i+1]:.0f}"
        for i in range(6)]
    if labels is None:
        relief_bar_graph(a, "Розподіл суші за висотою (м)", [], None, GRAPH_AREA[0])
        relief_bar_graph(b, "Втрачена початкова суша за висотою", [], None, GRAPH_AREA[1])
        relief_bar_graph(c, "Ерозія прибережних схилів", [], None, GRAPH_AREA[2])
    else:
        relief_bar_graph(a, "Розподіл суші за висотою (м)", labels,
                         stats['height_percent'], GRAPH_AREA[0], maximum=100,
                         empty="Частка клітинок від початкової площі (%)")
        relief_bar_graph(b, "Втрачена початкова суша за висотою", labels,
                         stats['erosion_percent'], GRAPH_AREA[1], maximum=100,
                         empty="Розмито в межах КОЖНОЇ початкової групи (%)")
        relief_bar_graph(c, "Ерозія прибережних схилів", ["0–50", "50–200", ">200"],
                         stats['shore_erosion'], GRAPH_AREA[2], maximum=100,
                         empty="Лише смуга суші до 2,5 кл. від води; м/кл.")
    graph_panel(d, "Характеристики початкового рельєфу")
    if stats is None:
        draw_small("Спершу заповни сушу", d.x + 22, d.y + 80, UI_MUTED)
        return
    initial = s.relief_summary or stats
    lines = [
        ("Гористість (задано)", f"{s.ruggedness}%" if s.relief_algorithm != "legacy" else "Старий режим"),
        ("Середня висота", f"{initial['average_height']:.1f} м"),
        ("Максимальна висота", f"{initial['max_height']:.1f} м"),
        ("Перепад висот", f"{initial['height_range']:.1f} м"),
        ("Середня крутизна", f"{initial['average_slope']:.1f} м/кл."),
        ("Крутизна прибережної смуги", f"{initial['coastal_slope']:.1f} м/кл."),
    ]
    for i, (name, value) in enumerate(lines):
        yy = d.y + 55 + i * 27
        draw_small(name, d.x + 20, yy, UI_MUTED)
        draw_small(value, d.right - 20 - font_small.size(value)[0], yy, UI_ACCENT_TEXT)
    draw_small("Фактична частка класів (від висоти):", d.x + 20, d.y + 222, UI_TEXT)
    for i, (name, ratio) in enumerate(zip(("Рівнини", "Пагорби", "Гори"), initial['shares'])):
        xx = d.x + 20 + i * 216
        draw_small(f"{name}: {ratio:.1f}%", xx, d.y + 250, GRAPH_AREA[i])
    draw_small("Класи: <22%, 22–58%, ≥58% заданого діапазону висот.",
               d.x + 20, d.y + 278, UI_MUTED)
    draw_small("Схил у м/кл. — модельна оцінка, не градуси.",
               d.x + 20, d.y + 302, UI_MUTED)


def erosion_stage_samples(trace, max_stages=20):
    """Перший модельний крок досягнення кожного порогу (без інтерполяції)."""
    t = np.asarray(trace.ticks, dtype=float)
    original = np.asarray(trace.original, dtype=float)
    contacts = np.asarray(trace.contacts, dtype=float)
    if t.size < 2:
        return np.empty(0), np.empty(0), np.empty(0), 1
    lost = np.maximum.accumulate(np.clip(100 - original, 0, 100))
    step = 1 if lost[-1] <= 20 else 5
    levels = np.arange(step, min(100, int((lost[-1] + 1e-9) // step) * step) + 1, step, dtype=float)
    if levels.size > max_stages:
        levels = levels[-max_stages:]
    indices = np.minimum(np.searchsorted(lost, levels - 1e-9, side="left"), len(t) - 1)
    return levels, t[indices], contacts[indices], step


def draw_stage_bars(rect, title, levels, values, color, interval, unit, empty):
    graph_panel(rect, title)
    if not len(levels):
        draw_small(empty, rect.x + 23, rect.y + rect.h // 2, UI_MUTED)
        return
    left, right = rect.x + 69, rect.right - 20
    top, bottom = rect.y + 81, rect.bottom - 57
    width, height = right - left, bottom - top
    max_val = max(1., float(np.nanmax(values)) * 1.14)
    for i in range(5):
        yy = bottom - round(height * i / 4)
        pygame.draw.line(screen, GRAPH_GRID, (left, yy), (right, yy))
        lab = f"{max_val * i / 4:,.0f}".replace(",", " ")
        draw_small(lab, left - 10 - font_small.size(lab)[0], yy - 8, UI_MUTED)
    n = len(values)
    gap = width / n
    for i, (level, value) in enumerate(zip(levels, values)):
        cx = round(left + gap * (i + 0.5))
        bar_h = round(height * max(0, value) / max_val)
        bw = max(3, min(36, int(gap * 0.7)))
        if bar_h > 0:
            pygame.draw.rect(screen, color, (cx - bw // 2, bottom - bar_h, bw, bar_h))
        if n <= 10 or i % max(1, math.ceil(n / 10)) == 0 or i == n-1:
            txt = f"{level:g}"
            draw_small(txt, cx - font_small.size(txt)[0] // 2, bottom + 9, UI_MUTED)
    draw_small(f"Втрачено початкової суші, % · крок {interval}%", rect.x + 17, rect.bottom - 25, UI_MUTED)
    draw_small(unit, rect.right - 18 - font_small.size(unit)[0], rect.y + 40, UI_MUTED)


def draw_tempo_charts():
    r1 = pygame.Rect(24, 82, 675, 311)
    r2 = pygame.Rect(712, 82, 675, 311)
    r3 = pygame.Rect(24, 407, 675, 341)
    r4 = pygame.Rect(712, 407, 675, 341)
    trace = (s.batch.trace if s.batch and not s.batch.parallel and
             hasattr(s.batch, "trace") else s.trace)
    if trace is None or len(trace.ticks) < 2:
        for rect, title in [(r1, "Кроки на кожний етап втрати суші"),
                            (r2, "Контакти на кожний етап втрати суші"),
                            (r3, "Накопичені контакти з берегом"),
                            (r4, "Показники темпу ерозії")]:
            graph_panel(rect, title)
            draw_small("Дані з’являться після запуску одиночної симуляції",
                       rect.x + 24, rect.y + rect.h // 2, UI_MUTED)
        return

    levels, t_at, hits_at, delta = erosion_stage_samples(trace)
    # Інтервали в графіках — приріст від попереднього досягнутого порогу.
    # Коли відображаються лише останні 20 порогів, перший інтервал
    # потрібно брати від попереднього порогу, а не від нульового кроку.
    if len(levels):
        tvals = np.empty(len(levels))
        hvals = np.empty(len(levels))
        tt = np.asarray(trace.ticks, dtype=float)
        ll = np.maximum.accumulate(100 - np.asarray(trace.original, dtype=float))
        hh = np.asarray(trace.contacts, dtype=float)
        for i, level in enumerate(levels):
            if i:
                ptime, phits = t_at[i - 1], hits_at[i - 1]
            elif level == delta:
                ptime, phits = tt[0], hh[0]
            else:
                prev = level - delta
                k = int(np.searchsorted(ll, prev - 1e-9, side="left"))
                ptime, phits = tt[k], hh[k]
            tvals[i] = max(0, t_at[i] - ptime)
            hvals[i] = max(0, hits_at[i] - phits)
    else:
        tvals, hvals = np.empty(0), np.empty(0)
    empty = "Поки не втрачено 1% початкової суші"
    draw_stage_bars(r1, "Кроки на кожний етап втрати суші", levels, tvals,
                    GRAPH_AREA[0], delta, "кроків", empty)
    draw_stage_bars(r2, "Контакти на кожний етап втрати суші", levels, hvals,
                    GRAPH_AREA[1], delta, "контактів", empty)
    graph_panel(r3, "Накопичені контакти з берегом")
    graph_lines(r3, [("Контакти", np.asarray(trace.ticks),
                      np.asarray(trace.contacts), GRAPH_AREA[2])],
                "контактів", y_zero=True)
    graph_panel(r4, "Темп окремого прогону (не середнє серії)" if s.avg and s.avg.n else "Показники темпу ерозії")
    lost_now = max(0., 100 - float(trace.original[-1]))
    rows = [
        ("Модельних кроків", f"{int(trace.ticks[-1]):,}".replace(",", " ")),
        ("Втрачено початкової суші", f"{lost_now:.2f}%"),
        ("Контактів із берегом", f"{int(trace.contacts[-1]):,}".replace(",", " ")),
        ("Випущено хвиль", f"{int(trace.waves[-1]):,}".replace(",", " ")),
        ("Досягнуто порогів втрати", f"{len(levels)} (крок {delta}%)"),
    ]
    if len(levels):
        rows.extend([
            (f"Останні {delta}%: кроків", f"{tvals[-1]:.0f}"),
            (f"Останні {delta}%: контактів", f"{hvals[-1]:.0f}"),
        ])
    for i, (lab, val) in enumerate(rows):
        y = r4.y + 52 + 31 * i
        draw_small(lab, r4.x + 20, y, UI_MUTED)
        draw_small(val, r4.right - 20 - font_small.size(val)[0], y, UI_ACCENT_TEXT)
    draw_small("Контакт = вплив на клітинку (хвиля або течія), не окрема хвиля.",
               r4.x + 20, r4.bottom - 52, UI_MUTED)
    draw_small("Час вимірюється у модельних кроках, а не в секундах.",
               r4.x + 20, r4.bottom - 30, UI_MUTED)


def geometry_label(geometry):
    return (f"Початкова суша: {geometry.area:,} кл. ({geometry.percent:.2f}% карти)"
            f"   |   Початкова довжина берега: {geometry.coast:,} ребер").replace(",", " ")


def geometry_number(value):
    return f"{value:,}".replace(",", " ")


def erosion_geometry_labels(sim, trace):
    initial = initial_geometry_stats(sim)
    start_area = geometry_number(initial.area)
    start_coast = geometry_number(initial.coast)
    if trace is not None and len(trace.ticks):
        # Відсотки в журналі точні, не округлені для екрана.
        # Після паралельної серії беремо кінцеві дані саме з показаного прогону.
        area = round(float(trace.total[-1]) * initial.area / 100)
        coast = int(trace.coast[-1])
        return (f"Поч.: {start_area} кл.   |   Поточна: {geometry_number(area)} кл.",
                f"Поч.: {start_coast} ребер   |   Поточна: {geometry_number(coast)} ребер")
    return (f"Початкова площа: {start_area} кл. ({initial.percent:.1f}% карти)",
            f"Початкова довжина: {start_coast} ребер")


def final_geometry_stats(rows):
    """Середнє кінцевих станів окремих прогонів, а не остання точка графіка."""
    return SimpleNamespace(total=float(np.mean([r.final_total for r in rows])),
                           coast=float(np.mean([r.final_coast for r in rows])),
                           sand=float(np.mean([r.final_sand for r in rows])))


def draw_series_charts():
    panel = pygame.Rect(24, 82, 1363, 666)
    a = s.avg
    graph_panel(panel, f"Статистика серії · N={a.n if a else 0}")
    if not a or not a.rows:
        if have() and not needs_fill():
            text(geometry_label(initial_geometry_stats(s.sim)), 46, 124, UI_ACCENT_TEXT, width=1320)
        text("Запусти серію, щоб отримати статистику окремих прогонів.", 46, 156, UI_MUTED)
        return
    if have() and not needs_fill() and a.key[-1] != hash(s.sim.g_init.tobytes()):
        text(geometry_label(initial_geometry_stats(s.sim)), 46, 124, UI_ACCENT_TEXT, width=1320)
        text("Показники нової карти. Запусти нову серію; попередні результати ще можна зберегти у CSV.",
             46, 156, UI_MUTED, width=1320)
        return
    hit = [r for r in a.rows if r.hit is not None]
    rows_for_stats = hit if a.threshold else a.rows
    def fmt(v):
        return f"{v:,.0f}".replace(",", " ")
    def metrics(rows, field):
        if not rows:
            return ["—"] * 4
        v = np.array([getattr(r, field) for r in rows], dtype=float)
        return [fmt(v.mean()), fmt(v.min()), fmt(v.max()), fmt(v.std())]
    note = (f"Поріг: {a.threshold}% початкової суші · Досягли: {len(hit)} з {a.n}"
            if a.threshold else "Завершення за лімітом кроків / станом моделі")
    text(f"I = {a.intensity:g} · T = {a.period} · Seed = {a.seed} · {note}", 46, 124, UI_ACCENT_TEXT, width=1320)
    text(geometry_label(a.geometry), 46, 151, UI_ACCENT_TEXT, width=1320)
    text("Статистика до порогу (лише прогони, які його досягли)" if a.threshold else
         "Статистика за всіма завершеними прогонами", 46, 178, UI_MUTED, small=True)
    columns = [46, 475, 685, 895, 1105]
    for x, val in zip(columns, ["Показник", "Середнє", "Мінімум", "Максимум", "σ (ділення на N)"]):
        text(val, x, 205, UI_ACCENT_TEXT, small=True)
    for i, (label, field) in enumerate([("Кроків", "hit" if a.threshold else "ticks"),
                                        ("Випущено хвиль", "waves"), ("Контактів", "contacts")]):
        y = 230 + i * 27
        pygame.draw.line(screen, UI_BORDER, (46, y - 4), (1360, y - 4))
        for x, val in zip(columns, [label] + metrics(rows_for_stats, field)):
            text(val, x, y, small=True)
    final = final_geometry_stats(a.rows)
    text(f"Кінцеві середні (усі {a.n}): загальна суша {final.total:.2f}% від початкової   |   "
         f"берег {final.coast:.2f} ребер   |   нова суша {final.sand:.2f}% від початкової",
         46, 317, UI_ACCENT_TEXT, width=1320)
    text("Результати окремих прогонів", 46, 347, bold=True)
    cols = [46, 130, 295, 455, 660, 815, 985, 1160]
    widths = [75, 155, 150, 195, 145, 160, 165, 205]
    headers = ["№", "Seed хвиль", "Кроків", "Крок до порогу", "Втрата поч., %", "Хвиль", "Контактів", "Завершення"]
    for x, w, val in zip(cols, widths, headers):
        text(val, x, 375, UI_ACCENT_TEXT, small=True, width=w)
    s.series_page = min(s.series_page, series_page_count() - 1)
    start = s.series_page * SERIES_PAGE_SIZE
    for i, row in enumerate(a.rows[start:start + SERIES_PAGE_SIZE]):
        y = 402 + i * 29
        if i % 2 == 0:
            pygame.draw.rect(screen, UI_PANEL_ALT, (39, y - 3, 1331, 27))
        vals = [str(row.number), str(row.seed), fmt(row.ticks),
                fmt(row.hit) if row.hit is not None else "—", f"{row.loss:.3f}",
                fmt(row.waves), fmt(row.contacts), series_stop_label(row, a)]
        for x, w, val in zip(cols, widths, vals):
            text(val, x, y, UI_MUTED if row.hit is None and a.threshold else UI_TEXT, small=True, width=w)
    text(f"Сторінка {s.series_page + 1}/{series_page_count()}", 46, 706, UI_MUTED, small=True)
    if s.series_export_msg:
        text(s.series_export_msg, 220, 706, UI_ACCENT_TEXT, small=True, width=745)


def draw_charts(mx, my):
    screen.fill(UI_BG)
    pygame.draw.rect(screen, UI_HEADER, (0, 0, WIDTH, 64))
    pygame.draw.line(screen, UI_BORDER, (0, 63), (WIDTH, 63))
    draw_chart_buttons(mx, my)
    text("Швидкість", 322, 11, UI_MUTED, small=True, width=108)
    text(f"×{SPEEDS[s.speed]:g}", 322, 31, UI_ACCENT_TEXT, small=True, width=108)
    if s.batch:
        phase = (f"Серія: {s.batch.done}/{s.batch.total} прогонів" if s.batch.parallel else
                 f"Серія: {s.batch.done}/{s.batch.total}, крок {s.sim.tick}")
    elif s.playing:
        phase = f"Моделювання: крок {s.sim.tick}"
    elif s.hit is not None:
        phase = f"{s.hit_why}: крок {s.hit}"
    elif have():
        phase = f"Крок {s.sim.tick} · {'завершено' if s.sim.finished else 'пауза / готово'}"
    else:
        phase = "Ще немає побудованої суші"
    text(phase, 540, 23, UI_WARNING if s.batch or s.hit is not None else UI_MUTED, True, width=570)

    if s.charts_page == "series":
        draw_series_charts()
        # Панель таблиці перекриває нижні кнопки, тому малюємо їх поверх неї.
        for rect, label, _, ok, variant in chart_buttons:
            if variant == "series:control":
                draw_button(rect, label, enabled=ok(), hovered=rect.collidepoint(mx, my))
        return
    if s.charts_page == "relief":
        draw_relief_charts()
        return
    if s.charts_page == "tempo":
        draw_tempo_charts()
        return

    r_area = pygame.Rect(24, 82, 675, 311)
    r_coast = pygame.Rect(712, 82, 675, 311)
    r_rose = pygame.Rect(24, 407, 675, 341)
    r_series = pygame.Rect(712, 407, 675, 341)
    suffix = " · окремий прогін" if s.avg and s.avg.n else ""
    graph_panel(r_area, "Площа суші в часі" + suffix)
    graph_panel(r_coast, "Довжина берегової лінії в часі" + suffix)
    graph_panel(r_rose, "Роза хвиль")
    graph_panel(r_series, f"Серія N={s.avg.n if s.avg else 0} · смуга min–max")

    trace = (s.batch.trace if s.batch and not s.batch.parallel and
             hasattr(s.batch, 'trace') else s.trace)
    if trace is not None:
        t = np.asarray(trace.ticks)
        if len(t):
            graph_lines(r_area, [("Загалом", t, np.asarray(trace.total), GRAPH_AREA[0]),
                                 ("Початкова", t, np.asarray(trace.original), GRAPH_AREA[1]),
                                 ("Новий пісок", t, np.asarray(trace.sand), GRAPH_AREA[2])], "%", y_zero=True)
            graph_lines(r_coast, [("Берегова лінія", t, np.asarray(trace.coast), GRAPH_AREA[0])],
                        "ребра клітинок", y_zero=True)
    else:
        graph_lines(r_area, [], "%", placeholder="Побудуй сушу і запусти симуляцію")
        graph_lines(r_coast, [], "", placeholder="Дані з'являться після запуску")

    if have() and not needs_fill():
        area_label, coast_label = erosion_geometry_labels(s.sim, trace)
        text(area_label, r_area.x + 18, r_area.y + 61, UI_ACCENT_TEXT,
             small=True, width=r_area.w - 36)
        text(coast_label, r_coast.x + 18, r_coast.y + 61, UI_ACCENT_TEXT,
             small=True, width=r_coast.w - 36)

    if s.batch and s.batch.parallel and s.avg and s.avg.n:
        rc, rp = s.avg.rose_counts, s.avg.rose_power
    elif s.batch and not s.batch.parallel or (have() and
             (s.avg is None or isinstance(s.trace, core.TraceRecorder))):
        sim = s.sim
        now = time.perf_counter()
        cached = s.rose_cache
        if (cached is None or cached[0] != id(sim) or sim.tick < cached[1] or
                (sim.tick != cached[1] and now - s.rose_last >= 0.25)):
            rc, rp = core.wave_rose(sim)
            s.rose_cache = (id(sim), sim.tick, rc, rp)
            s.rose_last = now
        else:
            rc, rp = cached[2], cached[3]
    elif s.avg and s.avg.n:
        rc, rp = s.avg.rose_counts, s.avg.rose_power
    else:
        rc, rp = np.zeros(16), np.zeros(16)
    graph_rose(r_rose, rc, rp)

    if s.avg is not None and s.avg.curves:
        key = s.series_metric
        cache_key = (s.avg.uid, s.avg.n, key)
        if s.graph_cache is None or s.graph_cache[0] != cache_key:
            s.graph_cache = (cache_key, series_stat_data(s.avg, key))
        st = s.graph_cache[1]
        unit = "%" if key == "total" else "ребра клітинок"
        graph_lines(r_series, [("Середнє", st.x, st.mean, (112, 205, 247)),
                               ("Медіана", st.x, st.median, (253, 202, 98))],
                    unit, y_zero=(key == "coast"), band=(st.x, st.low, st.high))
        last = np.array([getattr(c, key)[-1] for c in s.avg.curves])
        draw_small(f"Фінал: сер. {last.mean():.1f}, медіана {np.median(last):.1f}, σ {last.std():.1f}",
                   r_series.x + 20, r_series.y + 52, UI_MUTED)
        final = final_geometry_stats(s.avg.rows)
        text(f"Сер. фінал: суша {final.total:.2f}% · берег {final.coast:.2f} ребер · пісок {final.sand:.2f}%",
             r_series.x + 20, r_series.y + 68, UI_ACCENT_TEXT, small=True, width=r_series.w - 40)
    else:
        graph_lines(r_series, [], "%", placeholder="Запусти серію, щоб отримати середню та медіану")



# ----------------------- Повноекранне компонування -----------------------
# Логічний макет (SLOT_W + WIDTH)×HEIGHT завжди однаковий. На екрані
# масштабується ОДНАКОВО за X і Y, тому карта залишається квадратною,
# а відносні координати керування не зсуваються навіть при зміні розміру вікна.


TITLE_BAR_H = 38


def viewport_for(display_size):
    """Над макетом завжди є верхня панель із вкладками."""
    w, h = display_size
    top = TITLE_BAR_H
    area_h = max(1, h - top)
    ratio = min(w / TOTAL_WIDTH, area_h / HEIGHT)
    vw = max(1, min(w, round(TOTAL_WIDTH * ratio)))
    vh = max(1, min(area_h, round(HEIGHT * ratio)))
    return pygame.Rect((w - vw) // 2, top + (area_h - vh) // 2, vw, vh)


def window_control_rects(display_size):
    w, _ = display_size
    return pygame.Rect(w - 98, 0, 48, TITLE_BAR_H), pygame.Rect(w - 50, 0, 50, TITLE_BAR_H)


def window_control_at(pos, display_size):
    toggle, close = window_control_rects(display_size)
    return "toggle" if toggle.collidepoint(pos) else "close" if close.collidepoint(pos) else None


def nav_tab_rects(face):
    """Вкладки верхньої панелі в екранних пікселях: [(rect, підпис, екран)]."""
    rects, x = [], 10
    for label, view in NAV_TABS:
        w = face.size(label)[0] + 32
        rects.append((pygame.Rect(x, 4, w, TITLE_BAR_H - 8), label, view))
        x += w + 6
    return rects


def nav_tab_at(pos, face):
    return next((view for rect, _, view in nav_tab_rects(face) if rect.collidepoint(pos)), None)


def draw_top_bar(display, face):
    w, _ = display.get_size()
    pygame.draw.rect(display, UI_HEADER, (0, 0, w, TITLE_BAR_H))
    pygame.draw.line(display, UI_BORDER, (0, TITLE_BAR_H - 1), (w, TITLE_BAR_H - 1))
    mouse = pygame.mouse.get_pos()
    for rect, label, view in nav_tab_rects(face):
        selected = s.view == view
        fill = UI_PANEL_ALT if selected else UI_BUTTON_HOVER if rect.collidepoint(mouse) else UI_BUTTON
        pygame.draw.rect(display, fill, rect)
        pygame.draw.rect(display, UI_ACCENT if selected else UI_BORDER, rect, 1)
        if selected:
            pygame.draw.rect(display, UI_ACCENT, (rect.x, rect.bottom - 3, rect.w, 3))
        caption = face.render(label, True, UI_TEXT)
        display.blit(caption, caption.get_rect(center=rect.center))


def draw_window_controls(display, fullscreen, face):
    title = face.render('Моделювання ерозії берегової лінії', True, UI_MUTED)
    display.blit(title, (nav_tab_rects(face)[-1][0].right + 20, (TITLE_BAR_H - title.get_height()) // 2))
    toggle, close = window_control_rects(display.get_size())
    pygame.draw.rect(display, UI_BUTTON, toggle)
    pygame.draw.rect(display, (91, 48, 57), close)
    pygame.draw.line(display, UI_BORDER, toggle.topleft, (toggle.left, toggle.bottom), 1)
    # Стандартні зрозумілі піктограми: згорнути / розгорнути та закрити.
    cx, cy = toggle.center
    if fullscreen:
        pygame.draw.rect(display, UI_TEXT, (cx - 6, cy - 3, 10, 8), 1)
        pygame.draw.line(display, UI_TEXT, (cx - 3, cy - 6), (cx + 7, cy - 6), 1)
        pygame.draw.line(display, UI_TEXT, (cx + 7, cy - 6), (cx + 7, cy + 2), 1)
    else:
        pygame.draw.rect(display, UI_TEXT, (cx - 6, cy - 5, 12, 10), 1)
    cx, cy = close.center
    pygame.draw.line(display, UI_TEXT, (cx - 5, cy - 5), (cx + 5, cy + 5), 2)
    pygame.draw.line(display, UI_TEXT, (cx + 5, cy - 5), (cx - 5, cy + 5), 2)


def mouse_to_layout(pos, viewport):
    """Екранні координати миші -> логічні; поза полем повертає None."""
    if not viewport.collidepoint(pos):
        return None
    x = min(TOTAL_WIDTH-1, int((pos[0]-viewport.x) * TOTAL_WIDTH / viewport.w))
    y = min(HEIGHT-1, int((pos[1]-viewport.y) * HEIGHT / viewport.h))
    return x, y


def new_display(fullscreen, desktop_size):
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    dw, dh = desktop_size
    # У віконному режимі залишаємо поля для рамки ОС.
    w = min(dw-80, TOTAL_WIDTH)
    h = min(dh-110, HEIGHT + TITLE_BAR_H)
    return pygame.display.set_mode((max(900, w), max(580, h)), pygame.RESIZABLE)


def present_frame(display, frame, viewport, fullscreen, small_face):
    """Показує єдине полотно на весь екран без спотворення пропорцій."""
    dw, dh = display.get_size()
    display.fill(UI_HEADER)
    if viewport.top > TITLE_BAR_H:
        pygame.draw.line(display, UI_ACCENT, (0, viewport.top-1), (dw, viewport.top-1), 1)
    if viewport.bottom < dh:
        pygame.draw.line(display, UI_BORDER, (0, viewport.bottom), (dw, viewport.bottom), 1)
    view = frame if frame.get_size() == viewport.size else pygame.transform.smoothscale(frame, viewport.size)
    display.blit(view, viewport.topleft)
    box, start = s.popup or (None, len(TEXT_DRAW))
    draw_native_text(display, viewport, TEXT_DRAW[:start])
    if box is not None:
        # Спливне вікно перекриває написи під ним, тому кладемо його ще раз.
        sx, sy = viewport.w / TOTAL_WIDTH, viewport.h / HEIGHT
        x, y = round(box.x * sx), round(box.y * sy)
        area = pygame.Rect(x, y, round(box.right * sx) - x, round(box.bottom * sy) - y)
        display.blit(view, (viewport.x + x, viewport.y + y), area)
        draw_native_text(display, viewport, TEXT_DRAW[start:])
    draw_top_bar(display, small_face)
    # У вікні Windows уже малює стандартні кнопки згорнути/розгорнути/закрити.
    # Наші кнопки потрібні лише в справжньому повноекранному режимі.
    if fullscreen:
        draw_window_controls(display, fullscreen, small_face)
    pygame.display.flip()


def main():
    global screen, font, font_small, font_title, font_section, clock, scaled, overlay, FONT_FAMILY
    pygame.init()
    desktop = pygame.display.Info()
    desktop_size = (max(900, desktop.current_w), max(700, desktop.current_h))
    fullscreen = True
    display = new_display(fullscreen, desktop_size)
    viewport = viewport_for(display.get_size())
    frame = pygame.Surface((TOTAL_WIDTH, HEIGHT)).convert()
    screen = pygame.Surface((WIDTH, HEIGHT)).convert()
    pygame.display.set_caption('Моделювання ерозії берегової лінії')
    ui_family = 'segoeui' if pygame.font.match_font('segoeui') else 'dejavusans'
    FONT_FAMILY = ui_family
    font = pygame.font.SysFont(ui_family, 17)
    font_small = pygame.font.SysFont(ui_family, 15)
    font_title = pygame.font.SysFont(ui_family, 20, bold=True)
    font_section = pygame.font.SysFont(ui_family, 17, bold=True)
    clock = pygame.time.Clock()
    scaled = pygame.Surface((FIELD, FIELD))
    overlay = pygame.Surface((FIELD, FIELD), pygame.SRCALPHA)
    clear(s.size_i)
    read_slots()

    running = True
    last_loop = time.perf_counter()
    last_render = -float('inf')
    was_active = False
    while running:
        now = time.perf_counter()
        elapsed = min(0.10, max(0.0, now - last_loop))
        last_loop = now
        events = pygame.event.get()
        force_render = any(e.type != pygame.MOUSEMOTION for e in events)
        for e in events:
            if e.type == pygame.QUIT:
                running = False
                continue
            if fullscreen and e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                control = window_control_at(e.pos, display.get_size())
                if control == "close":
                    running = False
                    break
                if control == "toggle":
                    fullscreen = not fullscreen
                    display = new_display(fullscreen, desktop_size)
                    viewport = viewport_for(display.get_size())
                    s.legend_drag = None
                    s.pen, s.prev = None, None
                    continue
            if (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
                    and s.dialog is None and s.legend_drag is None):
                view = nav_tab_at(e.pos, font_small)
                if view is not None:
                    s.slot_menu = None
                    commit_mark()
                    if s.view != view:
                        set_view(view)
                    continue
            if e.type == pygame.VIDEORESIZE and not fullscreen:
                display = pygame.display.set_mode(e.size, pygame.RESIZABLE)
                viewport = viewport_for(display.get_size())
                s.legend_drag = None
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_F11:
                fullscreen = not fullscreen
                display = new_display(fullscreen, desktop_size)
                viewport = viewport_for(display.get_size())
                s.legend_drag = None
                s.pen, s.prev = None, None
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE and s.slot_menu is not None:
                s.slot_menu = None
                continue
            if (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE
                    and fullscreen and s.dialog is None and s.focus is None
                    and s.mark_input is None):
                fullscreen = False
                display = new_display(fullscreen, desktop_size)
                viewport = viewport_for(display.get_size())
                s.legend_drag = None
                s.pen, s.prev = None, None
                continue
            if e.type == pygame.WINDOWFOCUSLOST:
                s.legend_drag = None
            if s.legend_drag is not None:
                if s.view != "model" or not map_visible() or s.dialog is not None:
                    s.legend_drag = None
                elif e.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
                    if e.type == pygame.MOUSEMOTION or e.button == 1:
                        px = max(viewport.left, min(e.pos[0], viewport.right - 1))
                        py = max(viewport.top, min(e.pos[1], viewport.bottom - 1))
                        loc = mouse_to_layout((px, py), viewport)
                        drag_legend((loc[0] - SLOT_W, loc[1]))
                        if e.type == pygame.MOUSEBUTTONUP:
                            s.legend_drag = None
                        force_render = True
                        continue
                elif e.type == pygame.MOUSEBUTTONDOWN:
                    continue
            # Діалог / звичайні кнопки / малювання використовують координати
            # одного й того самого логічного полотна.
            if e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                logical_pos = mouse_to_layout(e.pos, viewport)
                if logical_pos is None:
                    if e.type == pygame.MOUSEBUTTONUP:
                        s.pen, s.prev = None, None
                    continue
                e = pygame.event.Event(e.type, {**e.dict, 'pos': logical_pos})
            if s.dialog is not None:
                handle_dialog_event(e)
                continue
            if e.type == pygame.KEYDOWN and s.mark_input is not None:
                mark_key(e)
                continue
            if e.type == pygame.KEYDOWN and s.focus:
                type_key(e)
                continue
            if e.type == pygame.MOUSEBUTTONDOWN:
                if handle_sidebar_event(e):
                    continue
                pos = (e.pos[0] - SLOT_W, e.pos[1])
                on_legend = (s.view == "model" and map_visible() and s.legend_rect is not None
                             and s.legend_rect.collidepoint(pos))
                if not on_legend and mark_click(e, pos):
                    continue
                commit_mark()
                if e.button == 1:
                    if (s.view == "model" and map_visible() and s.legend_rect is not None
                            and s.legend_rect.collidepoint(pos)):
                        commit_edit()
                        s.legend_drag = (pos[0] - s.legend_rect.x, pos[1] - s.legend_rect.y)
                        s.pen, s.prev = None, None
                        continue
                    if s.view == 'charts':
                        pressed = next((b for b in chart_buttons
                                        if chart_button_visible(b[0]) and b[0].collidepoint(pos)), None)
                        if pressed is not None and pressed[3]():
                            pressed[2]()
                    else:
                        if TERRAIN_SLIDER.collidepoint(pos) and can_edit():
                            commit_edit()
                            s.slider_drag = True
                            change_ruggedness_at(pos[0])
                            continue
                        box = next((name for name, rect in BOXES if rect.collidepoint(pos)), None)
                        if box and field_ok(box):
                            begin_edit(box)
                        else:
                            commit_edit()
                            pressed = next((b for b in buttons if b[0].collidepoint(pos)), None)
                            if pressed is None:
                                start_pen('draw', pos)
                            elif pressed[3]():
                                pressed[2]()
                elif e.button == 3 and s.view == 'model':
                    right_click(pos)
            elif e.type == pygame.MOUSEMOTION and s.slider_drag:
                loc = mouse_to_layout(e.pos, viewport)
                if loc is not None:
                    change_ruggedness_at(loc[0] - SLOT_W)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and s.slider_drag:
                # MOUSEBUTTONUP уже переведено в логічні координати вище.
                # Повторний mouse_to_layout() змінював позицію після відпускання
                # (особливо при масштабі вікна < 100%) і повзунок «стрибав».
                change_ruggedness_at(e.pos[0] - SLOT_W)
                finish_ruggedness_drag()
                continue
            elif e.type == pygame.MOUSEBUTTONUP and e.button in (1, 3) and s.view == 'model':
                pos = (e.pos[0] - SLOT_W, e.pos[1])
                end_pen(pos)

        if not running:
            break
        if s.avg and s.sim and cond_key() != s.avg.key:
            drop_avg()
        if s.batch and s.sim:
            advance_pool() if s.batch.parallel else advance_batch()
        elif s.playing and s.sim:
            if not isinstance(s.trace, core.TraceRecorder):
                s.trace = core.TraceRecorder(s.sim)
            # Множник швидкості не залежить від частоти малювання.
            # За нестачі продуктивності не накопичуємо нескінченний борг кроків.
            s.acc += elapsed * NOMINAL_STEPS_PER_SECOND * SPEEDS[s.speed]
            wanted = int(s.acc)
            s.acc -= wanted
            deadline = time.perf_counter() + SIM_FRAME_BUDGET
            done = 0
            while done < wanted and s.sim.step_forward():
                done += 1
                s.trace.record(s.sim)
                sample_comparison()
                why = stop_reason()
                if why:
                    s.hit, s.hit_why, s.playing = s.sim.tick, why, False
                    break
                if time.perf_counter() >= deadline:
                    break
            s.dirty |= done > 0
            if s.sim.finished:
                s.playing = False

        physical_mouse = mouse_to_layout(pygame.mouse.get_pos(), viewport)
        if physical_mouse is None:
            physical_mouse = (-10000, -10000)
        mx, my = physical_mouse[0] - SLOT_W, physical_mouse[1]
        locked = started() or busy()

        if s.view == "model" and s.pen in ("draw", "erase") and not locked and s.dialog is None:
            gx, gy = mx // s.cell, my // s.cell
            if 0 <= gx < s.n and 0 <= gy < s.n:
                paint(s.prev or (gx, gy), (gx, gy), s.pen == "erase")
                s.prev, s.dirty = (gx, gy), True
            else:
                s.prev = None

        active = bool(s.playing or s.batch)
        now = time.perf_counter()
        interval = (CHART_REFRESH if s.view == "charts" else MAP_REFRESH) if active else IDLE_REFRESH
        force_render |= active != was_active
        was_active = active
        if not force_render and now - last_render < interval:
            # Паралельну серію не опитуємо безперервно; інші швидкі
            # прогони використовують час між кадрами для обчислень.
            if not active or (s.batch and s.batch.parallel) or (s.playing and SPEEDS[s.speed] <= 4):
                clock.tick(60)
            elif not s.batch and (not s.playing or wanted == 0):
                pygame.time.wait(1)
            continue
        last_render = now
        if isinstance(s.trace, core.TraceRecorder) and s.sim:
            s.trace.record(s.sim, force=True)
        if s.batch and not s.batch.parallel and hasattr(s.batch, 'trace'):
            s.batch.trace.record(s.sim, force=True)
        # На паузі/фіналі не показуємо застарілий кадр серії чи рози.
        if not active:
            s.dirty = s.dirty or force_render
            s.rose_last = -float('inf')
        TEXT_DRAW.clear()
        s.legend_rect = None
        if s.view == "charts":
            draw_charts(mx, my)
        else:
            screen.fill(UI_BG)
            if s.dirty:
                rgb = colorize(s.grid.T, s.hard.T, None if s.terrain is None else s.terrain.transpose(1, 0, 2))
                if started():
                    erosion_view(rgb, s.relief, s.sim)
                if map_visible():
                    vulnerability_view(rgb, s.relief, s.sim, s.vmap, s.avg)
                pygame.surfarray.blit_array(s.surf, rgb)
                pygame.transform.scale(s.surf, (FIELD, FIELD), scaled)
                s.dirty = False
            screen.blit(scaled, (0, 0))

            if s.arrows or s.pen == "arrow":
                overlay.fill((0, 0, 0, 0))
                moving = update_particles() if s.sim and s.arrows else None
                if moving is not None:
                    for (x, y), (vx, vy) in zip(*moving):
                        pygame.draw.line(overlay, (205, 235, 255, 150), to_px(x, y),
                                         to_px(x - vx * PART_TAIL, y - vy * PART_TAIL), 2)
                for a in s.arrows:
                    draw_arrow(a, (255, 215, 90, 170))
                if s.pen == "arrow":
                    gx, gy = cell_at((mx, my))
                    draw_arrow((*s.arrow_a, gx, gy), (255, 255, 255, 110))
                screen.blit(overlay, (0, 0))

            if started() and not s.sim.finished and not waves_off():
                for pts in front_lines():
                    pygame.draw.lines(screen, (190, 235, 255), False, pts, 3)
            draw_marks()
            if map_visible():
                draw_legend(s.vmap)

            pygame.draw.rect(screen, UI_PANEL, (FIELD, 0, PA, HEIGHT))
            pygame.draw.rect(screen, UI_PANEL, (FIELD + PA, 0, 2 * PB, HEIGHT))
            # Панелі параметрів мають вищий заголовок, щоб другий рядок
            # не торкався роздільника і заголовка секції «ХВИЛІ» / «БЕРЕГ».
            pygame.draw.rect(screen, UI_HEADER, (FIELD, 0, PA, 62))
            pygame.draw.rect(screen, UI_HEADER, (FIELD + PA, 0, 2 * PB, 60))
            for x in (FIELD, FIELD + PA, FIELD + PA + PB):
                pygame.draw.line(screen, UI_BORDER, (x, 0), (x, HEIGHT), 1)
            pygame.draw.line(screen, UI_BORDER, (FIELD, 61), (FIELD + PA, 61), 1)
            pygame.draw.line(screen, UI_BORDER, (FIELD + PA, 60), (WIDTH, 60), 1)

            for rect, label, _, ok, variant in buttons:
                draw_button(rect, label, enabled=ok(), hovered=rect.collidepoint(mx, my), variant=variant)

            draw_title("Керування", XA, 7, FW)
            text(f"Сітка: {s.n}×{s.n} · {s.cell} px/кл.", XA, 37, UI_MUTED, small=True, width=FW)
            text("Seed:", XA, 248)
            text(f"Швидкість: ×{SPEEDS[s.speed]:g}", XA, 420)
            text("Кроків:", XA, 476, small=True)
            text("Серія:", XA + 76, 476, small=True)
            text("Втр. поч.%", XA + 132, 476, small=True)
            text("Розмито <", XA, 652, small=True)
            if s.reference is not None:
                text(f"Еталон A: {'серія' if s.reference.kind == 'series' else 'крок ' + str(s.reference.tick)}",
                     XA, 746, small=True)
            draw_input(PCUT_BOX, f"{s.pcut}%", disabled=not coast_on())
            for name, box in BOXES:
                active = s.focus == name
                value = s.edit if active else ("—" if name in ("runs", "steps") and not getattr(s, name) else str(getattr(s, name)))
                cursor = "|" if active and not s.fresh and (pygame.time.get_ticks() // 500) % 2 else ""
                draw_input(box, value + cursor, active=active, disabled=not field_ok(name))

            for x, title, caption in PANEL_HEADS:
                draw_title(title, x, 6, CW)
                text(caption, x, 32, UI_MUTED, small=True, width=CW)
            for name, x, y in HEADERS:
                draw_section(name, x, y, CW)
            for label, x, y in ROWS:
                draw_parameter_label(label(), x, y, CW)
            draw_ruggedness_slider()
            tip = next((t for r, t in TIPS if r.collidepoint(mx, my)), "")
            if not tip and s.marks_edit:
                tip = MARK_HINT

            # ---- статус під картою — також у графітовій палітрі
            pygame.draw.rect(screen, UI_PANEL, (0, FIELD, FIELD, HEIGHT - FIELD))
            pygame.draw.line(screen, UI_BORDER, (0, FIELD), (FIELD, FIELD), 1)
            if not have():
                status = "Спершу заповніть сушу"
            elif sea_needs_fill():
                status = "Море змінено — заповніть сушу повторно"
            elif coast_needs_fill():
                status = "Берег змінено — заповніть сушу повторно"
            elif s.sim.finished:
                if s.sim.land_left <= 0:
                    status = "Суша зруйнована"
                elif not s.sim.waves_on and (not s.sim.arrows or s.sim.stalled):
                    status = "Течія більше не розмиває берег"
                elif s.sim.tick >= MAX_TICKS:
                    status = "Досягнуто максимального числа кроків"
                else:
                    status = "Симуляцію завершено"
            elif s.hit is not None:
                status = f"{s.hit_why}: крок {s.hit}"
            elif s.batch:
                status = "Виконується серія"
            elif s.playing:
                status = "Хвиля рухається"
            elif s.sim.tick > 0:
                status = "Пауза"
            else:
                status = "Готово до старту"
            status_color = (UI_WARNING if needs_fill() or s.hit is not None else
                            UI_SUCCESS if s.playing or s.batch else UI_MUTED)
            text(status, 20, FIELD + 8, status_color, True, width=300)
            if have() and not needs_fill():
                sim = s.sim
                area = sim.land_area_stats()
                base = max(1, area["initial"])
                initial = initial_geometry_stats(sim)
                if sim.waves_on:
                    text(f"Хвиль випущено: {sim.waves_launched()}", 20, FIELD + 28, small=True, width=300)
                else:
                    text("Хвилі вимкнені (тільки течія)", 20, FIELD + 28, small=True, width=300)
                text(f"Поч. суша: {geometry_number(initial.area)} кл. · {initial.percent:.1f}% карти",
                     20, FIELD + 46, UI_ACCENT_TEXT, True, width=300)
                text(f"Суша: {geometry_number(area['total'])} кл. ({100 * area['total'] / base:.1f}% поч.)",
                     20, FIELD + 64, small=True, width=300)
                text(f"Збережено початкової: {100 * area['remaining_original'] / base:.1f}%",
                     20, FIELD + 82, small=True, width=300)
                text(f"Нова піщана суша: {100 * area['new_sand'] / base:.1f}%",
                     20, FIELD + 100, small=True, width=300)
                text(f"Берег: {geometry_number(initial.coast)} → {geometry_number(sim.cached_coastline())} ребер",
                     20, FIELD + 118, UI_ACCENT_TEXT, True, width=300)
                text(f"Крок: {geometry_number(sim.tick)}", 330, FIELD + 8, small=True, width=250)
                if s.built is not None:
                    same_seed = s.built == s.seed
                    text(f"Seed карти: {s.built}" if same_seed else "Seed змінено — заповніть",
                         330, FIELD + 28, UI_MUTED if same_seed else UI_WARNING, True, width=250)
            for i, hint in enumerate(hints):
                text(hint, 330, FIELD + 46 + i * 17, UI_MUTED, True, width=250)
            message, message_color = "", UI_MUTED
            if s.batch:
                b = s.batch
                if b.parallel:
                    message = f"Серія: {b.done}/{b.total}, у роботі {len(b.inflight)}"
                else:
                    message = f"Серія: прогін {min(b.done + 1, b.total)}/{b.total}"
                message_color = UI_WARNING
            elif s.msg:
                message, message_color = s.msg, UI_ERROR
            elif s.avg and s.avg.n:
                message = f"Серія: завершено {s.avg.n} прогонів"
            elif locked:
                message, message_color = "Редагування: лише після скидання", UI_ERROR
            if message:
                text(message, 330, FIELD + 118, message_color, True, width=250)
            if tip:
                text(tip, 20, FIELD + 136, UI_MUTED, True, width=560)
            elif started():
                sed = s.sim.sediment_totals()
                text(f"Наноси: у воді {sed['suspended']:.1f}, на дні {sed['deposited']:.1f}, "
                     f"винесено {sed['exported']:.1f}", 20, FIELD + 136, small=True, width=560)
            if s.relief_summary is not None:
                stat = s.relief_summary
                text(f"Рельєф: сер. {stat['average_height']:.0f} м, "
                     f"макс. {stat['max_height']:.0f} м, "
                     f"схил {stat['average_slope']:.0f} м/кл.",
                     20, FIELD + 154, UI_ACCENT_TEXT, True, width=550)

        frame.fill(UI_BG)
        frame.blit(screen, (SLOT_W, 0))
        draw_sidebar(frame, physical_mouse)
        draw_slot_dialog(frame)
        present_frame(display, frame, viewport, fullscreen, font_small)
        if not active or (s.batch and s.batch.parallel) or (s.playing and SPEEDS[s.speed] <= 4):
            clock.tick(60)
        else:
            clock.tick(0)

    kill_pool()
    pygame.quit()


if __name__ == "__main__":
    main()