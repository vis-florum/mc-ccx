# variant_defs.py
from pathlib import Path

INP_DIR = Path("inp")
INP_REF_DIR = Path("inp-ref")
OUT_DIR = Path("out")
LOG_DIR = Path("logs")

TEMPLATE_INP = Path("prototype.inp")
MESH_INP = Path("clt.inp")

OUT_CSV_CHECK = OUT_DIR / "check_variants.csv"         # produced by check_variants.py
OUT_REF_CSV_CHECK = OUT_DIR / "check_ref.csv"   # produced by check_ref.py
OUT_DIR_PLOTS = OUT_DIR / "plots"
OUT_DIR_TABLES = OUT_DIR / "tables"

LOG_JSON     = LOG_DIR / "shift_log.json"
LOG_CSV      = LOG_DIR / "shift_log.csv"

# Geometry for centers (five top blocks of equal width, origin at left-bottom)
BOARD_WIDTH  = 0.150   # width of one top block
BOARD_HEIGHT = 0.030   # height of one top block

# Allowed random window around each nominal center
X_RANGE = 0.150  # total width of window in x
Y_RANGE = 0.030  # total height of window in y

VAR_PATTERN = "var_*.inp"
LAM_COUNT = 5
# Result node set names -> short tags used in columns
SET_HEADERS = {"P_TOP_LEFT": "tl", "P_TOP_RIGHT": "tr", "P_RIGHT_INTERFACE": "ri"}
NODE_TRANSLATE = {"tl": "c", "tr": "a", "ri": "b"}

# --- Nominal positions (mm) for lamella centers ---
# One top block width = 150 mm, centers at 75, 225, 375, 525, 675 mm
X_CENTERS_NOM = {k: BOARD_WIDTH/2 + (k - 1) * BOARD_WIDTH for k in range(1, LAM_COUNT + 1)}
Y_CENTERS_NOM = {k: BOARD_HEIGHT for k in range(1, LAM_COUNT + 1)} 

# --- Plot styling and controls ---
SEABORN_CONTEXT = "talk"        # "paper" | "talk" | "poster"
SEABORN_STYLE = "whitegrid"
BINS = 35                       # global histogram bin count

# scatter + font params
SCATTER_MARKER = "+"
SCATTER_SIZE   = 10
SCATTER_ALPHA  = 0.30
LINE_WIDTH     = 1.4
LINE_COLOR     = "red"

# font sizing (smaller to avoid tick overlap)
FONT_SIZE_BASE   = 10
TITLE_SIZE       = 10
AXIS_LABEL_SIZE  = 9
TICK_LABEL_SIZE  = 8

# LaTeX-like math text (no full TeX dependency)
USE_USETEX = False  # set True only if LaTeX is installed
MATH_TEXT  = "dejavusans"  # 'dejavusans' gives clean minus signs

# --- variant_defs.py (append) ---
KDE_LEVELS    = [0.2, 0.4, 0.6, 0.8]  # probability density contours (relative)
KDE_COLOR     = "black"
KDE_FILL_ALPHA= 0.10

MEAN_COLOR    = "tab:blue"
MODE_COLOR    = "tab:orange"
STAT_LW       = 1.2
ANNO_FONTSIZE = 8

# --- Pith position scatter styling ---
POS_MARKER = "+"
POS_SIZE   = 10
POS_ALPHA  = 0.40
POS_EQUAL_ASPECT = True
NOM_CROSS_COLOR = "tab:red"
NOM_CROSS_LW    = 0.8

# Styles for references
REF_STYLES = {
    "RinX": {"label": r"$R \parallel x$",
             "color": "tab:red",
             "marker": "D",
             "ls": "-."},
    "TinX": {"label": r"$T \parallel x$", 
             "color": "tab:green",
             "marker": "s",
             "ls": "--"},
}

# --- variant_defs.py (add) ---
CLOSEST_2D_CSV = OUT_DIR_TABLES / "closest_to_2D_mean_mode.csv"  # produced by closest_points_to_centers()
HIGHLIGHT_SIZE = 20
HIGHLIGHT_LW   = 1.5
HIGHLIGHT_DELTA = 0.4


def build_header(oris=True):
    """Header for check_variants.csv"""
    header = ["variant_id", "file"]
    if oris:
        for k in range(1, LAM_COUNT + 1):
            header += [f"x_lam{k}", f"y_lam{k}"]
    # shrinkage outputs per result set
    for tag in SET_HEADERS.values():
        header += [f"ux_{tag}", f"uy_{tag}", f"shx_{tag}", f"shy_{tag}"]
    return header
