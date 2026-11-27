"""Módulo auxiliar: NO se ejecuta directamente; lo importan los scripts 1 a 6.
Se localiza el programa en la carpeta padre de evidencias/ (sys.path).
Localiza el programa, carga el grafo, mide tiempos/memoria y dibuja los resultados
en una ventana de Matplotlib (con zoom, desplazamiento y botón para guardar)."""
import os, sys, math, time, gc, random, statistics, tracemalloc
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)                       # carpeta del proyecto (donde está Order_picking_almacen.py)
sys.path.insert(0, RAIZ); os.chdir(RAIZ)
import Order_picking_almacen as P   # no abre la ventana del programa: main() solo corre como script
# Los CSV están en datasets/, una carpeta al lado de evidencias/
P.RUTA_NODOS = os.path.join(os.path.dirname(AQUI), 'datasets', 'dataset_nodos.csv')
P.RUTA_ARISTAS = os.path.join(os.path.dirname(AQUI), 'datasets', 'dataset_aristas.csv')
import numpy as np, networkx as nx
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

GUARDAR_PNG = bool(os.environ.get('VERIF_PNG'))   # VERIF_PNG=1 → guarda .png en vez de abrir ventana
if GUARDAR_PNG:
    plt.switch_backend('Agg')

EXA, HEU, GRIS, TXT = '#c2410c', '#0369a1', '#94a3b8', '#1e293b'
VERDE, ROJO = '#15803d', '#b91c1c'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#94a3b8',
                     'axes.grid': True, 'grid.color': '#eef2f7', 'font.size': 9, 'axes.axisbelow': True})

# ---------------- datos y medición ----------------
def cargar():
    print('Cargando grafo...', flush=True)
    G, ini = P.cargar_grafo_validado()
    prods = P.productos_disponibles(G)
    P.matriz_distancias(G, [ini] + prods[:3], umbral=0)   # calentamiento (importa SciPy)
    return G, ini, prods

def pedido(prods, m, semilla):
    random.seed(semilla)
    return random.sample(prods, m)

def mediana_tiempo(fn, reps=5):
    ts = []
    for _ in range(reps):
        gc.collect(); t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

def pico_memoria(fn):
    gc.collect(); tracemalloc.start(); fn()
    pico = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return pico

def avance(texto):
    print('  ' + texto, flush=True)

# ---------------- presentación ----------------
def ventana(titulo, subtitulo, n_graficos=1, alto_tabla=0.42, alto=8.2):
    """Figura con 1–2 gráficos arriba y una tabla abajo. Devuelve (fig, [ejes], eje_tabla)."""
    fig = plt.figure(figsize=(13, alto))
    try:
        fig.canvas.manager.set_window_title(titulo)
    except Exception:
        pass
    gs = GridSpec(2, n_graficos, figure=fig, height_ratios=[1 - alto_tabla, alto_tabla],
                  left=0.06, right=0.98, top=0.80, bottom=0.03, hspace=0.30, wspace=0.22)
    ejes = [fig.add_subplot(gs[0, i]) for i in range(n_graficos)]
    ax_t = fig.add_subplot(gs[1, :]); ax_t.axis('off')
    fig.text(0.06, 0.955, titulo, fontsize=15, fontweight='bold', color=TXT)
    fig.text(0.06, 0.918, subtitulo, fontsize=9.5, color='#475569')
    return fig, ejes, ax_t

def tabla(ax, cab, filas, color_fila=None, anchos=None, fuente=9):
    """Tabla con encabezado sombreado. color_fila(i) → color de fondo de la fila i (o None)."""
    t = ax.table(cellText=[[str(x) for x in f] for f in filas], colLabels=cab, bbox=[0, 0, 1, 1],
                 cellLoc='center', colWidths=anchos)
    t.auto_set_font_size(False); t.set_fontsize(fuente)
    for (r, c), celda in t.get_celld().items():
        celda.set_edgecolor('#cbd5e1')
        if r == 0:
            celda.set_facecolor('#e3eaf3'); celda.set_text_props(fontweight='bold', color=TXT)
        elif color_fila and color_fila(r - 1):
            celda.set_facecolor(color_fila(r - 1))
    return t

def veredicto(fig, texto, ok=True):
    color = VERDE if ok else ROJO
    fig.text(0.06, 0.865, ('✔ ' if ok else '✘ ') + texto, ha='left', va='center', fontsize=11.5,
             fontweight='bold', color=color,
             bbox=dict(boxstyle='round,pad=0.5', fc='#f0fdf4' if ok else '#fef2f2', ec=color, lw=1))

def mostrar(fig, nombre):
    if GUARDAR_PNG:
        fig.savefig(os.path.join(AQUI, nombre + '.png'), dpi=110); print('Guardado', nombre + '.png')
    else:
        print('Mostrando resultados en una ventana (cierre la ventana para terminar).', flush=True)
        plt.show()
