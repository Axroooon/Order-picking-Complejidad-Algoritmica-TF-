import gc
import math
import os
import queue
import random
import statistics
import sys
import threading
import time
import tracemalloc

import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, ttk

import networkx as nx
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use('TkAgg')
# Valores de fábrica de Matplotlib (DejaVu Sans, 100 dpi), como el script original
matplotlib.rcParams['font.family'] = ['sans-serif']
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans'] + [
    f for f in matplotlib.rcParams['font.sans-serif'] if f != 'DejaVu Sans']
matplotlib.rcParams['font.monospace'] = ['DejaVu Sans Mono'] + [
    f for f in matplotlib.rcParams['font.monospace'] if f != 'DejaVu Sans Mono']
matplotlib.rcParams['figure.dpi'] = 100

import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402


# ============================================================
# CONFIGURACIÓN
# ============================================================

UMBRAL = 16 

# Los CSV están en la carpeta datasets/, al lado de este archivo
CARPETA_DATASETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets')
RUTA_NODOS = os.path.join(CARPETA_DATASETS, 'dataset_nodos.csv')
RUTA_ARISTAS = os.path.join(CARPETA_DATASETS, 'dataset_aristas.csv')

CATEGORIAS_NO_PRODUCTO = {'INICIO', 'PASILLO', 'SALIDA'}

LIMITE_SUBGRAFO = 60           
MAX_TRAMOS_ETIQUETADOS = 120    
MAX_INDICES_PANORAMICOS = 150  


LIMITE_HELD_KARP_BENCHMARK = 20 #<---- A cambiar si tienes buena PC cn mucha memoria RAM

REPETICIONES_BENCHMARK = 5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))



#Pre carga del grafo
def cargar_grafo(ruta_nodos=RUTA_NODOS, ruta_aristas=RUTA_ARISTAS):
    df_nodos = pd.read_csv(ruta_nodos, dtype=str, keep_default_na=False)
    df_aristas = pd.read_csv(ruta_aristas, dtype=str, keep_default_na=False)

    G = nx.Graph()

    for _, row in df_nodos.iterrows():
        G.add_node(
            row['codigo'].strip(),
            pos=(float(row['x']), float(row['y'])),
            categoria=row['categoria'].strip(),
            nombre=row['nombre'].strip(),
        )

    for _, row in df_aristas.iterrows():
        G.add_edge(
            row['Nodo1'].strip(),
            row['Nodo2'].strip(),
            weight=float(row['peso'])
        )

    inicio = next(
        n for n, d in G.nodes(data=True)
        if d['categoria'].upper() == 'INICIO'
    )

    return G, inicio


class ErrorDataset(Exception):
    pass


def resolver_ruta(ruta):
    if os.path.exists(ruta):
        return ruta
    alternativa = os.path.join(BASE_DIR, ruta)
    if os.path.exists(alternativa):
        return alternativa
    raise ErrorDataset(f'No se encontró «{ruta}». Colóquelo en la carpeta {BASE_DIR}.')


def cargar_grafo_validado():
    rn, ra = resolver_ruta(RUTA_NODOS), resolver_ruta(RUTA_ARISTAS)
    for ruta, cols in ((rn, ('codigo', 'nombre', 'categoria', 'x', 'y')),
                       (ra, ('Nodo1', 'Nodo2', 'peso'))):
        try:
            df = pd.read_csv(ruta, dtype=str, keep_default_na=False)
        except Exception as e:
            raise ErrorDataset(f'No se pudo leer «{os.path.basename(ruta)}»: {e}') from e
        faltan = [c for c in cols if c not in df.columns]
        if faltan:
            raise ErrorDataset(f'En «{os.path.basename(ruta)}» faltan las columnas: {", ".join(faltan)}.')
    try:
        G, inicio = cargar_grafo(rn, ra)
    except StopIteration as e:
        raise ErrorDataset('No hay ningún nodo con categoría «INICIO».') from e
    except ValueError as e:
        raise ErrorDataset(f'Hay un valor no numérico en x, y o peso: {e}') from e
    sin_pos = [n for n in G if 'pos' not in G.nodes[n]]
    if sin_pos:
        raise ErrorDataset(f'Las aristas usan nodos que no existen en «{RUTA_NODOS}»: {", ".join(sin_pos[:5])}.')
    if not nx.is_connected(G):
        raise ErrorDataset('El grafo no es conexo: hay productos inalcanzables desde INICIO.')
    return G, inicio


def productos_disponibles(G):
    return [n for n, d in G.nodes(data=True)
            if d['categoria'].upper() not in CATEGORIAS_NO_PRODUCTO]

#Funcion que calcula el costo de la ruta
def costo_ruta(D, ruta):
    r = np.asarray(ruta)
    return float(np.asarray(D)[r[:-1], r[1:]].sum())

#A* (Matriz D +  Diccionario caminos)
def matriz_distancias(G, puntos, umbral=None):
    """Devuelve (D, camino). m <= UMBRAL: A* por cada par.
    m > UMBRAL: un Dijkstra por punto para D y A* solo para los tramos finales.
    `umbral` (añadido, por defecto UMBRAL) solo lo usa el benchmark."""

    if umbral is None:
        umbral = UMBRAL

    pos = nx.get_node_attributes(G, 'pos')

    h = lambda u, v: math.dist(pos[u], pos[v])

    n = len(puntos)

    D = np.zeros((n, n))

    if n - 1 <= umbral:
        rutas = {}
        for i in range(n):
            for j in range(i + 1, n):
                ruta = nx.astar_path(
                    G,
                    puntos[i],
                    puntos[j],
                    heuristic=h,
                    weight='weight'
                )
                D[i, j] = D[j, i] = nx.path_weight(G, ruta, 'weight')
                rutas[(i, j)] = ruta
                rutas[(j, i)] = ruta[::-1]

        return D, (lambda i, j: rutas[(i, j)])

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        nodos = list(G.nodes)
        idx = {nodo: k for k, nodo in enumerate(nodos)}
        filas = [idx[u] for u, v in G.edges]
        cols = [idx[v] for u, v in G.edges]
        pesos = [G[u][v]['weight'] for u, v in G.edges]
        A = csr_matrix((pesos, (filas, cols)), shape=(len(nodos),) * 2)
        src = [idx[p] for p in puntos]
        dist = dijkstra(A, directed=False, indices=src)
        D = dist[:, src]

    except ImportError:
        for i, p in enumerate(puntos):
            dist = nx.single_source_dijkstra_path_length(
                G, p, weight='weight'
            )
            D[i] = [dist[q] for q in puntos]
    cache = {}
    def camino(i, j):
        if (i, j) not in cache:
            cache[(i, j)] = nx.astar_path(
                G, puntos[i], puntos[j], heuristic=h, weight='weight'
            )
        return cache[(i, j)]
    return D, camino



#DP + Bitmasking (Held-Karp)
def held_karp(D):
    A = np.array(D)
    m = len(D) - 1
    Dm, d0 = A[1:, 1:], A[0, 1:]
    N = 1 << m
    dp = np.full((N, m), np.inf)
    padre = np.full((N, m), -1, dtype=np.int16)
    for j in range(m):
        dp[1 << j, j] = d0[j]
    masks = np.arange(N)
    pop = np.zeros(N, dtype=np.int16)
    for b in range(m):
        pop += (masks >> b) & 1
    for c in range(2, m + 1):

        capa = masks[pop == c]
        for k in range(m):
            ms = capa[((capa >> k) & 1) == 1]
            cand = dp[ms ^ (1 << k)] + Dm[:, k][None, :]
            idx = cand.argmin(axis=1)
            dp[ms, k] = cand[np.arange(len(ms)), idx]
            padre[ms, k] = idx

    full = N - 1
    total = dp[full] + d0
    j = int(total.argmin())
    costo = float(total[j])

    #Reconstruccion de solucion mediante Backtracking
    orden = []
    mask = full

    while j != -1:
        orden.append(j + 1)
        p = int(padre[mask, j])
        mask ^= 1 << j
        j = p
    return costo, [0] + orden[::-1] + [0]



#Algoritmo Voraz + 2-Opt
def vecino_mas_cercano(D):
    D = np.asarray(D)
    n = len(D)
    visitado = np.zeros(n, dtype=bool)
    visitado[0] = True
    ruta = [0]
    actual = 0
    for _ in range(n - 1):
        fila = np.where(visitado, np.inf, D[actual])
        actual = int(fila.argmin())
        visitado[actual] = True
        ruta.append(actual)
    ruta.append(0)
    return ruta


def dos_opt(D, ruta):
    """2-Opt: para cada i evalúa todos los j de una vez (NumPy) y aplica
    el mejor intercambio; repite hasta que una pasada no mejora."""

    D = np.asarray(D)
    r = np.array(ruta)
    m = len(r) - 2
    mejoro = True
    while mejoro:
        mejoro = False
        for i in range(1, m):
            a, b = r[i - 1], r[i]
            c = r[i + 1:m + 1]
            d = r[i + 2:m + 2]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(delta.argmin())
            if delta[k] < -1e-9:
                j = i + 1 + k
                r[i:j + 1] = r[i:j + 1][::-1].copy()
                mejoro = True

    return r.tolist()



#Seleccion de algoritmos segun el umbral
def resolver(D, umbral=None):
    if umbral is None:
        umbral = UMBRAL
    m = len(D) - 1
    if m <= umbral:
        return held_karp(D)
    ruta = dos_opt(D, vecino_mas_cercano(D))

    return costo_ruta(D, ruta), ruta

def nombre_metodo(m):
    return 'HELD-KARP' if m <= UMBRAL else 'VORAZ + 2-OPT'

#Construccion de Subgrafo de la solucion
def construir_subgrafo(G, puntos, D, secuencia):
    H = nx.Graph()
    for n in puntos:
        H.add_node(n, **G.nodes[n])
    for a, b in zip(secuencia, secuencia[1:]):
        H.add_edge(puntos[a], puntos[b], weight=round(D[a][b], 2))
    return H

def calcular_tramos(G, recorrido, paradas):
    pos = nx.get_node_attributes(G, 'pos')
    n = len(recorrido)
    quiebres = [0]
    for i in range(1, n - 1):
        a, b, c = recorrido[i - 1], recorrido[i], recorrido[i + 1]
        if b in paradas:
            quiebres.append(i)
            continue
        v1 = (pos[b][0] - pos[a][0], pos[b][1] - pos[a][1])
        v2 = (pos[c][0] - pos[b][0], pos[c][1] - pos[b][1])
        cruz = v1[0] * v2[1] - v1[1] * v2[0]
        punto = v1[0] * v2[0] + v1[1] * v2[1]
        if (
            abs(cruz) > 1e-6 * math.hypot(*v1) * math.hypot(*v2)
            or punto <= 0
        ):
            quiebres.append(i)

    quiebres.append(n - 1)
    tramos = []
    for i, j in zip(quiebres, quiebres[1:]):
        w = sum(
            G[recorrido[k]][recorrido[k + 1]]['weight']
            for k in range(i, j)
        )
        tramos.append((recorrido[i], recorrido[j], round(w, 2)))

    return tramos


def reconstruir_recorrido(secuencia, orden_nodos, camino):
    recorrido = [orden_nodos[0]]
    for a, b in zip(secuencia, secuencia[1:]):
        recorrido += camino(a, b)[1:]
    return recorrido


def resolver_pedido(G, inicio, productos, aviso=None):
    aviso = aviso or (lambda *_: None)
    m = len(productos)
    puntos = [inicio] + productos

    aviso('matriz')
    t0 = time.perf_counter()
    D, camino = matriz_distancias(G, puntos)
    t_matriz = time.perf_counter() - t0

    aviso('tsp')
    t0 = time.perf_counter()
    costo, secuencia = resolver(D)
    t_tsp = time.perf_counter() - t0

    aviso('recorrido')
    t0 = time.perf_counter()
    orden_nodos = [puntos[i] for i in secuencia]
    recorrido = reconstruir_recorrido(secuencia, orden_nodos, camino)
    t_rec = time.perf_counter() - t0

    return {
        'productos': list(productos), 'm': m, 'puntos': puntos,
        'D': np.asarray(D, dtype=float), 'secuencia': [int(s) for s in secuencia],
        'costo': float(costo), 'orden_nodos': orden_nodos, 'recorrido': recorrido,
        'etiquetas': ['INICIO'] + orden_nodos[1:-1] + ['INICIO'],
        'metodo': nombre_metodo(m),
        'tiempos': {'matriz': t_matriz, 'tsp': t_tsp, 'recorrido': t_rec,
                    'total': t_matriz + t_tsp + t_rec},
        'firma': '|'.join(productos),
    }


EXACTO, HEURISTICO = 'exacto', 'heuristico'


def hk_ejecutable_en_benchmark(m):
    return m <= max(UMBRAL, LIMITE_HELD_KARP_BENCHMARK)


def memoria_hk_estimada(m):
    N = 2 ** m
    return int((N * m * 10 + N * 10) * 1.2)


def _una_ejecucion(G, inicio, productos, enfoque, medir_memoria):
    umbral = max(len(productos), UMBRAL) if enfoque == EXACTO else 0
    puntos = [inicio] + productos
    tiempos, picos = {}, {}

    def etapa(nombre, fn):
        if medir_memoria:
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
        t0 = time.perf_counter()
        r = fn()
        tiempos[nombre] = time.perf_counter() - t0
        if medir_memoria:
            picos[nombre] = max(0, tracemalloc.get_traced_memory()[1] - base)
        return r

    D, camino = etapa('matriz', lambda: matriz_distancias(G, puntos, umbral))
    costo, secuencia = etapa('tsp', lambda: resolver(D, umbral))
    etapa('recorrido', lambda: reconstruir_recorrido(
        secuencia, [puntos[i] for i in secuencia], camino))
    tiempos['total'] = tiempos['matriz'] + tiempos['tsp'] + tiempos['recorrido']
    return {'tiempos': tiempos, 'picos': picos, 'costo': float(costo)}

#Benchmark
def ejecutar_benchmark(G, inicio, productos, progreso=None):
    m = len(productos)
    enfoques = ([EXACTO] if hk_ejecutable_en_benchmark(m) else []) + [HEURISTICO]
    total = len(enfoques) * (REPETICIONES_BENCHMARK + 1)
    paso = 0
    out = {EXACTO: None, HEURISTICO: None}
    for enf in enfoques:
        corridas = []
        for r in range(REPETICIONES_BENCHMARK):
            if progreso:
                progreso(paso, total, enf, f'ejecución {r + 1}/{REPETICIONES_BENCHMARK}')
            gc.collect()
            corridas.append(_una_ejecucion(G, inicio, productos, enf, False))
            paso += 1
        if progreso:
            progreso(paso, total, enf, 'medición de memoria')
        gc.collect()
        activo = tracemalloc.is_tracing()
        if not activo:
            tracemalloc.start()
        try:
            traza = _una_ejecucion(G, inicio, productos, enf, True)
        finally:
            if not activo:
                tracemalloc.stop()
        paso += 1
        out[enf] = {
            'tiempo': statistics.median(c['tiempos']['total'] for c in corridas),
            'memoria': max(traza['picos'].values()),
            'costo': corridas[0]['costo'],
        }
    if progreso:
        progreso(total, total, None, 'listo')
    out['firma'] = '|'.join(productos)
    out['limite'] = max(UMBRAL, LIMITE_HELD_KARP_BENCHMARK)
    return out



#Dibujar
def estilo_cartesiano(ax):
    """Plano cartesiano oscuro: cuadrícula, ejes y marcas."""
    ax.set_axisbelow(True)
    ax.grid(True, color='#1e293b', linewidth=0.6, alpha=0.9)
    ax.tick_params(
        axis='both', which='both', bottom=True, left=True,
        labelbottom=True, labelleft=True, colors='#64748b', labelsize=7
    )
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#334155')
    ax.set_xlabel('x', color='#64748b', fontsize=8)
    ax.set_ylabel('y', color='#64748b', fontsize=8)


def panel_info(ax_info, G_nombres, orden_nodos, costo, metodo):
    """Panel lateral: costo, algoritmo y orden de recolección."""
    ax_info.set_facecolor('#0f172a')
    ax_info.axis('off')

    m = len(orden_nodos) - 2
    indice = {n: k for k, n in enumerate(orden_nodos[1:-1], start=1)}

    lineas = [
        ('COSTO TOTAL', '#94a3b8', 8, 'bold'),
        (f'{costo:.2f}', '#facc15', 17, 'bold'),
        ('', '#f8fafc', 6, 'normal'),
        ('ALGORITMO', '#94a3b8', 8, 'bold'),
        (metodo, '#f8fafc', 10, 'normal'),
        ('', '#f8fafc', 6, 'normal'),
        (f'ORDEN DE RECOLECCIÓN (m={m})', '#94a3b8', 8, 'bold'),
        ('INICIO', '#4ade80', 9, 'bold'),
    ]

    maxlin = 20

    for n in orden_nodos[1:-1][:maxlin]:
        nombre = G_nombres.nodes[n].get('nombre', '')
        if len(nombre) > 17:
            nombre = nombre[:16] + '…'
        lineas.append(
            (f'{indice[n]:>2}. {n}  {nombre}', '#38bdf8', 8.5, 'normal')
        )

    if m > maxlin:
        lineas.append((f'… (+{m - maxlin} más)', '#94a3b8', 8.5, 'normal'))

    lineas.append(('INICIO', '#4ade80', 9, 'bold'))

    y = 0.98
    for texto, color, fs, peso in lineas:
        es_item = texto[:1].isdigit() or texto[:1] == ' '
        ax_info.text(
            0.0, y, texto, transform=ax_info.transAxes, color=color,
            fontsize=fs, fontweight=peso, va='top', ha='left',
            family='monospace' if es_item else None
        )
        y -= 0.026 if es_item else 0.0125 + fs * 0.0036


def dibujar(G, inicio, orden_nodos, recorrido,
            titulo='Plano Topológico del Almacén', costo=None, metodo=None):
    """dibujar() original. Diferencias: crea una Figure (sin pyplot), admite
    una ruta vacía (grafo sin solución) y devuelve la figura en vez de mostrarla."""

    pos = nx.get_node_attributes(G, 'pos')
    orden_nodos = orden_nodos or []
    recorrido = recorrido or []

    indice = {
        n: k
        for k, n in enumerate(orden_nodos[1:-1], start=1)
    }

    fig = Figure(figsize=(15, 9.5), facecolor='#0f172a', dpi=100)

    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1], wspace=0.02)

    ax = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])

    ax.set_facecolor('#0f172a')

    nx.draw_networkx_edges(G, pos, edge_color='#334155', width=0.8, alpha=0.6, ax=ax)

    nodos_inicio = [n for n in G if G.nodes[n]['categoria'] == 'INICIO']
    nodos_cabeceras = [n for n in G if G.nodes[n]['categoria'] in ['Pasillo', 'Salida']]
    nodos_productos = [n for n in G
                       if G.nodes[n]['categoria'] not in ['INICIO', 'Pasillo', 'Salida']]

    scatter_productos = nx.draw_networkx_nodes(
        G, pos, nodelist=nodos_productos, node_size=6, node_color='#38bdf8', alpha=0.7, ax=ax)
    scatter_cabeceras = nx.draw_networkx_nodes(
        G, pos, nodelist=nodos_cabeceras, node_size=35, node_color='#fb923c', ax=ax)
    scatter_inicio = nx.draw_networkx_nodes(
        G, pos, nodelist=nodos_inicio, node_size=120, node_color='#4ade80', ax=ax)
    scatter_pedido = nx.draw_networkx_nodes(
        G, pos, nodelist=list(indice), node_size=45, node_color='#38bdf8',
        edgecolors='#ef4444', linewidths=1.2, ax=ax)

    textos_estaticos = nx.draw_networkx_labels(
        G, pos, labels={n: n for n in nodos_cabeceras + nodos_inicio},
        font_size=6, font_color='#f8fafc', ax=ax)

    badges_pano = []

    for n, k in (indice.items() if len(indice) <= MAX_INDICES_PANORAMICOS else []):
        b = ax.annotate(
            str(k), xy=pos[n], xytext=(7, 7), textcoords='offset points',
            ha='center', va='center', fontsize=7, color='white', fontweight='bold',
            bbox=dict(boxstyle='circle,pad=0.2', facecolor='#ef4444',
                      edgecolor='white', linewidth=0.5),
            zorder=6)
        badges_pano.append(b)

    estilo_cartesiano(ax)

    ax.autoscale(False)

    pasos = list(zip(recorrido, recorrido[1:]))
    dirigidas = set(pasos)
    pasos_xy = (np.array([[*pos[u], *pos[v]] for u, v in pasos])
                if pasos else np.zeros((0, 4)))
    pasos_rev = np.array([(v, u) in dirigidas for u, v in pasos], dtype=bool)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.13)

    tramos = calcular_tramos(G, recorrido, set(orden_nodos)) if len(recorrido) > 1 else []
    dir_tramos = {(u, v) for u, v, _ in tramos}
    inv_trans = ax.transData.inverted()
    sag_px = 5.0 * fig.dpi / 72.0
    elementos_pano = []

    pocos_tramos = len(tramos) <= MAX_TRAMOS_ETIQUETADOS

    for u, v, w in (tramos if pocos_tramos else []):

        p1 = np.array(ax.transData.transform(pos[u]))
        p2 = np.array(ax.transData.transform(pos[v]))

        L = float(np.linalg.norm(p2 - p1))

        pareja = (v, u) in dir_tramos

        rad = min(0.3, 2.0 * sag_px / max(L, 1e-6)) if pareja else 0.0

        f = FancyArrowPatch(
            pos[u], pos[v], arrowstyle='-|>', mutation_scale=10, color='#ef4444',
            lw=1.8, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=2.6)

        ax.add_patch(f)
        elementos_pano.append(f)

        t_lab = 0.35 if pareja else 0.5
        d = p2 - p1
        ctrl = (p1 + p2) / 2.0 + rad * np.array([d[1], -d[0]])
        pt = ((1 - t_lab) ** 2 * p1 + 2 * (1 - t_lab) * t_lab * ctrl + t_lab ** 2 * p2)
        xd, yd = inv_trans.transform(pt)

        lab = ax.text(
            xd, yd, f'{w}', fontsize=6.5, color='#facc15', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#020617',
                      edgecolor='#facc15', linewidth=0.6, alpha=0.95),
            zorder=3)

        elementos_pano.append(lab)

    if not pocos_tramos:
        arr = np.array([[*pos[u], pos[v][0] - pos[u][0], pos[v][1] - pos[u][1]]
                        for u, v, _ in tramos])
        q = ax.quiver(
            arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
            angles='xy', scale_units='xy', scale=1, color='#ef4444',
            width=0.0012, headwidth=4, headlength=5, headaxislength=4.5, zorder=2.6)
        elementos_pano.append(q)

    ax.legend(
        handles=[
            mpatches.Patch(color='#4ade80', label='Despacho / Punto inicio (I)'),
            mpatches.Patch(color='#fb923c', label='A1 - A20 / Entradas de pasillos'),
            mpatches.Patch(color='#f97316', label='FA1 - FA20 / Salidas de pasillos'),
            mpatches.Patch(color='#38bdf8', label='Artículos / Nodos de picking'),
            Line2D([], [], color='#ef4444', lw=2, marker='>', ms=6, label='Ruta óptima'),
            Line2D([], [], marker='o', ls='', mfc='#ef4444', mec='white',
                   ms=7, label='Orden de visita (producto del pedido)'),
        ],
        loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=3,
        facecolor='#1e293b', edgecolor='#334155', fontsize=9.5, framealpha=0.8,
        labelcolor='#f8fafc', handlelength=1.1, handleheight=1.1, borderpad=0.8,
        labelspacing=0.6)

    ax.set_title(titulo, color='#f8fafc', fontsize=14, fontweight='bold', pad=12)

    if costo is not None:
        panel_info(ax_info, G, orden_nodos, costo, metodo)
    else:
        ax_info.axis('off')

    # Zoom dinámico (original)

    elementos_dinamicos = []

    def actualizar_vista(event_ax):

        for elem in elementos_dinamicos:
            elem.remove()

        elementos_dinamicos.clear()

        xlim, ylim = ax.get_xlim(), ax.get_ylim()

        zoom_cercano = (abs(xlim[1] - xlim[0]) < 130 and abs(ylim[1] - ylim[0]) < 300)

        for art in (scatter_productos, scatter_cabeceras, scatter_inicio, scatter_pedido):
            art.set_visible(not zoom_cercano)

        for txt in textos_estaticos.values():
            txt.set_visible(not zoom_cercano)

        for b in badges_pano:
            b.set_visible(not zoom_cercano)

        for e in elementos_pano:
            e.set_visible(not zoom_cercano)

        if zoom_cercano:

            x0, x1 = min(xlim), max(xlim)
            y0, y1 = min(ylim), max(ylim)

            pxy = pasos_xy

            vis = (
                ((pxy[:, 0] >= x0) & (pxy[:, 0] <= x1) & (pxy[:, 1] >= y0) & (pxy[:, 1] <= y1))
                | ((pxy[:, 2] >= x0) & (pxy[:, 2] <= x1) & (pxy[:, 3] >= y0) & (pxy[:, 3] <= y1))
            )

            for k in np.nonzero(vis)[0]:

                xa, ya, xb, yb = pxy[k]

                q1 = ax.transData.transform((xa, ya))
                q2 = ax.transData.transform((xb, yb))

                largo_pt = math.dist(q1, q2) * 72.0 / fig.dpi

                s = min(12.0, 0.28 * largo_pt)

                fa = FancyArrowPatch(
                    (xa, ya), (xb, yb), arrowstyle='-|>', mutation_scale=8,
                    color='#ef4444', lw=1.6,
                    connectionstyle=f"arc3,rad={0.25 if pasos_rev[k] else 0.0}",
                    shrinkA=s, shrinkB=s, zorder=2.5)

                ax.add_patch(fa)

                elementos_dinamicos.append(fa)

            for n, (x, y) in pos.items():

                if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]:

                    cat = G.nodes[n].get('categoria', '')

                    if cat == 'INICIO':
                        color_borde, tam = '#4ade80', 9
                    elif cat in ['Pasillo', 'Salida']:
                        color_borde, tam = '#fb923c', 8.5
                    else:
                        color_borde, tam = '#38bdf8', 8

                    txt = ax.text(
                        x, y, str(n), fontsize=tam, color=color_borde, fontweight='bold',
                        ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='#0f172a',
                                  edgecolor=color_borde, linewidth=0.8, alpha=0.95),
                        zorder=4)

                    elementos_dinamicos.append(txt)

                    if n in indice:

                        badge = ax.annotate(
                            str(indice[n]), xy=(1, 1), xycoords=txt, xytext=(4, 3),
                            textcoords='offset points', ha='center', va='center',
                            fontsize=7, color='white', fontweight='bold',
                            bbox=dict(boxstyle='circle,pad=0.2', facecolor='#ef4444',
                                      edgecolor='white', linewidth=0.6),
                            zorder=6)

                        elementos_dinamicos.append(badge)

            for u, v, data in G.edges(data=True):

                x1, y1 = pos[u]
                x2, y2 = pos[v]

                if ((xlim[0] <= x1 <= xlim[1] and ylim[0] <= y1 <= ylim[1])
                        or (xlim[0] <= x2 <= xlim[1] and ylim[0] <= y2 <= ylim[1])):

                    mejor = None
                    for k in range(1, 20):
                        tt = k / 20.0
                        px = x1 + (x2 - x1) * tt
                        py = y1 + (y2 - y1) * tt
                        if xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]:
                            if mejor is None or abs(tt - 0.5) < abs(mejor[0] - 0.5):
                                mejor = (tt, px, py)
                    if mejor is None:
                        continue

                    txt = ax.text(
                        mejor[1], mejor[2], f"{data.get('weight', '')}", fontsize=6.8,
                        color='#facc15', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='#020617',
                                  edgecolor='#facc15', linewidth=0.6, alpha=0.95),
                        zorder=3)

                    elementos_dinamicos.append(txt)

        fig.canvas.draw_idle()

    ax.callbacks.connect('xlim_changed', actualizar_vista)
    ax.callbacks.connect('ylim_changed', actualizar_vista)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.13)
    return fig


def dibujar_subgrafo(G, H, orden_nodos, recorrido, costo, metodo):
    """dibujar_subgrafo() original; devuelve la figura."""

    pos = nx.get_node_attributes(G, 'pos')
    m = len(orden_nodos) - 2

    indice = {n: k for k, n in enumerate(orden_nodos[1:-1], start=1)}
    paradas = set(orden_nodos)

    tramos = calcular_tramos(G, recorrido, paradas)

    s_nodo = float(np.clip(1100 - 18 * m, 260, 1100))
    radio_pt = math.sqrt(s_nodo) / 2.0
    radio_inicio = radio_pt * math.sqrt(1.5)
    fs_cod = float(np.clip(9 - m / 12.0, 6, 9))
    fs_peso = float(np.clip(8 - m / 15.0, 5.5, 8))

    fig = Figure(figsize=(15, 9), facecolor='#0f172a', dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1], wspace=0.02)
    ax = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])
    ax.set_facecolor('#0f172a')

    xs = [pos[n][0] for n in recorrido]
    ys = [pos[n][1] for n in recorrido]
    mx = max(30.0, 0.08 * (max(xs) - min(xs)))
    my = max(30.0, 0.06 * (max(ys) - min(ys)))
    ax.set_xlim(min(xs) - mx, max(xs) + mx)
    ax.set_ylim(min(ys) - my, max(ys) + my)

    estilo_cartesiano(ax)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.12)

    inv = ax.transData.inverted()
    sag_px = 7.0 * fig.dpi / 72.0
    dirigidos = {(u, v) for u, v, _ in tramos}

    def r_nodo(n):
        if n not in paradas:
            return 0.0
        return (radio_inicio if n == orden_nodos[0] else radio_pt) + 1.5

    for u, v, w in tramos:

        p1 = np.array(ax.transData.transform(pos[u]))
        p2 = np.array(ax.transData.transform(pos[v]))

        L = float(np.linalg.norm(p2 - p1))

        pareja = (v, u) in dirigidos

        rad = min(0.3, 2.0 * sag_px / max(L, 1e-6)) if pareja else 0.0

        ax.add_patch(FancyArrowPatch(
            pos[u], pos[v], arrowstyle='-|>', mutation_scale=15, color='#ef4444',
            lw=2.0, connectionstyle=f'arc3,rad={rad}', shrinkA=r_nodo(u),
            shrinkB=r_nodo(v), zorder=2))

        t = 0.35 if pareja else 0.5
        d = p2 - p1
        ctrl = (p1 + p2) / 2.0 + rad * np.array([d[1], -d[0]])
        pt = (1 - t) ** 2 * p1 + 2 * (1 - t) * t * ctrl + t ** 2 * p2
        xd, yd = inv.transform(pt)

        ax.text(
            xd, yd, f'{w}', fontsize=fs_peso, color='#facc15', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#020617',
                      edgecolor='#facc15', linewidth=0.7, alpha=0.95),
            zorder=3)

    productos = [n for n in H if n in indice]
    inicio_n = [n for n in H if n not in indice]

    ax.scatter([pos[n][0] for n in productos], [pos[n][1] for n in productos],
               s=s_nodo, c='#38bdf8', edgecolors='#f8fafc', linewidths=1.2, zorder=4)
    ax.scatter([pos[n][0] for n in inicio_n], [pos[n][1] for n in inicio_n],
               s=s_nodo * 1.5, c='#4ade80', edgecolors='#f8fafc', linewidths=1.5, zorder=4)

    for n in H:

        x, y = pos[n]
        es_inicio = n not in indice
        color = '#4ade80' if es_inicio else '#38bdf8'
        r = radio_inicio if es_inicio else radio_pt

        ax.annotate(
            'INICIO' if es_inicio else str(n), xy=(x, y),
            xytext=(0, -(r + 5)) if es_inicio else (r + 4, -3), textcoords='offset points',
            ha='center' if es_inicio else 'left', va='top',
            fontsize=fs_cod + (1 if es_inicio else 0), color=color, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#0f172a',
                      edgecolor=color, linewidth=0.8, alpha=0.95),
            zorder=6)

        if not es_inicio:
            ax.annotate(
                str(indice[n]), xy=(x, y), xytext=(r * 0.75, r * 0.75),
                textcoords='offset points', ha='center', va='center',
                fontsize=fs_cod, color='white', fontweight='bold',
                bbox=dict(boxstyle='circle,pad=0.25', facecolor='#ef4444',
                          edgecolor='white', linewidth=0.8),
                zorder=7)

    ax.legend(
        handles=[
            Line2D([], [], marker='o', ls='', mfc='#4ade80', mec='#f8fafc', ms=10,
                   label='Despacho / INICIO y FIN'),
            Line2D([], [], marker='o', ls='', mfc='#38bdf8', mec='#f8fafc', ms=9,
                   label='Producto del pedido'),
            Line2D([], [], color='#ef4444', lw=2, marker='>', ms=7, label='Sentido del recorrido'),
            Line2D([], [], marker='s', ls='', mfc='#020617', mec='#facc15', ms=8,
                   label='Peso del tramo (suma de aristas)'),
            Line2D([], [], marker='o', ls='', mfc='#ef4444', mec='white', ms=8,
                   label='Orden de visita'),
        ],
        loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=5,
        facecolor='#1e293b', edgecolor='#334155', fontsize=8.5, framealpha=0.9,
        labelcolor='#f8fafc')
    ax.set_title('Subgrafo de la solución del TSP', color='#f8fafc', fontsize=14,
                 fontweight='bold', pad=12)

    panel_info(ax_info, H, orden_nodos, costo, metodo)

    return fig


# INTERFAZ (Tkinter)
BG = '#0b1220'
CARD = '#0f172a'
CARD2 = '#111a2e'
CAMPO = '#0b1220'
BORDE = '#1e293b'
BORDE2 = '#334155'
TEXTO = '#e2e8f0'
SUAVE = '#94a3b8'
TENUE = '#64748b'
BLANCO = '#f8fafc'
CIAN = '#38bdf8'
CIAN2 = '#0ea5e9'
VERDE = '#4ade80'
VERDE2 = '#22c55e'
ROJO = '#ef4444'
AMARILLO = '#facc15'
NARANJA = '#fb923c'
NARANJA2 = '#ea580c'
OSCURO = '#04121f'


def mezclar(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x + (y - x) * t):02x}' for x, y in zip(a, b))


class Fuentes:
    def __init__(self):
        familias = set(tkfont.families())

        def elegir(cands):
            for c in cands:
                if c in familias:
                    return c
            return 'TkDefaultFont'

        s = elegir(['Segoe UI', 'Inter', 'Helvetica Neue', 'SF Pro Text', 'Ubuntu',
                    'DejaVu Sans', 'Arial'])
        mn = elegir(['Cascadia Mono', 'Consolas', 'JetBrains Mono', 'Menlo',
                     'DejaVu Sans Mono', 'Courier New'])
        self.sans, self.mono = s, mn
        self.base = (s, 10)
        self.peq = (s, 9)
        self.mini = (s, 8)
        self.negrita = (s, 10, 'bold')
        self.boton = (s, 10, 'bold')
        self.h1 = (s, 16, 'bold')
        self.h2 = (s, 13, 'bold')
        self.h3 = (s, 12, 'bold')
        self.sec = (s, 9, 'bold')
        self.metrica = (s, 15, 'bold')
        self.grande = (s, 30, 'bold')
        self.cod = (mn, 10)
        self.cod_b = (mn, 10, 'bold')
        self.cod_peq = (mn, 9)


class Tooltip:
    """Tooltip único para toda la aplicación (aparece tras un retardo)."""

    def __init__(self, root):
        self.root = root
        self.win = None
        self.job = None

    def programar(self, texto_fn, retardo=1000):
        self.ocultar()
        self.job = self.root.after(retardo, lambda: self.mostrar(texto_fn()))

    def mostrar(self, texto):
        self.job = None
        if not texto:
            return
        self.ocultar()
        x, y = self.root.winfo_pointerxy()
        w = tk.Toplevel(self.root)
        w.wm_overrideredirect(True)
        try:
            w.attributes('-topmost', True)
        except tk.TclError:
            pass
        marco = tk.Frame(w, bg=BORDE2, padx=1, pady=1)
        marco.pack()
        tk.Label(marco, text=texto, bg='#020617', fg=TEXTO, font=FUENTES.peq,
                 justify='left', padx=10, pady=6, wraplength=320).pack()
        w.update_idletasks()
        ancho, alto = w.winfo_width(), w.winfo_height()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = min(x + 14, sw - ancho - 6)
        y = y + 18 if y + 18 + alto < sh else y - alto - 10
        w.geometry(f'+{x}+{y}')
        self.win = w

    def ocultar(self, *_):
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if self.win is not None:
            self.win.destroy()
            self.win = None


def con_tooltip(widget, texto_fn, retardo=1000):
    widget.bind('<Enter>', lambda e: TIP.programar(texto_fn, retardo), add='+')
    widget.bind('<Leave>', TIP.ocultar, add='+')
    widget.bind('<ButtonPress>', TIP.ocultar, add='+')


class Boton(tk.Label):
    """Botón plano con colores propios (igual en Windows, macOS y Linux)."""

    def __init__(self, master, texto, comando=None, bg=CARD2, fg=TEXTO, borde=BORDE,
                 fuente=None, padx=14, pady=8, **kw):
        super().__init__(master, text=texto, font=fuente or FUENTES.boton, padx=padx,
                         pady=pady, cursor='hand2', highlightthickness=1, bd=0, **kw)
        self._cmd = comando
        self._activo = True
        self.estilo(bg, fg, borde)
        self.bind('<Enter>', self._entrar)
        self.bind('<Leave>', self._salir)
        self.bind('<ButtonRelease-1>', self._click)

    def estilo(self, bg=None, fg=None, borde=None):
        self._bg = bg or self._bg
        self._fg = fg or self._fg
        self._borde = borde or getattr(self, '_borde', BORDE)
        self._pintar()

    def _pintar(self, hover=False):
        if self._activo:
            bg = mezclar(self._bg, '#ffffff', 0.10) if hover else self._bg
            self.configure(bg=bg, fg=self._fg, highlightbackground=self._borde,
                           highlightcolor=self._borde, cursor='hand2')
        else:
            self.configure(bg='#131c2e', fg='#475569', highlightbackground=BORDE,
                           highlightcolor=BORDE, cursor='arrow')

    def habilitar(self, activo=True):
        self._activo = bool(activo)
        self._pintar()

    def _entrar(self, _):
        self._pintar(hover=True)

    def _salir(self, _):
        self._pintar()

    def _click(self, e):
        if not self._activo or self._cmd is None:
            return
        if 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self._cmd()


def rueda(widget):
    """Desplazamiento con la rueda del mouse mientras el cursor está encima."""
    def mover(e):
        if getattr(e, 'num', None) == 4:
            d = -1
        elif getattr(e, 'num', None) == 5:
            d = 1
        else:
            d = -1 if e.delta > 0 else 1
        widget.yview_scroll(d * 3, 'units')

    def entrar(_):
        widget.bind_all('<MouseWheel>', mover)
        widget.bind_all('<Button-4>', mover)
        widget.bind_all('<Button-5>', mover)

    def salir(_):
        widget.unbind_all('<MouseWheel>')
        widget.unbind_all('<Button-4>')
        widget.unbind_all('<Button-5>')

    widget.bind('<Enter>', entrar, add='+')
    widget.bind('<Leave>', salir, add='+')


def rect_redondo(cv, x0, y0, x1, y1, r, **kw):
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
           x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


def tarjeta(master, **kw):
    return tk.Frame(master, bg=CARD, highlightthickness=1, highlightbackground=BORDE,
                    highlightcolor=BORDE, **kw)


def titulo_seccion(master, texto, color=CIAN, bg=CARD):
    f = tk.Frame(master, bg=bg)
    tk.Label(f, text='●', fg=color, bg=bg, font=FUENTES.peq).pack(side='left')
    tk.Label(f, text=' ' + texto.upper(), fg=SUAVE, bg=bg, font=FUENTES.sec).pack(side='left')
    return f


def estilo_toolbar(toolbar, bg):
    """Barra de Matplotlib con fondo oscuro (re-coloreando los íconos)."""
    try:
        toolbar.configure(background=bg)
        for w in toolbar.winfo_children():
            try:
                w.configure(background=bg)
                w.configure(foreground=TEXTO)
                w.configure(activebackground=mezclar(bg, '#ffffff', 0.12), highlightbackground=bg)
            except tk.TclError:
                pass
            if hasattr(toolbar, '_set_image_for_button') and isinstance(w, (tk.Button, tk.Checkbutton)):
                try:
                    toolbar._set_image_for_button(w)
                except Exception:
                    pass
            if isinstance(w, tk.Checkbutton):
                try:
                    w.configure(selectcolor=mezclar(bg, CIAN, 0.35))
                except tk.TclError:
                    pass
    except tk.TclError:
        pass


class LienzoMatplotlib(tk.Frame):
    """Figura de Matplotlib incrustada con su barra de herramientas (zoom,
    desplazamiento, inicio, atrás/adelante y guardar)."""

    def __init__(self, master, fig, bg=CARD):
        super().__init__(master, bg=bg)
        barra = tk.Frame(self, bg=CARD2)
        barra.pack(side='top', fill='x')
        contenedor = tk.Frame(self, bg='#0f172a')
        contenedor.pack(side='top', fill='both', expand=True)
        self.canvas = FigureCanvasTkAgg(fig, master=contenedor)
        self.canvas.draw()
        # place: el tamaño pedido por la figura (15 x 9.5 in) no agranda la ventana
        self.canvas.get_tk_widget().place(relx=0, rely=0, relwidth=1, relheight=1)
        self.toolbar = NavigationToolbar2Tk(self.canvas, barra, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side='left', fill='x')
        estilo_toolbar(self.toolbar, CARD2)
        self.fig = fig

    def destruir(self):
        try:
            self.toolbar.destroy()
            self.canvas.get_tk_widget().destroy()
        except tk.TclError:
            pass
        self.destroy()


# ------------------------------------------------------------
# Ventana de selección de productos
# ------------------------------------------------------------

class SelectorProductos(tk.Toplevel):
    COLS = 10

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.m = app.m
        self.productos = app.productos
        self.nombres = app.nombres
        self.sel = list(app.sel_temp or [])
        self.sel_set = set(self.sel)
        self.visibles = list(range(len(self.productos)))
        self.hover = None
        self.job_filtro = None
        self.job_aviso = None

        self.title('Marque los productos del pedido:')
        self.configure(bg=CARD)
        self.transient(app)
        ancho, alto = 1180, 790
        x = app.winfo_rootx() + max(0, (app.winfo_width() - ancho) // 2)
        y = app.winfo_rooty() + max(0, (app.winfo_height() - alto) // 2)
        self.geometry(f'{ancho}x{alto}+{x}+{y}')
        self.minsize(820, 560)
        self.protocol('WM_DELETE_WINDOW', self.cerrar)   # «X»: conserva las marcas

        cuerpo = tk.Frame(self, bg=CARD, padx=22, pady=18)
        cuerpo.pack(fill='both', expand=True)
        tk.Label(cuerpo, text='Marque los productos del pedido:', bg=CARD, fg=BLANCO,
                 font=FUENTES.h1).pack(anchor='w')
        texto = ('Se marcaron {m} productos al azar (random.sample). Puede desmarcarlos y elegir '
                 'otros sin superar m. La «X» de la ventana la cierra y conserva las marcas.'
                 if app.modo.get() == 'Aleatoria' else
                 'Haga clic en un código para marcarlo y de nuevo para desmarcarlo. '
                 'La «X» de la ventana la cierra y conserva las marcas.').format(m=self.m)
        tk.Label(cuerpo, text=texto, bg=CARD, fg=SUAVE, font=FUENTES.peq).pack(anchor='w', pady=(2, 12))

        # Barra superior: búsqueda, filtro, desmarcar y contador
        top = tk.Frame(cuerpo, bg=CARD)
        top.pack(fill='x', pady=(0, 10))
        self.busqueda = tk.StringVar()
        caja = tk.Frame(top, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE,
                        highlightcolor=CIAN)
        caja.pack(side='left', fill='x', expand=True)
        tk.Label(caja, text='⌕', bg=CAMPO, fg=TENUE, font=(FUENTES.sans, 13)).pack(side='left', padx=(10, 2))
        ent = tk.Entry(caja, textvariable=self.busqueda, bg=CAMPO, fg=TEXTO, insertbackground=TEXTO,
                       relief='flat', font=FUENTES.base, bd=0, highlightthickness=0)
        ent.pack(side='left', fill='x', expand=True, ipady=8, padx=(2, 10))
        self.busqueda.trace_add('write', lambda *_: self._programar_filtro())
        self.solo_sel = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text='Solo marcados', variable=self.solo_sel, command=self.filtrar,
                       bg=CARD, fg=SUAVE, activebackground=CARD, activeforeground=TEXTO,
                       selectcolor=CAMPO, font=FUENTES.peq, bd=0, highlightthickness=0
                       ).pack(side='left', padx=12)
        Boton(top, 'Desmarcar todo', self.desmarcar_todo, pady=6).pack(side='left')
        self.contador = tk.Label(top, font=(FUENTES.sans, 11, 'bold'), padx=14, pady=6,
                                 highlightthickness=1)
        self.contador.pack(side='right', padx=(12, 0))

        # Cuadrícula desplazable (10 por fila)
        marco = tk.Frame(cuerpo, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE)
        marco.pack(fill='both', expand=True)
        self.cv = tk.Canvas(marco, bg=CAMPO, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(marco, orient='vertical', command=self.cv.yview, style='Oscura.Vertical.TScrollbar')
        self.cv.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.cv.pack(side='left', fill='both', expand=True)
        rueda(self.cv)
        self.cv.bind('<Configure>', lambda e: self.dibujar())
        self.cv.bind('<Motion>', self._mover)
        self.cv.bind('<Leave>', lambda e: self._hover(None))
        self.cv.bind('<ButtonRelease-1>', self._click)

        self.aviso = tk.Label(cuerpo, bg='#450a0a', fg='#fecaca', font=(FUENTES.sans, 10, 'bold'),
                              padx=16, pady=8, highlightthickness=1, highlightbackground=ROJO)

        pie = tk.Frame(cuerpo, bg=CARD)
        pie.pack(fill='x', pady=(10, 0))
        self.info = tk.Label(pie, bg=CARD, fg=TENUE, font=FUENTES.peq)
        self.info.pack(side='top', anchor='w')
        botones = tk.Frame(pie, bg=CARD)
        botones.pack(fill='x', pady=(10, 0))
        Boton(botones, 'Aceptar', self.aceptar, bg=VERDE2, fg=OSCURO, borde=VERDE2,
              padx=40, pady=9).pack(side='left')
        if app.modo.get() == 'Aleatoria':
            Boton(botones, '⟳  Volver a sortear', self.resortear, pady=9).pack(side='left', padx=10)
        self.error = tk.Label(botones, bg=CARD, fg='#fca5a5', font=FUENTES.negrita)
        self.error.pack(side='left', padx=12)

        self.pintar_contador()
        self.filtrar()
        self.grab_set()
        ent.focus_set()

    # ----- cuadrícula -----
    def _geometria(self):
        W = max(self.cv.winfo_width(), 600)
        pad, gap, alto = 10, 7, 36
        ancho = (W - 2 * pad - gap * (self.COLS - 1)) / self.COLS
        return pad, gap, ancho, alto

    def dibujar(self):
        cv = self.cv
        cv.delete('all')
        pad, gap, ancho, alto = self._geometria()
        for k, i in enumerate(self.visibles):
            fila, col = divmod(k, self.COLS)
            x0 = pad + col * (ancho + gap)
            y0 = pad + fila * (alto + gap)
            fill, borde, fg, fuente = self._estilo(i)
            rect_redondo(cv, x0, y0, x0 + ancho, y0 + alto, 9, fill=fill, outline=borde,
                         width=1, tags=('celda', f'c{i}', f'r{i}'))
            cv.create_text(x0 + ancho / 2, y0 + alto / 2, text=self.productos[i], fill=fg,
                           font=fuente, tags=('celda', f'c{i}', f't{i}'))
        filas = math.ceil(len(self.visibles) / self.COLS)
        cv.configure(scrollregion=(0, 0, cv.winfo_width(), 2 * pad + filas * (alto + gap)))
        if not self.visibles:
            cv.create_text(cv.winfo_width() / 2, 60, text='Ningún producto coincide con la búsqueda.',
                           fill=TENUE, font=FUENTES.base)

    def _estilo(self, i, hover=False):
        if self.productos[i] in self.sel_set:
            return CIAN2, '#7dd3fc', OSCURO, FUENTES.cod_b
        return ('#14223a' if hover else CARD2), (CIAN if hover else BORDE), \
            ('#f1f5f9' if hover else '#cbd5e1'), FUENTES.cod

    def _repintar(self, i, hover=False):
        fill, borde, fg, fuente = self._estilo(i, hover)
        self.cv.itemconfigure(f'r{i}', fill=fill, outline=borde)
        self.cv.itemconfigure(f't{i}', fill=fg, font=fuente)

    def _celda(self):
        for tag in self.cv.gettags('current'):
            if tag.startswith('c') and tag[1:].isdigit():
                return int(tag[1:])
        return None

    def _mover(self, _):
        self._hover(self._celda())

    def _hover(self, i):
        if i == self.hover:
            return
        if self.hover is not None:
            self._repintar(self.hover)
        self.hover = i
        TIP.ocultar()
        if i is not None:
            self._repintar(i, hover=True)
            TIP.programar(lambda i=i: f'{self.productos[i]}\n{self.nombres[self.productos[i]]}', 1000)

    def _click(self, _):
        i = self._celda()
        if i is None:
            return
        TIP.ocultar()
        cod = self.productos[i]
        if cod in self.sel_set:
            self.sel_set.discard(cod)
            self.sel.remove(cod)
        else:
            if len(self.sel) >= self.m:
                self.avisar(f'No se pueden elegir más de {self.m} productos')
                return
            self.sel_set.add(cod)
            self.sel.append(cod)
        self.app.sel_temp = list(self.sel)       # la selección temporal vive en la app
        self.error.configure(text='')
        self._repintar(i, hover=True)
        self.pintar_contador()
        if self.solo_sel.get():
            self.filtrar()

    def pintar_contador(self):
        k = len(self.sel)
        if k == self.m:
            self.contador.configure(text=f'{k}/{self.m} productos elegidos', bg='#052e1a',
                                    fg='#bbf7d0', highlightbackground=VERDE)
        else:
            self.contador.configure(text=f'{k}/{self.m} productos elegidos', bg='#3b0d0d',
                                    fg='#fecaca', highlightbackground=ROJO)

    def _programar_filtro(self):
        if self.job_filtro:
            self.after_cancel(self.job_filtro)
        self.job_filtro = self.after(180, self.filtrar)

    def filtrar(self):
        self.job_filtro = None
        q = self.busqueda.get().strip().lower()
        solo = self.solo_sel.get()
        self.visibles = [
            i for i, c in enumerate(self.productos)
            if (not q or q in c.lower() or q in self.nombres[c].lower())
            and (not solo or c in self.sel_set)
        ]
        self.hover = None
        self.cv.yview_moveto(0)
        self.dibujar()
        self.info.configure(text=f'{len(self.visibles)} de {len(self.productos)} productos visibles · '
                                 '10 por fila · mantenga el cursor ~1 s sobre un código para ver su nombre')

    def avisar(self, msg):
        self.aviso.configure(text=msg)
        self.aviso.place(relx=0.5, y=118, anchor='n')
        self.aviso.lift()
        if self.job_aviso:
            self.after_cancel(self.job_aviso)
        self.job_aviso = self.after(2600, self.aviso.place_forget)

    def desmarcar_todo(self):
        self.sel, self.sel_set = [], set()
        self.app.sel_temp = []
        self.pintar_contador()
        self.filtrar()

    def resortear(self):
        self.sel = random.sample(self.productos, self.m)
        self.sel_set = set(self.sel)
        self.app.sel_temp = list(self.sel)
        self.pintar_contador()
        self.filtrar()

    def aceptar(self):
        if len(self.sel) < self.m:
            self.error.configure(text=f'Primero debe de elegir {self.m} productos para continuar')
            return
        self.app.confirmar_pedido(list(self.sel))
        self.cerrar()

    def cerrar(self):
        TIP.ocultar()
        self.cv.unbind_all('<MouseWheel>')
        self.grab_release()
        self.destroy()
        self.app.refrescar()


# ------------------------------------------------------------
# Aplicación principal
# ------------------------------------------------------------

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        global FUENTES, TIP
        FUENTES = Fuentes()
        TIP = Tooltip(self)
        self.title('Picking TSP · Ruta óptima de recolección')
        self.configure(bg=BG)
        self.minsize(1180, 720)
        self._maximizar()
        self._estilos_ttk()

        self.cola = queue.Queue()
        self.ocupado = False
        self.G = None

        # estado del pedido
        self.modo = tk.StringVar(value='')
        self.m_txt = tk.StringVar(value='')
        self._silenciar_m = False
        self.m = None
        self.sel_temp = None
        self.sel_m = None
        self.pedido = None
        self.res = None
        self.bench = None
        self.vista = 'completo'
        self.lienzo_completo = None
        self.lienzo_sub = None
        self.firma_completo = None
        self.firma_sub = None

        self.pantalla_carga()
        threading.Thread(target=self._cargar, daemon=True).start()
        self.after(100, self._sondear)
        self.protocol('WM_DELETE_WINDOW', self._cerrar_app)

    # ----- ventana -----
    def _maximizar(self):
        # Tamaño de pantalla como base (por si el sistema no permite maximizar)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f'{max(1180, sw - 20)}x{max(720, sh - 80)}+0+0')
        try:
            self.state('zoomed')                 # Windows / macOS
        except tk.TclError:
            try:
                self.attributes('-zoomed', True)  # Linux
            except tk.TclError:
                pass

    def _estilos_ttk(self):
        st = ttk.Style(self)
        try:
            st.theme_use('clam')
        except tk.TclError:
            pass
        st.configure('TCombobox', fieldbackground=CAMPO, background=CARD2, foreground=TEXTO,
                     arrowcolor=TEXTO, bordercolor=BORDE, lightcolor=CAMPO, darkcolor=CAMPO,
                     selectbackground=CAMPO, selectforeground=TEXTO, padding=7)
        st.map('TCombobox', fieldbackground=[('readonly', CAMPO)], foreground=[('readonly', TEXTO)],
               selectbackground=[('readonly', CAMPO)], selectforeground=[('readonly', TEXTO)],
               bordercolor=[('focus', CIAN)], background=[('active', '#18233b')])
        self.option_add('*TCombobox*Listbox.background', CARD2)
        self.option_add('*TCombobox*Listbox.foreground', TEXTO)
        self.option_add('*TCombobox*Listbox.selectBackground', CIAN2)
        self.option_add('*TCombobox*Listbox.selectForeground', OSCURO)
        self.option_add('*TCombobox*Listbox.font', FUENTES.base)
        for nombre in ('Vertical.TScrollbar', 'Oscura.Vertical.TScrollbar'):
            st.configure(nombre, background=BORDE2, troughcolor=CAMPO, bordercolor=CAMPO,
                         arrowcolor=SUAVE, lightcolor=BORDE2, darkcolor=BORDE2, gripcount=0)
            st.map(nombre, background=[('active', '#475569'), ('pressed', CIAN2)])
        st.configure('Cian.Horizontal.TProgressbar', troughcolor=CARD2, background=CIAN,
                     bordercolor=BORDE, lightcolor=CIAN, darkcolor=CIAN2)

    # ----- carga en segundo plano -----
    def pantalla_carga(self):
        self.carga = tk.Frame(self, bg=BG)
        self.carga.place(relx=0, rely=0, relwidth=1, relheight=1)
        caja = tarjeta(self.carga, padx=40, pady=30)
        caja.place(relx=0.5, rely=0.4, anchor='center')
        tk.Label(caja, text='Cargando el almacén…', bg=CARD, fg=BLANCO, font=FUENTES.h2).pack()
        tk.Label(caja, text=f'Leyendo «{RUTA_NODOS}» y «{RUTA_ARISTAS}» y construyendo el grafo',
                 bg=CARD, fg=TENUE, font=FUENTES.peq).pack(pady=(6, 14))
        self.barra_carga = ttk.Progressbar(caja, mode='indeterminate', length=340,
                                           style='Cian.Horizontal.TProgressbar')
        self.barra_carga.pack()
        self.barra_carga.start(12)

    def _cargar(self):
        try:
            G, inicio = cargar_grafo_validado()
            self.cola.put(('cargado', (G, inicio)))
        except Exception as e:
            self.cola.put(('error_carga', f'{type(e).__name__}: {e}' if not isinstance(e, ErrorDataset) else str(e)))

    def _sondear(self):
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                getattr(self, f'_evento_{tipo}')(dato)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        self.after(80, self._sondear)

    def _evento_cargado(self, dato):
        self.G, self.inicio = dato
        self.productos = productos_disponibles(self.G)
        self.nombres = {n: self.G.nodes[n]['nombre'] for n in self.G}
        self.N = len(self.productos)
        self.barra_carga.stop()
        self.carga.destroy()
        self.construir()
        self.refrescar()
        self.mostrar_vista('completo')

    def _evento_error_carga(self, msg):
        self.barra_carga.stop()
        for w in self.carga.winfo_children():
            w.destroy()
        caja = tarjeta(self.carga, padx=40, pady=30)
        caja.place(relx=0.5, rely=0.4, anchor='center')
        tk.Label(caja, text='No se pudo construir el grafo del almacén', bg=CARD, fg='#fca5a5',
                 font=FUENTES.h2).pack()
        tk.Label(caja, text=msg, bg=CARD, fg=TEXTO, font=FUENTES.base, wraplength=520,
                 justify='center').pack(pady=(8, 16))
        Boton(caja, 'Cerrar', self.destroy).pack()

    # ----- construcción de la interfaz -----
    def construir(self):
        F = FUENTES
        self.raiz = tk.Frame(self, bg=BG, padx=18, pady=14)
        self.raiz.pack(fill='both', expand=True)

        # Encabezado
        cab = tk.Frame(self.raiz, bg=BG)
        cab.pack(fill='x')
        logo = tk.Canvas(cab, width=46, height=46, bg=BG, highlightthickness=0)
        rect_redondo(logo, 2, 2, 44, 44, 12, fill=CIAN2, outline='')
        logo.create_polygon(13, 18, 23, 12, 33, 18, 33, 30, 23, 36, 13, 30, fill='', outline=OSCURO, width=2)
        logo.create_line(13, 18, 23, 24, 33, 18, fill=OSCURO, width=2)
        logo.create_line(23, 24, 23, 36, fill=OSCURO, width=2)
        logo.pack(side='left', padx=(0, 12))
        txt = tk.Frame(cab, bg=BG)
        txt.pack(side='left')
        tk.Label(txt, text='Picking TSP · Ruta óptima de recolección', bg=BG, fg=BLANCO,
                 font=F.h1).pack(anchor='w')
        tk.Label(txt, text='Almacén modelado como grafo · A* / Dijkstra + Held-Karp o Vecino más cercano + 2-Opt',
                 bg=BG, fg=SUAVE, font=F.peq).pack(anchor='w')
        chips = tk.Frame(txt, bg=BG)
        chips.pack(anchor='w', pady=(5, 0))
        for t in (f'{self.N} productos', f'{self.G.number_of_nodes()} nodos',
                  f'{self.G.number_of_edges()} aristas', f'UMBRAL = {UMBRAL}',
                  f'LÍMITE SUBGRAFO = {LIMITE_SUBGRAFO}'):
            tk.Label(chips, text=t, bg=CARD, fg=SUAVE, font=F.mini, padx=8, pady=2,
                     highlightthickness=1, highlightbackground=BORDE).pack(side='left', padx=(0, 6))
        der = tk.Frame(cab, bg=BG)
        der.pack(side='right')
        b = Boton(der, '↻  Reiniciar', self.reiniciar, pady=7)
        b.pack(side='left', padx=(0, 8))
        con_tooltip(b, lambda: 'Limpia el pedido, la ruta y los resultados. El grafo permanece en memoria.', 600)
        b = Boton(der, '✕', self.salir, fg='#fecaca', borde='#7f1d1d', padx=14, pady=7)
        b.pack(side='left')
        con_tooltip(b, lambda: 'Finalizar la sesión', 600)

        # Fases
        self.fases_f = tk.Frame(self.raiz, bg=BG)
        self.fases_f.pack(fill='x', pady=(12, 12))
        self.fases = []
        for i, nombre in enumerate(['Input · Pedido', 'Proceso · Algoritmo', 'Output · Resultados'], 1):
            f = tk.Frame(self.fases_f, bg=CARD, highlightthickness=1, highlightbackground=BORDE,
                         padx=10, pady=5)
            f.pack(side='left')
            n = tk.Label(f, text=str(i), width=2, font=(F.sans, 9, 'bold'))
            n.pack(side='left')
            t = tk.Label(f, text=' ' + nombre, bg=CARD, font=F.negrita)
            t.pack(side='left')
            linea = None
            if i < 3:
                linea = tk.Frame(self.fases_f, bg=BORDE, height=2, width=34)
                linea.pack(side='left')
            self.fases.append((f, n, t, linea))

        # Cuerpo: panel izquierdo + panel derecho
        cuerpo = tk.Frame(self.raiz, bg=BG)
        cuerpo.pack(fill='both', expand=True)
        cuerpo.grid_columnconfigure(1, weight=1)
        cuerpo.grid_rowconfigure(0, weight=1)

        izq = tk.Frame(cuerpo, bg=BG, width=430)
        izq.grid(row=0, column=0, sticky='nsw', padx=(0, 16))
        izq.grid_propagate(False)
        izq.pack_propagate(False)
        self._panel_pedido(izq)
        self._panel_ruta(izq)

        der = tk.Frame(cuerpo, bg=BG)
        der.grid(row=0, column=1, sticky='nsew')
        self._panel_resultados(der)

    def _panel_pedido(self, master):
        F = FUENTES
        c = tarjeta(master, padx=18, pady=16)
        c.pack(fill='x')
        tk.Label(c, text='Configuración de pedido', bg=CARD, fg=BLANCO, font=F.h2).pack(anchor='w', pady=(0, 10))
        tk.Label(c, text='Seleccione una opción', bg=CARD, fg=TEXTO, font=F.base).pack(anchor='w')
        self.combo = ttk.Combobox(c, textvariable=self.modo, values=['', 'Aleatoria', 'Manual'],
                                  state='readonly', font=F.base)
        self.combo.pack(fill='x', pady=(4, 10))
        self.combo.bind('<<ComboboxSelected>>', lambda e: self.cambiar_modo())

        self.f_m = tk.Frame(c, bg=CARD)
        tk.Label(self.f_m, text='Cantidad de productos del pedido (m)', bg=CARD, fg=TEXTO,
                 font=F.base).pack(anchor='w')
        caja = tk.Frame(self.f_m, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE,
                        highlightcolor=CIAN)
        caja.pack(fill='x', pady=(4, 2))
        self.ent_m = tk.Entry(caja, textvariable=self.m_txt, bg=CAMPO, fg=TEXTO, insertbackground=TEXTO,
                              relief='flat', bd=0, font=F.base, highlightthickness=0)
        self.ent_m.pack(fill='x', ipady=8, padx=10)
        self.ent_m.bind('<Return>', lambda e: self.elegir_productos())
        self.m_txt.trace_add('write', lambda *_: self.cambio_m())
        self.err_m = tk.Label(self.f_m, text='', bg=CARD, fg='#fca5a5', font=F.peq, anchor='w')
        self.err_m.pack(fill='x', pady=(2, 6))
        self.btn_elegir = Boton(self.f_m, 'Elegir productos', self.elegir_productos, bg=CIAN2,
                                fg=OSCURO, borde=CIAN2, pady=8)
        self.btn_elegir.pack(fill='x')
        self.estado_lbl = tk.Label(self.f_m, text='', bg=CARD, font=F.peq, anchor='w', justify='left',
                                   wraplength=380, padx=10, pady=7, highlightthickness=1)
        self.chips_lbl = tk.Label(self.f_m, text='', bg=CARD, fg='#cbd5e1', font=F.cod_peq,
                                  anchor='w', justify='left', wraplength=390)
        self.hint_modo = tk.Label(c, text='Elija Aleatoria o Manual para empezar.', bg=CARD, fg=TENUE,
                                  font=F.peq)

        self.btn_calcular = Boton(c, 'Calcular mejor ruta  ▶', self.calcular, bg=VERDE2, fg=OSCURO,
                                  borde=VERDE2, pady=9)
        self.btn_calcular.pack(fill='x', side='bottom', pady=(12, 0))
        self.proceso = tk.Frame(c, bg=CARD)
        self.proceso_lbl = tk.Label(self.proceso, text='', bg=CARD, fg=CIAN, font=F.peq, anchor='w',
                                    justify='left')
        self.proceso_lbl.pack(fill='x')
        self.proceso_bar = ttk.Progressbar(self.proceso, mode='indeterminate',
                                           style='Cian.Horizontal.TProgressbar')
        self.proceso_bar.pack(fill='x', pady=(4, 0))
        self.tarjeta_pedido = c

    def _panel_ruta(self, master):
        F = FUENTES
        c = tarjeta(master, padx=18, pady=14)
        c.pack(fill='both', expand=True, pady=(14, 0))
        cab = tk.Frame(c, bg=CARD)
        cab.pack(fill='x', pady=(0, 8))
        titulo_seccion(cab, 'La mejor ruta encontrada', ROJO).pack(side='left')
        self.btn_ampliar = Boton(cab, '⤢  Ampliar', self.ampliar_ruta, padx=10, pady=4,
                                 fuente=(F.sans, 9, 'bold'))
        self.btn_ampliar.pack(side='right')
        con_tooltip(self.btn_ampliar, lambda: 'Ver la ruta en una ventana aparte con letra grande', 600)

        self.tiempos_lbl = tk.Label(c, text='', bg=CARD, fg=TENUE, font=F.mini, anchor='w',
                                    justify='left', wraplength=390)
        self.tiempos_lbl.pack(side='bottom', fill='x', pady=(6, 0))
        met = tk.Frame(c, bg=CARD)
        met.pack(side='bottom', fill='x', pady=(8, 0))
        self.met = {}
        for i, (clave, titulo, sub) in enumerate((('m', 'PRODUCTOS', 'm del pedido'),
                                                  ('costo', 'COSTO TOTAL', 'metros'),
                                                  ('metodo', 'ALGORITMO', f'UMBRAL = {UMBRAL}'))):
            met.grid_columnconfigure(i, weight=1, uniform='met')
            f = tk.Frame(met, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE, padx=10, pady=4)
            f.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 6, 0))
            tk.Label(f, text=titulo, bg=CAMPO, fg=TENUE, font=(F.sans, 7, 'bold')).pack(anchor='w')
            v = tk.Label(f, text='—', bg=CAMPO, fg=BLANCO if clave != 'costo' else AMARILLO,
                         font=(F.sans, 13, 'bold') if clave != 'metodo' else (F.sans, 10, 'bold'),
                         anchor='w', justify='left', wraplength=92)
            v.pack(anchor='w', fill='x')
            tk.Label(f, text=sub, bg=CAMPO, fg=TENUE, font=F.mini).pack(anchor='w')
            self.met[clave] = v
        caja = tk.Frame(c, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE)
        caja.pack(fill='both', expand=True)
        self.txt_ruta = self._texto_ruta(caja, escala=1.0)


    def _panel_resultados(self, master):
        F = FUENTES
        pest = tk.Frame(master, bg=BG)
        pest.pack(fill='x', pady=(0, 10))
        self.tabs = {}
        for i, (clave, texto) in enumerate((('completo', 'Grafo completo'),
                                            ('subgrafo', 'Subgrafo'),
                                            ('comparacion', 'Comparación de algoritmos'))):
            pest.grid_columnconfigure(i, weight=1, uniform='tabs')
            b = Boton(pest, texto, lambda c=clave: self.mostrar_vista(c), pady=10)
            b.grid(row=0, column=i, sticky='ew', padx=(0 if i == 0 else 8, 0))
            con_tooltip(b, lambda c=clave: self._tooltip_tab(c), 500)
            self.tabs[clave] = b

        self.area = tk.Frame(master, bg=BG)
        self.area.pack(fill='both', expand=True)
        self.area.grid_rowconfigure(0, weight=1)
        self.area.grid_columnconfigure(0, weight=1)

        # Vista: grafo completo
        self.v_completo = tk.Frame(self.area, bg=BG)
        self.v_completo.grid(row=0, column=0, sticky='nsew')
        top = tk.Frame(self.v_completo, bg=BG)
        top.pack(fill='x', pady=(0, 8))
        self.aviso_completo = tk.Label(
            top, text='⚠  Antes de calcular se muestra el grafo completo del almacén. Subgrafo y '
                      'Comparación de algoritmos se desbloquean al generar una ruta.',
            bg='#11203f', fg='#bfdbfe', font=F.peq, padx=12, pady=8, anchor='w', justify='left',
            highlightthickness=1, highlightbackground='#1e3a8a')
        self.aviso_completo.pack(side='left', fill='x', expand=True)
        Boton(top, '⤢  Abrir en ventana completa', self.abrir_ventana_completa, pady=8
              ).pack(side='right', padx=(8, 0))
        self.hueco_completo = tk.Frame(self.v_completo, bg=CARD, highlightthickness=1,
                                       highlightbackground=BORDE)
        self.hueco_completo.pack(fill='both', expand=True)
        tk.Label(self.v_completo, text='Barra de Matplotlib: ⌂ vista inicial · ← → historial · ✥ desplazar · '
                                       '🔍 zoom a rectángulo. Al acercarse (rango < 130 en x y < 300 en y) '
                                       'aparecen códigos, pesos y flechas arista por arista, como en el original.',
                 bg=BG, fg=TENUE, font=F.mini, anchor='w', justify='left', wraplength=1100
                 ).pack(fill='x', pady=(6, 0))

        # Vista: subgrafo
        self.v_sub = tk.Frame(self.area, bg=BG)
        self.v_sub.grid(row=0, column=0, sticky='nsew')
        self.sub_info = tk.Label(self.v_sub, text='', bg=BG, fg=TENUE, font=F.peq, anchor='w')
        self.sub_info.pack(fill='x', pady=(0, 8))
        self.hueco_sub = tk.Frame(self.v_sub, bg=CARD, highlightthickness=1, highlightbackground=BORDE)
        self.hueco_sub.pack(fill='both', expand=True)

        # Vista: comparación
        self.v_cmp = tk.Frame(self.area, bg=BG)
        self.v_cmp.grid(row=0, column=0, sticky='nsew')

    # ----- estado / refresco -----
    def _tooltip_tab(self, clave):
        if clave == 'completo':
            return None
        if self.res is None:
            return 'Se habilita después de calcular la ruta.'
        if clave == 'subgrafo' and self.res['m'] > LIMITE_SUBGRAFO:
            return f'No se puede seleccionar ya que hay más productos que {LIMITE_SUBGRAFO}'
        return None

    def refrescar(self):
        if self.G is None or not hasattr(self, 'combo'):
            return
        F = FUENTES
        # fases
        actual = 3 if self.res else 2 if self.pedido else 1
        for i, (f, n, t, linea) in enumerate(self.fases, 1):
            if i < actual:
                f.configure(highlightbackground='#166534')
                n.configure(text='✓', bg=VERDE2, fg=OSCURO)
                t.configure(fg='#bbf7d0')
            elif i == actual:
                f.configure(highlightbackground=CIAN)
                n.configure(text=str(i), bg=CIAN, fg=OSCURO)
                t.configure(fg='#e0f2fe')
            else:
                f.configure(highlightbackground=BORDE)
                n.configure(text=str(i), bg=BORDE, fg=SUAVE)
                t.configure(fg=TENUE)
            if linea is not None:
                linea.configure(bg=VERDE2 if i < actual else BORDE)

        # panel de pedido
        if self.modo.get():
            self.hint_modo.pack_forget()
            if not self.f_m.winfo_ismapped():
                self.f_m.pack(fill='x', before=self.btn_calcular)
        else:
            self.f_m.pack_forget()
            if not self.hint_modo.winfo_ismapped():
                self.hint_modo.pack(anchor='w', before=self.btn_calcular)
        self.estado_lbl.pack_forget()
        self.chips_lbl.pack_forget()
        if self.pedido:
            k = len(self.pedido)
            self.estado_lbl.configure(
                text=f'✔  Pedido confirmado: {k} productos  ({"≤" if k <= UMBRAL else ">"} UMBRAL → {nombre_metodo(k)})',
                bg='#062616', fg='#bbf7d0', highlightbackground='#166534')
            self.estado_lbl.pack(fill='x', pady=(10, 4))
            vis = self.pedido[:5]
            self.chips_lbl.configure(text='  '.join(vis) + (f'  +{k - 5} más' if k > 5 else ''))
            self.chips_lbl.pack(fill='x')
        elif self.sel_temp and self.m:
            self.estado_lbl.configure(
                text=f'◷  Selección temporal: {len(self.sel_temp)}/{self.m} · sin confirmar '
                     '(abra «Elegir productos» y presione «Aceptar»)',
                bg='#2a1f05', fg='#fde68a', highlightbackground='#854d0e')
            self.estado_lbl.pack(fill='x', pady=(10, 4))

        listo = bool(self.pedido) and (self.res is None or self.res['productos'] != self.pedido)
        self.btn_calcular.habilitar(listo and not self.ocupado)
        self.btn_elegir.habilitar(not self.ocupado)

        # pestañas
        hay = self.res is not None
        sub_ok = hay and self.res['m'] <= LIMITE_SUBGRAFO
        if (self.vista == 'subgrafo' and not sub_ok) or (self.vista == 'comparacion' and not hay):
            self.vista = 'completo'
        for clave, b in self.tabs.items():
            activo = clave == 'completo' or (clave == 'subgrafo' and sub_ok) or (clave == 'comparacion' and hay)
            nombre = {'completo': 'Grafo completo', 'subgrafo': 'Subgrafo',
                      'comparacion': 'Comparación de algoritmos'}[clave]
            b.configure(text=nombre if activo else f'⊘  {nombre}')
            if clave == self.vista:
                b.estilo('#0f2a40', '#e0f2fe', CIAN)
            else:
                b.estilo(CARD2, TEXTO, BORDE)
            b.habilitar(activo)

        # ruta y métricas
        self._pintar_ruta()
        if self.res:
            r = self.res
            self.met['m'].configure(text=str(r['m']))
            self.met['costo'].configure(text=f'{r["costo"]:.2f}')
            self.met['metodo'].configure(text=r['metodo'])
            t = r['tiempos']
            self.tiempos_lbl.configure(
                text=f'Tiempo de cálculo (una ejecución): matriz {t["matriz"] * 1000:.1f} ms · '
                     f'TSP {t["tsp"] * 1000:.1f} ms · recorrido físico {t["recorrido"] * 1000:.1f} ms · '
                     f'total {t["total"] * 1000:.1f} ms')
        else:
            for v in self.met.values():
                v.configure(text='—')
            self.tiempos_lbl.configure(text='')
        self.aviso_completo.configure(
            text='⚠  Antes de calcular se muestra el grafo completo del almacén. Subgrafo y '
                 'Comparación de algoritmos se desbloquean al generar una ruta.' if not hay else
                 f'Solución completa · {r["m"]} productos · {r["metodo"]} · costo {r["costo"]:.2f} m',
            bg='#11203f' if not hay else '#062616', fg='#bfdbfe' if not hay else '#bbf7d0',
            highlightbackground='#1e3a8a' if not hay else '#166534')

    def _texto_ruta(self, master, escala=1.0):
        """Caja de texto de la ruta: códigos grandes, flechas unidas a su
        elemento (espacio no separable) y salto de línea automático."""
        F = FUENTES
        t = lambda v: max(1, round(v * escala))
        T = tk.Text(master, bg=CAMPO, fg=TEXTO, relief='flat', bd=0, wrap='word',
                    font=(F.mono, t(14)), padx=t(12), pady=t(10), spacing1=t(4), spacing3=t(4),
                    height=6, cursor='arrow', highlightthickness=0)
        sb = ttk.Scrollbar(master, orient='vertical', command=T.yview, style='Oscura.Vertical.TScrollbar')
        T.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        T.pack(side='left', fill='both', expand=True)
        T.tag_configure('ini', foreground=VERDE, font=(F.sans, t(14), 'bold'))
        T.tag_configure('cod', foreground='#7dd3fc', font=(F.mono, t(14), 'bold'))
        T.tag_configure('sup', foreground='#f87171', font=(F.sans, t(9), 'bold'), offset=t(8))
        T.tag_configure('flecha', foreground=ROJO, font=(F.sans, t(15), 'bold'))
        T.tag_configure('nota', foreground=TENUE, font=(F.sans, t(10)))
        T.tag_configure('hover', background='#173254')
        return T

    def _escribir_ruta(self, T):
        T.configure(state='normal')
        T.delete('1.0', 'end')
        for tag in T.tag_names():
            if tag.startswith('n') and tag[1:].isdigit():
                T.tag_delete(tag)
        if not self.res:
            T.insert('end', 'Aquí aparecerá la secuencia INICIO → … → INICIO calculada por el algoritmo.', 'nota')
        else:
            et = self.res['etiquetas']
            for i, e in enumerate(et):
                ult = i == len(et) - 1
                tag = f'n{i}'
                if i == 0 or ult:
                    T.insert('end', 'INICIO', ('ini', tag))
                else:
                    T.insert('end', e, ('cod', tag))
                    T.insert('end', str(i), ('sup', tag))
                if not ult:
                    # espacio no separable: la flecha queda pegada a su elemento
                    T.insert('end', '\u00a0→ ', 'flecha')
                T.tag_bind(tag, '<Enter>', lambda ev, T=T, i=i, tag=tag: self._hover_ruta(T, i, tag))
                T.tag_bind(tag, '<Leave>', lambda ev, T=T: self._salir_ruta(T))
        T.configure(state='disabled')

    def _pintar_ruta(self):
        self._escribir_ruta(self.txt_ruta)
        self.btn_ampliar.habilitar(self.res is not None)
        v = getattr(self, 'ventana_ruta', None)
        if v is not None and v.winfo_exists():
            if self.res is None:
                v.destroy()
            else:
                self._escribir_ruta(v.texto)
                v.titulo.configure(text=self._resumen_ruta())

    def _resumen_ruta(self):
        r = self.res
        return f'{r["m"]} productos · {r["metodo"]} · costo total {r["costo"]:.2f} m'

    def ampliar_ruta(self):
        if not self.res:
            return
        v = getattr(self, 'ventana_ruta', None)
        if v is not None and v.winfo_exists():
            v.lift()
            return
        v = tk.Toplevel(self)
        v.title('La mejor ruta encontrada')
        v.configure(bg=CARD)
        v.geometry(f'{min(1100, self.winfo_screenwidth() - 80)}x{min(640, self.winfo_screenheight() - 120)}+60+60')
        cuerpo = tk.Frame(v, bg=CARD, padx=22, pady=18)
        cuerpo.pack(fill='both', expand=True)
        titulo_seccion(cuerpo, 'La mejor ruta encontrada', ROJO).pack(anchor='w')
        v.titulo = tk.Label(cuerpo, text=self._resumen_ruta(), bg=CARD, fg=BLANCO,
                            font=(FUENTES.sans, 13, 'bold'))
        v.titulo.pack(anchor='w', pady=(4, 12))
        caja = tk.Frame(cuerpo, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE)
        caja.pack(fill='both', expand=True)
        v.texto = self._texto_ruta(caja, escala=1.45)
        self._escribir_ruta(v.texto)
        self.ventana_ruta = v

    def _hover_ruta(self, T, i, tag):
        T.tag_add('hover', f'{tag}.first', f'{tag}.last')
        et = self.res['etiquetas']
        if i == 0 or i == len(et) - 1:
            texto = f'INICIO (nodo {self.inicio})\nDespacho: {"punto de partida" if i == 0 else "regreso final"}'
        else:
            texto = f'Código: {et[i]}\nNombre: {self.nombres.get(et[i], "")}\nOrden de visita: {i}'
        TIP.programar(lambda: texto, 1000)

    def _salir_ruta(self, T):
        T.tag_remove('hover', '1.0', 'end')
        TIP.ocultar()

    # ----- acciones del pedido -----
    def _limpiar_resultados(self):
        self.res = None
        self.bench = None
        self.vista = 'completo'

    def cambiar_modo(self):
        """Cambiar de modalidad limpia m y las selecciones del pedido anterior."""
        self._silenciar_m = True
        self.m_txt.set('')
        self._silenciar_m = False
        self.err_m.configure(text='')
        self.m = self.sel_temp = self.sel_m = self.pedido = None
        self._limpiar_resultados()
        self.refrescar()
        self.mostrar_vista('completo')

    def _validar_m(self, texto):
        t = (texto or '').strip()
        if t.isdigit() and 1 <= int(t) <= self.N:
            return int(t)
        return None

    def cambio_m(self):
        if self._silenciar_m:
            return
        t = self.m_txt.get().strip()
        self.err_m.configure(text=f'Solo se pueden registrar entre 1 a {self.N} productos'
                             if t and self._validar_m(t) is None else '')
        if self.pedido is not None and t != str(len(self.pedido)):
            self.pedido = None
            self._limpiar_resultados()
            self.refrescar()
            self.mostrar_vista('completo')

    def elegir_productos(self):
        if self.ocupado:
            return
        m = self._validar_m(self.m_txt.get())
        if m is None:
            self.err_m.configure(text=f'Solo se pueden registrar entre 1 a {self.N} productos')
            return
        self.m = m
        if self.sel_temp is None or self.sel_m != m:
            if self.modo.get() == 'Aleatoria':
                self.sel_temp = random.sample(self.productos, m)     # primera apertura
            else:
                previa = self.sel_temp or []
                self.sel_temp = previa if len(previa) <= m else []
            self.sel_m = m
        SelectorProductos(self)

    def confirmar_pedido(self, productos):
        if productos != self.pedido:
            self._limpiar_resultados()
        self.pedido = productos
        self.refrescar()
        self.mostrar_vista('completo')

    def calcular(self):
        if self.ocupado or not self.pedido:
            return
        self.ocupado = True
        pedido = list(self.pedido)
        self.proceso.pack(fill='x', pady=(12, 0), before=self.btn_calcular)
        self.proceso_bar.start(12)
        self.proceso_lbl.configure(text='Iniciando…')
        self.refrescar()
        etapas = {
            'matriz': ('Construyendo la matriz de distancias',
                       'A* entre todos los pares' if len(pedido) <= UMBRAL else 'un Dijkstra por punto (SciPy CSR)'),
            'tsp': ('Resolviendo el TSP', 'Held-Karp (DP + bitmasking) + backtracking'
                    if len(pedido) <= UMBRAL else 'Vecino más cercano + 2-Opt'),
            'recorrido': ('Reconstruyendo el recorrido físico', 'caminos A* de cada tramo'),
        }

        def trabajo():
            try:
                res = resolver_pedido(self.G, self.inicio, pedido,
                                      lambda e: self.cola.put(('etapa', etapas[e])))
                self.cola.put(('resuelto', res))
            except Exception as e:
                self.cola.put(('fallo', f'{type(e).__name__}: {e}'))

        threading.Thread(target=trabajo, daemon=True).start()

    def _evento_etapa(self, dato):
        titulo, detalle = dato
        self.proceso_lbl.configure(text=f'{titulo}…  ·  {detalle}')

    def _evento_resuelto(self, res):
        self.ocupado = False
        self.proceso_bar.stop()
        self.proceso.pack_forget()
        if res['productos'] != self.pedido:      # se reinició mientras calculaba
            self.refrescar()
            return
        self.res = res
        self.bench = None
        self.vista = 'completo'
        self.refrescar()
        self.proceso_lbl.configure(text='Dibujando…')
        self.mostrar_vista('completo')

    def _evento_fallo(self, msg):
        self.ocupado = False
        self.proceso_bar.stop()
        self.proceso.pack_forget()
        self.refrescar()
        messagebox.showerror('Error', msg, parent=self)

    def reiniciar(self):
        if self.G is None:
            return
        self.modo.set('')
        self._silenciar_m = True
        self.m_txt.set('')
        self._silenciar_m = False
        self.err_m.configure(text='')
        self.m = self.sel_temp = self.sel_m = self.pedido = None
        self._limpiar_resultados()
        self.refrescar()
        self.mostrar_vista('completo')

    def salir(self):
        TIP.ocultar()
        plt_cerrar = [self.lienzo_completo, self.lienzo_sub]
        for l in plt_cerrar:
            if l is not None:
                l.destruir()
        self.raiz.destroy()
        fin = tk.Frame(self, bg=BG)
        fin.pack(fill='both', expand=True)
        caja = tk.Frame(fin, bg=BG)
        caja.place(relx=0.5, rely=0.42, anchor='center')
        tk.Label(caja, text='Sesión finalizada', bg=BG, fg=BLANCO, font=(FUENTES.sans, 28, 'bold')).pack()
        tk.Label(caja, text='Puede cerrar esta ventana.', bg=BG, fg=TENUE, font=FUENTES.base).pack(pady=(8, 18))
        Boton(caja, 'Cerrar ventana', self.destroy, pady=8).pack()

    def _cerrar_app(self):
        TIP.ocultar()
        self.quit()
        self.destroy()

    # ----- vistas -----
    def mostrar_vista(self, clave):
        if self.G is None:
            return
        hay = self.res is not None
        if clave == 'subgrafo' and not (hay and self.res['m'] <= LIMITE_SUBGRAFO):
            return
        if clave == 'comparacion' and not hay:
            return
        self.vista = clave
        self.refrescar()
        if clave == 'completo':
            self.v_completo.tkraise()
            self._asegurar_completo()
        elif clave == 'subgrafo':
            self.v_sub.tkraise()
            self._asegurar_subgrafo()
        else:
            self.v_cmp.tkraise()
            self._pintar_comparacion()

    def _figura_completa(self):
        r = self.res
        if r:
            return dibujar(self.G, self.inicio, r['orden_nodos'], r['recorrido'],
                           titulo='Plano Topológico del Almacén - Solución completa',
                           costo=r['costo'], metodo=r['metodo'])
        return dibujar(self.G, self.inicio, [], [])

    def _asegurar_completo(self):
        firma = self.res['firma'] + str(self.res['costo']) if self.res else 'base'
        if self.firma_completo == firma and self.lienzo_completo is not None:
            return
        self.config(cursor='watch')
        self.update_idletasks()
        if self.lienzo_completo is not None:
            self.lienzo_completo.destruir()
        self.lienzo_completo = LienzoMatplotlib(self.hueco_completo, self._figura_completa())
        self.lienzo_completo.pack(fill='both', expand=True)
        self.firma_completo = firma
        self.config(cursor='')

    def abrir_ventana_completa(self):
        """Como el plt.show() original: ventana aparte de 15 x 9.5 pulgadas."""
        w = tk.Toplevel(self)
        w.title('Plano Topológico del Almacén')
        w.configure(bg=CARD)
        w.geometry(f'{min(1500, self.winfo_screenwidth() - 40)}x{min(1010, self.winfo_screenheight() - 80)}+20+20')
        self.config(cursor='watch')
        self.update_idletasks()
        lienzo = LienzoMatplotlib(w, self._figura_completa())
        lienzo.pack(fill='both', expand=True)
        self.config(cursor='')

    def _asegurar_subgrafo(self):
        r = self.res
        firma = r['firma'] + str(r['costo'])
        self.sub_info.configure(text=f'Nodos: INICIO + {r["m"]} productos · aristas: los {r["m"] + 1} tramos '
                                     'consecutivos de la solución, dibujados siguiendo el recorrido físico real.')
        if self.firma_sub == firma and self.lienzo_sub is not None:
            return
        self.config(cursor='watch')
        self.update_idletasks()
        if self.lienzo_sub is not None:
            self.lienzo_sub.destruir()
        H = construir_subgrafo(self.G, r['puntos'], r['D'], r['secuencia'])
        fig = dibujar_subgrafo(self.G, H, r['orden_nodos'], r['recorrido'], r['costo'], r['metodo'])
        self.lienzo_sub = LienzoMatplotlib(self.hueco_sub, fig)
        self.lienzo_sub.pack(fill='both', expand=True)
        self.firma_sub = firma
        self.config(cursor='')

    # ----- comparación de algoritmos -----
    def _pintar_comparacion(self):
        F = FUENTES
        for w in self.v_cmp.winfo_children():
            w.destroy()
        r = self.res
        m = r['m']
        limite = max(UMBRAL, LIMITE_HELD_KARP_BENCHMARK)
        b = self.bench
        if b is not None and (b['firma'] != r['firma'] or b['limite'] != limite):
            b = self.bench = None

        cab = tk.Frame(self.v_cmp, bg=BG)
        cab.pack(fill='x', pady=(4, 14))
        t = tk.Frame(cab, bg=BG)
        t.pack(side='left')
        tk.Label(t, text='A* + Held-Karp + Backtracking', bg=BG, fg=NARANJA, font=F.h2).pack(side='left')
        tk.Label(t, text='  vs  ', bg=BG, fg='#475569', font=F.negrita).pack(side='left')
        tk.Label(t, text='Dijkstra + Vecino más cercano + 2-Opt', bg=BG, fg=CIAN, font=F.h2).pack(side='left')
        self.btn_bench = Boton(cab, '▶  Ejecutar benchmark' if b is None else '↻  Volver a ejecutar',
                               self.ejecutar_benchmark, bg=NARANJA2, fg=OSCURO, borde=NARANJA2, padx=22, pady=10)
        self.btn_bench.pack(side='right')
        self.btn_bench.habilitar(not getattr(self, 'bench_en_curso', False))

        self.bench_prog = tk.Frame(self.v_cmp, bg=BG)
        self.bench_lbl = tk.Label(self.bench_prog, text='', bg=BG, fg=CIAN, font=F.peq, anchor='w')
        self.bench_lbl.pack(fill='x')
        self.bench_bar = ttk.Progressbar(self.bench_prog, mode='determinate', maximum=1.0,
                                         style='Cian.Horizontal.TProgressbar')
        self.bench_bar.pack(fill='x', pady=(4, 0))
        if getattr(self, 'bench_en_curso', False):
            self.bench_prog.pack(fill='x', pady=(0, 12))

        if b is None:
            if m > UMBRAL and hk_ejecutable_en_benchmark(m):
                espera = ('Held-Karp se ejecutará solo para la comparación'
                          + (' y puede tardar varios minutos (≈ 6 min con m = 24; ≈ 15 min con m = 25).' if m >= 24 else
                             ' y puede tardar unos minutos (≈ 1 min con m = 22; ≈ 3 min con m = 23).' if m >= 22 else
                             ' y puede tardar unos segundos.' if m >= 19 else '.'))
                if m >= 22:
                    espera += f'\nMemoria estimada de Held-Karp: ≈ {memoria_hk_estimada(m) / 1024 ** 3:.1f} GB.'
            elif not hk_ejecutable_en_benchmark(m):
                espera = f'Con m > {limite} solo se mide la heurística: Held-Karp sería inviable.'
            else:
                espera = ''
            vacio = tk.Frame(self.v_cmp, bg=BG, highlightthickness=1, highlightbackground=BORDE2)
            vacio.pack(fill='x', pady=(6, 0))
            tk.Label(vacio, text=f'Presione «▶ Ejecutar benchmark» para medir ambos enfoques con el pedido actual (m = {m}).'
                                 + (f'\n{espera}' if espera else ''),
                     bg=BG, fg=TENUE, font=F.base, pady=34, justify='center').pack(fill='x')
            return

        ex, he = b[EXACTO], b[HEURISTICO]
        fila = tk.Frame(self.v_cmp, bg=BG)
        fila.pack(fill='x', anchor='n')
        fila.grid_columnconfigure(0, weight=19)
        fila.grid_columnconfigure(1, weight=10, minsize=370)
        self._tabla_benchmark(fila, m, ex, he, limite).grid(row=0, column=0, sticky='new', padx=(0, 16))
        self._tarjeta_gap(fila, m, ex, he, limite).grid(row=0, column=1, sticky='new')

    def _tabla_benchmark(self, master, m, ex, he, limite):
        F = FUENTES
        cont = tk.Frame(master, bg=BG)
        tabla = tk.Frame(cont, bg=BORDE, padx=1, pady=1)
        tabla.pack(fill='x')
        for c, w in enumerate((10, 19, 19)):
            tabla.grid_columnconfigure(c, weight=w, uniform='bm')

        def celda(f, c, texto, fg=TEXTO, fuente=None, bg=CAMPO, ancla='w', pady=12):
            lbl = tk.Label(tabla, text=texto, bg=bg, fg=fg, font=fuente or F.base, anchor=ancla,
                           justify='left', padx=14, pady=pady, wraplength=300)
            lbl.grid(row=f, column=c, sticky='nsew', padx=(0, 1) if c < 2 else 0, pady=(0, 1))
            return lbl

        # encabezado con franja de color
        celda(0, 0, '', bg=CARD2)
        for c, (txt, sub, color) in enumerate((('A* + Held-Karp + Backtracking', 'ÓPTIMO', NARANJA2),
                                               ('Dijkstra + Vecino más cercano + 2-Opt', 'HEURÍSTICO', CIAN2)), 1):
            h = tk.Frame(tabla, bg=CARD2)
            h.grid(row=0, column=c, sticky='nsew', padx=(0, 1) if c < 2 else 0, pady=(0, 1))
            tk.Frame(h, bg=color, height=3).pack(fill='x')
            tk.Label(h, text=txt, bg=CARD2, fg=BLANCO, font=F.negrita, anchor='w', padx=14,
                     wraplength=300, justify='left').pack(fill='x', pady=(10, 0))
            tk.Label(h, text=sub, bg=CARD2, fg=TENUE, font=(F.sans, 8, 'bold'), anchor='w',
                     padx=14).pack(fill='x', pady=(0, 10))

        def mejor(a, b):
            if a is None or b is None or abs(a - b) < 1e-9:
                return False, False
            return a < b, b < a

        t_ex = ex['tiempo'] if ex else None
        mem_ex = ex['memoria'] if ex else None
        d_ex = ex['costo'] if ex else None
        mt, mm, md = mejor(t_ex, he['tiempo']), mejor(mem_ex, he['memoria']), mejor(d_ex, he['costo'])

        def memtxt(bts):
            if bts < 1024:
                return f'{bts} B'
            if bts < 1024 ** 2:
                return f'{bts / 1024:,.1f} KB'
            if bts < 1024 ** 3:
                return f'{bts / 1024 ** 2:,.2f} MB'
            return f'{bts / 1024 ** 3:,.2f} GB'

        filas = [
            ('Complejidad temporal', 'O(m²·(V+E)·log V + m²·2ᵐ)', 'O(m·(V+E)·log V + k·m²)', None),
            ('Complejidad espacial', 'O(V+E + m²·V + m·2ᵐ)', 'O(V+E + m·V + m²)', None),
            ('Tiempo total', f'{t_ex * 1000:,.2f} ms' if ex else None, f'{he["tiempo"] * 1000:,.2f} ms', mt),
            ('Memoria', memtxt(mem_ex) if ex else None, memtxt(he['memoria']), mm),
            ('Distancia total', f'{d_ex:,.2f} m' if ex else None, f'{he["costo"]:,.2f} m', md),
        ]
        for f, (nombre, a, bb, mej) in enumerate(filas, 1):
            celda(f, 0, nombre, fg=SUAVE, fuente=F.negrita)
            for c, val in ((1, a), (2, bb)):
                if mej is None:
                    celda(f, c, val, fuente=F.cod_peq, fg='#cbd5e1')
                elif val is None:
                    celda(f, c, 'No disponible', fg=TENUE, fuente=(F.sans, 10, 'italic'))
                else:
                    es_mejor = mej[c - 1]
                    celda(f, c, val + ('  ●' if es_mejor else ''), fg='#86efac' if es_mejor else BLANCO,
                          fuente=(F.sans, 11, 'bold'))
        if ex and m > UMBRAL:
            nota = f' · Held-Karp se ejecutó solo para esta comparación (la ruta usa Voraz + 2-Opt porque m > UMBRAL = {UMBRAL})'
        elif not ex:
            nota = f' · Held-Karp no se ejecuta porque m > {limite}'
        else:
            nota = ''
        tk.Label(cont, text=f'm = {m} productos · mismo pedido y mismo despacho · tiempo: mediana de '
                            f'{REPETICIONES_BENCHMARK} ejecuciones · memoria: pico medido con tracemalloc' + nota,
                 bg=BG, fg=TENUE, font=F.mini, anchor='w', justify='left', wraplength=700).pack(fill='x', pady=(8, 0))
        return cont

    def _tarjeta_gap(self, master, m, ex, he, limite):
        F = FUENTES
        fondo = '#141b2a'
        c = tk.Frame(master, bg=fondo, highlightthickness=1, highlightbackground=BORDE2, padx=18, pady=16)
        tk.Label(c, text='GAP DE LA HEURÍSTICA', bg=fondo, fg=SUAVE, font=(F.sans, 8, 'bold')).pack(anchor='w')
        if ex:
            d_ex, d_he = ex['costo'], he['costo']
            gap = (d_he - d_ex) / d_ex * 100 if d_ex else 0.0
            tk.Label(c, text=f'{gap:.2f} %', bg=fondo, fg=AMARILLO, font=F.grande).pack(anchor='w', pady=(2, 6))
        else:
            tk.Label(c, text='No disponible', bg=fondo, fg=TENUE, font=(F.sans, 17, 'bold')).pack(anchor='w', pady=(4, 8))

        # Fórmula con mathtext de Matplotlib
        alto = 1.5 if ex else 0.8
        fig = Figure(figsize=(3.25, alto), dpi=100, facecolor=CAMPO)
        fig.text(0.5, 0.74 if ex else 0.5,
                 r'$\mathrm{GAP}=\dfrac{D_{\mathrm{CERCANA}}-D_{\mathrm{EXACTA}}}{D_{\mathrm{EXACTA}}}\times 100$',
                 ha='center', va='center', color=TEXTO, fontsize=11.5)
        if ex:
            fig.text(0.5, 0.24,
                     rf'$=\dfrac{{{d_he:.2f}-{d_ex:.2f}}}{{{d_ex:.2f}}}\times 100={gap:.2f}\,\%$',
                     ha='center', va='center', color='#cbd5e1', fontsize=10.5)
        marco = tk.Frame(c, bg=CAMPO, highlightthickness=1, highlightbackground=BORDE)
        marco.pack(fill='x', pady=(0, 10))
        lienzo = FigureCanvasTkAgg(fig, master=marco)
        lienzo.draw()
        lienzo.get_tk_widget().configure(bg=CAMPO, highlightthickness=0)
        lienzo.get_tk_widget().pack(pady=4)
        c._lienzo_formula = lienzo   # mantener la referencia

        if ex:
            dif = he['costo'] - ex['costo']
            lectura = ('La heurística encontró la misma distancia óptima.' if abs(dif) < 1e-9 else
                       f'La heurística recorre {dif:,.2f} m más que la ruta óptima de Held-Karp.')
        else:
            mem = memoria_hk_estimada(m)
            mem_txt = (f'unos {mem / 1024 ** 3:,.1f} GB de memoria' if mem < 1024 ** 5
                       else 'una cantidad inviable de memoria')
            lectura = (f'Se necesita la distancia óptima de Held-Karp, que solo se calcula hasta m = {limite}. '
                       f'Con m = {m} necesitaría {mem_txt} (se duplica con cada producto).')
        tk.Label(c, text=lectura, bg=fondo, fg='#cbd5e1', font=F.base, wraplength=330,
                 justify='left', anchor='w').pack(fill='x')
        return c

    def ejecutar_benchmark(self):
        if getattr(self, 'bench_en_curso', False) or not self.res:
            return
        self.bench_en_curso = True
        self.btn_bench.habilitar(False)
        self.bench_prog.pack(fill='x', pady=(0, 12), after=self.btn_bench.master)
        self.bench_bar['value'] = 0
        self.bench_lbl.configure(text='Ejecutando benchmark…')
        productos = list(self.res['productos'])
        nombres = {EXACTO: 'A* + Held-Karp', HEURISTICO: 'Dijkstra + VMC + 2-Opt', None: 'Listo'}

        def progreso(hecho, total, enf, detalle):
            self.cola.put(('bench_prog', (hecho / total, f'{nombres[enf]} · {detalle}')))

        def trabajo():
            try:
                b = ejecutar_benchmark(self.G, self.inicio, productos, progreso)
                self.cola.put(('bench_fin', b))
            except MemoryError:
                self.cola.put(('bench_error', 'No hay memoria suficiente para Held-Karp con este m. '
                                              'Reduzca LIMITE_HELD_KARP_BENCHMARK.'))
            except Exception as e:
                self.cola.put(('bench_error', f'{type(e).__name__}: {e}'))

        threading.Thread(target=trabajo, daemon=True).start()

    def _evento_bench_prog(self, dato):
        frac, texto = dato
        try:
            self.bench_bar['value'] = frac
            self.bench_lbl.configure(text=texto)
        except tk.TclError:
            pass

    def _evento_bench_fin(self, b):
        self.bench_en_curso = False
        if self.res is not None and b['firma'] == self.res['firma']:
            self.bench = b
        if self.vista == 'comparacion' and self.res is not None:
            self._pintar_comparacion()

    def _evento_bench_error(self, msg):
        self.bench_en_curso = False
        if self.vista == 'comparacion' and self.res is not None:
            self._pintar_comparacion()
        messagebox.showerror('Benchmark', msg, parent=self)


FUENTES = None
TIP = None


def main():
    if sys.platform.startswith('win'):
        try:  # nitidez en pantallas con escalado
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = App()
    app.mainloop()


if __name__ == '__main__':
    main()
