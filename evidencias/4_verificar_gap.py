"""P4. Calidad de la heurística: GAP del vecino más cercano y de vecino + 2-Opt frente al óptimo de Held-Karp.
GAP = (D_cercana - D_exacta) / D_exacta * 100   (~1 min)"""
from _comun import *

G, ini, prods = cargar(); filas = []; ms, m1, x1, m2, x2 = [], [], [], [], []
optimos = pedidos = 0
for m, pruebas in ((5, 40), (8, 40), (10, 40), (12, 40), (14, 30), (16, 30), (18, 15), (20, 8)):
    avance(f'm = {m}: {pruebas} pedidos')
    g1, g2 = [], []
    for k in range(pruebas):
        D, _ = P.matriz_distancias(G, [ini] + pedido(prods, m, 7000 + 100 * m + k), umbral=0)
        opt, _ = P.held_karp(D)
        nn = P.vecino_mas_cercano(D)
        g1.append((P.costo_ruta(D, nn) - opt) / opt * 100)
        g2.append((P.costo_ruta(D, P.dos_opt(D, nn)) - opt) / opt * 100)
    n_opt = sum(g < 1e-9 for g in g2); optimos += n_opt; pedidos += pruebas
    ms.append(m); m1.append(statistics.mean(g1)); x1.append(max(g1)); m2.append(statistics.mean(g2)); x2.append(max(g2))
    filas.append((m, pruebas, f'{m1[-1]:.2f} %', f'{x1[-1]:.2f} %', f'{m2[-1]:.2f} %', f'{x2[-1]:.2f} %', f'{n_opt}/{pruebas}'))

fig, (ax,), ax_t = ventana('P4 · Calidad de la heurística (GAP frente al óptimo)',
                           'GAP = (D_cercana − D_exacta) / D_exacta × 100.  Barras: GAP medio.  Rombos: GAP máximo.')
x = np.arange(len(ms)); w = 0.38
ax.bar(x - w/2, m1, w, color=GRIS, label='Vecino más cercano (medio)')
ax.bar(x + w/2, m2, w, color=HEU, label='Vecino + 2-Opt (medio)')
ax.scatter(x - w/2, x1, marker='D', color='#64748b', s=22, zorder=3, label='máximo')
ax.scatter(x + w/2, x2, marker='D', color=HEU, s=22, zorder=3)
for xi, v in zip(x, m2):
    ax.text(xi + w/2, v + 0.3, f'{v:.2f}', ha='center', fontsize=8, color=TXT)
ax.set_xticks(x); ax.set_xticklabels([f'm={m}' for m in ms]); ax.set_ylabel('GAP (%)')
ax.set_ylim(0, max(x1) * 1.3); ax.legend(frameon=False, ncol=3, loc='upper left')
tabla(ax_t, ('m', 'pedidos', 'GAP voraz medio', 'GAP voraz máx.', 'GAP con 2-Opt medio', 'GAP con 2-Opt máx.', 'óptimos encontrados'), filas)
veredicto(fig, f'GAP medio con 2-Opt ≤ {max(m2):.2f} %  ·  óptimo en {optimos}/{pedidos} pedidos', max(m2) <= 2)
mostrar(fig, 'P4_gap')
