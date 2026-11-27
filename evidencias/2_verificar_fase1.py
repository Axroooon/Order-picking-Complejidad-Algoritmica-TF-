"""P2. Fase 1: A* entre todos los pares vs Dijkstra uno-a-todos (SciPy).
Comprueba que ambas matrices D son idénticas y muestra el cuello de botella (~30 s)."""
from _comun import *

G, ini, prods = cargar()
pos = nx.get_node_attributes(G, 'pos'); h = lambda u, v: math.dist(pos[u], pos[v])
avance('Consulta de un solo par: A* vs Dijkstra (300 pares)')
random.seed(1); pares = [tuple(random.sample(prods, 2)) for _ in range(300)]
ra, rd = [], []
for a, b in pares:
    c = {'n': 0}
    def w(u, v, d): c['n'] += 1; return d['weight']
    nx.astar_path_length(G, a, b, heuristic=h, weight=w); ra.append(c['n']); c['n'] = 0
    nx.dijkstra_path_length(G, a, b, weight=w); rd.append(c['n'])
filas = []; ms, ta_l, td_l, iguales = [], [], [], True
for m in (5, 10, 16, 30, 50, 100, 200):
    avance(f'Matriz D con m = {m}')
    puntos = [ini] + pedido(prods, m, 100 + m)
    Da, _ = P.matriz_distancias(G, puntos, umbral=m)       # fuerza A*
    Dd, _ = P.matriz_distancias(G, puntos, umbral=0)       # fuerza Dijkstra
    ta = mediana_tiempo(lambda: P.matriz_distancias(G, puntos, umbral=m), 1 if m >= 100 else 3)
    td = mediana_tiempo(lambda: P.matriz_distancias(G, puntos, umbral=0))
    dif = float(np.abs(Da - Dd).max()); iguales &= dif < 1e-6
    por_busqueda = ta / (m * (m + 1) / 2)
    ms.append(m); ta_l.append(ta * 1e3); td_l.append(td * 1e3)
    filas.append((m, f'{m * (m + 1) // 2:,}', m + 1, f'{ta*1e3:.1f} ms', f'{td*1e3:.1f} ms', f'{dif:.1e}'))
est_m, est_a, est_d = [], [], []
for m in (1000, 1500):
    avance(f'Matriz D con m = {m} (solo Dijkstra; A* se estima)')
    puntos = [ini] + pedido(prods, m, 100 + m)
    td = mediana_tiempo(lambda: P.matriz_distancias(G, puntos, umbral=0), 3)
    est_m.append(m); est_a.append(por_busqueda * m * (m + 1) / 2 * 1e3); est_d.append(td * 1e3)
    filas.append((m, f'{m * (m + 1) // 2:,}', m + 1, f'≈ {por_busqueda * m * (m + 1) / 2:.0f} s (est.)', f'{td*1e3:.0f} ms', '—'))

fig, (ax1, ax2), ax_t = ventana('P2 · Fase 1: A* entre todos los pares vs Dijkstra uno-a-todos',
                                'A* necesita m(m+1)/2 búsquedas; Dijkstra uno-a-todos solo m+1. '
                                'La columna «diferencia máx.» comprueba que ambas matrices D son idénticas.', n_graficos=2)
ax1.plot(ms, ta_l, color=EXA, lw=2, marker='o', label='A* todos los pares (medido)')
ax1.plot([ms[-1]] + est_m, [ta_l[-1]] + est_a, color=EXA, lw=1.6, ls='--', label='A* (estimado)')
ax1.plot(ms + est_m, td_l + est_d, color=HEU, lw=2, marker='o', label='Dijkstra SciPy (medido)')
ax1.axvline(P.UMBRAL, color=GRIS, ls=':'); ax1.text(P.UMBRAL * 1.08, td_l[0], f'UMBRAL = {P.UMBRAL}', fontsize=8, color='#64748b')
ax1.set_xscale('log'); ax1.set_yscale('log'); ax1.set_xlabel('m (escala log)'); ax1.set_ylabel('construir D (ms, escala log)')
ax1.set_title('Tiempo para construir la matriz D', fontsize=10, loc='left'); ax1.legend(frameon=False, fontsize=8)
ax2.bar(['A*', 'Dijkstra'], [statistics.mean(ra), statistics.mean(rd)], color=[EXA, HEU], width=0.55)
for x, v in enumerate([statistics.mean(ra), statistics.mean(rd)]):
    ax2.text(x, v, f'{v:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=TXT)
ax2.set_ylabel('aristas relajadas por consulta (media)')
ax2.set_title(f'Una consulta punto a punto (300 pares): A* explora {statistics.mean(rd)/statistics.mean(ra):.1f}× menos',
              fontsize=10, loc='left')
tabla(ax_t, ('m', 'búsquedas A*', 'búsquedas Dijkstra', 'A* (todos los pares)', 'Dijkstra (SciPy)', 'diferencia máx. en D'), filas)
veredicto(fig, 'Matriz D de A* = matriz D de Dijkstra' if iguales else 'Las matrices D difieren', iguales)
mostrar(fig, 'P2_fase1')
