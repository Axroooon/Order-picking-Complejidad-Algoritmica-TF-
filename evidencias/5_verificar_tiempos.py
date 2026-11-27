"""P6. Tiempo de respuesta del flujo completo (resolver_pedido), mediana de 5, y pasadas k de 2-Opt (~15 s)."""
from _comun import *

def pasadas(D, ruta):                      # réplica de dos_opt que cuenta pasadas
    D = np.asarray(D); r = np.array(ruta); m = len(r) - 2; k = 0; mejoro = True
    while mejoro:
        mejoro = False; k += 1
        for i in range(1, m):
            a, b = r[i - 1], r[i]; c = r[i + 1:m + 1]; d = r[i + 2:m + 2]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]; j = int(delta.argmin())
            if delta[j] < -1e-9:
                jj = i + 1 + j; r[i:jj + 1] = r[i:jj + 1][::-1].copy(); mejoro = True
    return k, r.tolist()

G, ini, prods = cargar(); filas = []; ms, tm, tt, tr, tot = [], [], [], [], []
for m in (1, 5, 10, 16, 17, 50, 100, 300, 500, 1000, 1500):
    avance(f'resolver_pedido con m = {m}')
    ped = pedido(prods, m, 9000 + m); ts = []
    for _ in range(5):
        gc.collect(); r = P.resolver_pedido(G, ini, ped); ts.append(r['tiempos'])
    med = {k: statistics.median(t[k] for t in ts) for k in ts[0]}
    k = '—'
    if m > P.UMBRAL:
        nn = P.vecino_mas_cercano(r['D']); k, ruta = pasadas(r['D'], nn)
        assert ruta == P.dos_opt(r['D'], nn)
    ms.append(m); tm.append(med['matriz'] * 1e3); tt.append(med['tsp'] * 1e3); tr.append(med['recorrido'] * 1e3); tot.append(med['total'] * 1e3)
    filas.append((m, r['metodo'], f"{tm[-1]:.1f}", f"{tt[-1]:.1f}", f"{tr[-1]:.1f}", f"{tot[-1]:.1f}", k))

fig, (ax,), ax_t = ventana('P5 · Tiempo de respuesta del flujo completo',
                           'Mediana de 5 ejecuciones de resolver_pedido: matriz D + TSP + recorrido físico. '
                           'Fondo naranja: rama exacta (Held-Karp); azul: rama aproximada (Voraz + 2-Opt).', alto_tabla=0.44, alto=8.6)
x = np.arange(len(ms))
for i, m in enumerate(ms):
    ax.axvspan(i - 0.5, i + 0.5, color='#fff7ed' if m <= P.UMBRAL else '#f0f9ff', zorder=0)
ax.bar(x, tm, color='#475569', label='Matriz D')
ax.bar(x, tt, bottom=tm, color=EXA, label='TSP')
ax.bar(x, tr, bottom=np.array(tm) + np.array(tt), color=HEU, label='Recorrido')
for xi, v in zip(x, tot):
    ax.text(xi, v + 3, f'{v:.0f}', ha='center', fontsize=8, color=TXT)
ax.axhline(100, color=GRIS, ls='--'); ax.text(-0.4, 104, '0,1 s', fontsize=8, color='#64748b')
ax.set_xticks(x); ax.set_xticklabels([str(m) for m in ms]); ax.set_xlabel('productos del pedido (m)')
ax.set_ylabel('tiempo (ms)'); ax.legend(frameon=False, loc='upper left'); ax.grid(axis='x', visible=False)
tabla(ax_t, ('m', 'método', 'matriz (ms)', 'TSP (ms)', 'recorrido (ms)', 'total (ms)', 'pasadas k de 2-Opt'), filas,
      color_fila=lambda i: '#fff7ed' if ms[i] <= P.UMBRAL else None, fuente=8.5)
veredicto(fig, f'Catálogo completo (m = {ms[-1]}): {tot[-1]:.0f} ms', tot[-1] < 1000)
mostrar(fig, 'P5_tiempos')
