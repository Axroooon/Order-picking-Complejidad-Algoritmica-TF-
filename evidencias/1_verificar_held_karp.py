"""P1. Held-Karp devuelve el MISMO costo que la fuerza bruta (todas las permutaciones).
m = 2..9 con 10 pedidos cada uno y m = 10 con 3 pedidos (~1 min)."""
import itertools
from _comun import *

G, ini, prods = cargar()
total = iguales = 0; filas = []; ms, t_fb, t_hk = [], [], []
for m in range(2, 11):
    avance(f'm = {m}  (fuerza bruta: {math.factorial(m):,} rutas por pedido)')
    pruebas = 10 if m <= 9 else 3
    ok = 0; dmax = 0; tf = []; th = []
    for k in range(pruebas):
        puntos = [ini] + pedido(prods, m, 1000 * m + k)
        D, _ = P.matriz_distancias(G, puntos)
        t = time.perf_counter()
        fb = min(D[0, p[0]] + sum(D[p[i], p[i + 1]] for i in range(m - 1)) + D[p[-1], 0]
                 for p in itertools.permutations(range(1, m + 1)))           # m! rutas
        tf.append(time.perf_counter() - t)
        t = time.perf_counter(); c, ruta = P.held_karp(D); th.append(time.perf_counter() - t)
        valida = ruta[0] == ruta[-1] == 0 and sorted(ruta[1:-1]) == list(range(1, m + 1))
        recalculado = P.costo_ruta(D, ruta)                                  # el costo coincide con la ruta devuelta
        dmax = max(dmax, abs(c - fb), abs(recalculado - c))
        ok += int(valida and abs(c - fb) < 1e-6 and abs(recalculado - c) < 1e-6)
    total += pruebas; iguales += ok
    ms.append(m); t_fb.append(statistics.median(tf) * 1e3); t_hk.append(statistics.median(th) * 1e3)
    filas.append((m, f'{math.factorial(m):,}', f'{ok}/{pruebas}', f'{dmax:.1e}', f'{t_fb[-1]:.2f}', f'{t_hk[-1]:.2f}'))

fig, (ax,), ax_t = ventana('P1 · Held-Karp = fuerza bruta',
                           'Mismo pedido y misma matriz D: costo de Held-Karp vs mínimo de las m! permutaciones. '
                           'También se comprueba que la ruta es válida y que su costo recalculado coincide.')
ax.plot(ms, t_fb, color=GRIS, lw=2, marker='o', label='Fuerza bruta O(m!·m)')
ax.plot(ms, t_hk, color=EXA, lw=2, marker='o', label='Held-Karp O(m²·2ᵐ)')
ax.set_yscale('log'); ax.set_xlabel('productos del pedido (m)'); ax.set_ylabel('tiempo por pedido (ms, escala log)')
ax.annotate(f'm = 10: {t_fb[-1]/1000:.1f} s vs {t_hk[-1]:.1f} ms', (10, t_fb[-1]), (7.2, t_fb[-1] * 2),
            fontsize=9, color=TXT, arrowprops=dict(arrowstyle='-', color='#64748b'))
ax.legend(frameon=False, loc='upper left')
tabla(ax_t, ('m', 'rutas m!', 'pedidos iguales', 'diferencia máx.', 'fuerza bruta (ms)', 'Held-Karp (ms)'), filas,
      color_fila=lambda i: '#f0fdf4' if filas[i][2].split('/')[0] == filas[i][2].split('/')[1] else '#fef2f2')
veredicto(fig, f'{iguales}/{total} pedidos con el mismo costo óptimo', iguales == total)
mostrar(fig, 'P1_held_karp')
