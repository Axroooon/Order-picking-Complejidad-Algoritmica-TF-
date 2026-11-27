"""P3. Crecimiento de Held-Karp: justifica UMBRAL = 16 (mayor m con Fase 2 < 0,1 s).
Uso: python 3_verificar_umbral.py [m_max]   (por defecto 20; 22 necesita ~1,2 GB de RAM)"""
from _comun import *

m_max = int(sys.argv[1]) if len(sys.argv) > 1 else 20
G, ini, prods = cargar(); filas = []; ms, th_l, mem_l, heu_l = [], [], [], []
for m in range(6, m_max + 1):
    avance(f'Held-Karp con m = {m}')
    puntos = [ini] + pedido(prods, m, 500 + m)
    D, _ = P.matriz_distancias(G, puntos, umbral=0)
    t = mediana_tiempo(lambda: P.held_karp(D), 3 if m <= 19 else 1)
    mem = pico_memoria(lambda: P.held_karp(D))
    th = mediana_tiempo(lambda: P.dos_opt(D, P.vecino_mas_cercano(D)), 3)
    ms.append(m); th_l.append(t * 1e3); mem_l.append(mem / 2**20); heu_l.append(th * 1e3)
    filas.append((m, f'{m * 2**m:,}', f'{t*1e3:.1f}', f'{mem/2**20:.2f}', f'{th*1e3:.2f}', 'sí' if t < 0.1 else 'no'))
mayor = max([m for m, t in zip(ms, th_l) if t < 100], default=None)

fig, (ax1, ax2), ax_t = ventana('P3 · Crecimiento de Held-Karp y elección del UMBRAL',
                                'Cada producto adicional duplica aproximadamente el tiempo y la memoria. '
                                'UMBRAL = mayor m cuya Fase 2 exacta tarda menos de 0,1 s (respuesta inmediata).',
                                n_graficos=2, alto_tabla=0.46, alto=8.8)
ax1.plot(ms, th_l, color=EXA, lw=2, marker='o', label='Held-Karp')
ax1.plot(ms, heu_l, color=HEU, lw=2, marker='o', label='Vecino + 2-Opt')
ax1.axhline(100, color=GRIS, ls='--'); ax1.text(ms[0], 120, '0,1 s', fontsize=8, color='#64748b')
ax1.axvline(P.UMBRAL, color=GRIS, ls=':'); ax1.set_yscale('log')
ax1.set_xlabel('m'); ax1.set_ylabel('tiempo (ms, escala log)'); ax1.legend(frameon=False, loc='upper left')
ax1.set_title('Tiempo de la Fase 2', fontsize=10, loc='left')
ax2.plot(ms, mem_l, color=EXA, lw=2, marker='o'); ax2.set_yscale('log'); ax2.axvline(P.UMBRAL, color=GRIS, ls=':')
ax2.set_xlabel('m'); ax2.set_ylabel('memoria pico (MiB, escala log)'); ax2.set_title('Memoria de Held-Karp', fontsize=10, loc='left')
tabla(ax_t, ('m', 'estados m·2^m', 'Held-Karp (ms)', 'memoria (MiB)', 'Vecino + 2-Opt (ms)', '< 0,1 s'), filas,
      color_fila=lambda i: '#fff4e5' if filas[i][0] == P.UMBRAL else None, fuente=8.5)
veredicto(fig, f'Mayor m con Held-Karp < 0,1 s: {mayor}  ·  UMBRAL del programa: {P.UMBRAL}', mayor == P.UMBRAL)
mostrar(fig, 'P3_umbral')
