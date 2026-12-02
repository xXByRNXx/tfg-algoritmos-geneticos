"""
TFG: Comparativa y Fusión de Algoritmos Genéticos (PyGAD) con el Método de Montecarlo
Sistema: Disco conductor 2D con N cargas (2N - 1 grados de libertad: theta_0 = 0 fijo, r_0 libre).
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
import pygad

# =====================================================================
# 1. PARÁMETROS FÍSICOS Y DE CONTROL
# =====================================================================
N_CARGAS = 50
RADIO_DISCO = 1.0
EPSILON = 1e-6
SEMILLA = 42
SATURACION = 100   # Pon None si no quieres freno automático por estancamiento


# =====================================================================
# 2. FUNCIONES FÍSICAS Y OPERADOR DE MONTECARLO O(N)
# =====================================================================
def decodificar_cargas(solution):
    """
    Convierte el cromosoma de longitud (2*N - 1) en coordenadas (r, theta, x, y):
      - solution[0]        -> r[0] (con theta[0] = 0.0 fijo)
      - solution[2*i - 1]  -> r[i]      para i = 1 .. N-1
      - solution[2*i]      -> theta[i]  para i = 1 .. N-1
    """
    r = np.empty(N_CARGAS, dtype=np.float64)
    theta = np.empty(N_CARGAS, dtype=np.float64)

    r[0] = solution[0]
    theta[0] = 0.0

    polares_libres = solution[1:].reshape((N_CARGAS - 1, 2))
    r[1:] = polares_libres[:, 0]
    theta[1:] = polares_libres[:, 1]

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return r, theta, x, y


def calcular_energia_total(solution):
    """Evaluación completa O(N^2) mediante pdist."""
    _, _, x, y = decodificar_cargas(solution)
    coordenadas = np.column_stack((x, y))
    distancias = pdist(coordenadas, metric='euclidean')
    return float(np.sum(1.0 / np.sqrt(distancias**2 + EPSILON**2)))


def fitness_func(ga_instance, solution, solution_idx):
    return -calcular_energia_total(solution)


def paso_montecarlo_local(solution, pasos_mc=30, amplitud=0.04, temperatura=0.0, rng=None):
    """Aplica 'pasos_mc' intentos de Montecarlo moviendo UNA carga cada vez en O(N)."""
    if rng is None:
        rng = np.random.default_rng()

    sol_actual = solution.copy()
    r, theta, x, y = decodificar_cargas(sol_actual)
    indices = np.arange(N_CARGAS)

    for _ in range(pasos_mc):
        idx = int(rng.integers(0, N_CARGAS))

        nuevo_r = float(np.clip(r[idx] + rng.uniform(-amplitud, amplitud), 0.0, RADIO_DISCO))
        if idx == 0:
            nuevo_theta = 0.0
        else:
            nuevo_theta = float((theta[idx] + rng.uniform(-amplitud, amplitud)) % (2.0 * np.pi))

        nuevo_x = nuevo_r * np.cos(nuevo_theta)
        nuevo_y = nuevo_r * np.sin(nuevo_theta)

        mascara = indices != idx
        dx_viejo = x[mascara] - x[idx]
        dy_viejo = y[mascara] - y[idx]
        u_vieja_local = np.sum(1.0 / np.sqrt(dx_viejo**2 + dy_viejo**2 + EPSILON**2))

        dx_nuevo = x[mascara] - nuevo_x
        dy_nuevo = y[mascara] - nuevo_y
        u_nueva_local = np.sum(1.0 / np.sqrt(dx_nuevo**2 + dy_nuevo**2 + EPSILON**2))

        delta_u = float(u_nueva_local - u_vieja_local)

        aceptar = (delta_u < 0.0) or (
            temperatura > 0.0 and rng.random() < np.exp(-delta_u / temperatura)
        )

        if aceptar:
            r[idx], theta[idx] = nuevo_r, nuevo_theta
            x[idx], y[idx] = nuevo_x, nuevo_y
            if idx == 0:
                sol_actual[0] = nuevo_r
            else:
                gen_r = 2 * idx - 1
                sol_actual[gen_r] = nuevo_r
                sol_actual[gen_r + 1] = nuevo_theta

    return sol_actual


# =====================================================================
# 3. EJECUCIÓN DE LOS 3 MÉTODOS CON VERIFICACIÓN DE GENERACIONES
# =====================================================================
espacio_genes = [{'low': 0.0, 'high': RADIO_DISCO}]
for _ in range(N_CARGAS - 1):
    espacio_genes.append({'low': 0.0, 'high': RADIO_DISCO})
    espacio_genes.append({'low': 0.0, 'high': 2.0 * np.pi})


def verificar_parada(nombre_metodo, completadas, propuestas):
    """Imprime un diagnóstico claro sobre si el algoritmo llegó al final o se cortó antes."""
    porcentaje = 100.0 * completadas / propuestas
    if completadas == propuestas:
        print(f"   [OK] {nombre_metodo}: Completadas TODAS las generaciones ({completadas}/{propuestas} | 100.0%).")
    else:
        print(f"   [CORTE] {nombre_metodo}: Parada temprana en la generación {completadas} de {propuestas} ({porcentaje:.1f}%).")


def ejecutar_pygad(usar_hibrido_mc=False, num_gen=400, saturacion=None):
    """Ejecuta PyGAD puro o Híbrido y devuelve (mejor_sol, historial, gen_completadas)."""
    historial = []
    rng_mc = np.random.default_rng(SEMILLA)

    def on_gen(ga_instance):
        mejor_sol, mejor_fit, mejor_idx = ga_instance.best_solution(
            pop_fitness=ga_instance.last_generation_fitness
        )
        if usar_hibrido_mc:
            frac = ga_instance.generations_completed / max(1, num_gen)
            amp = 0.04 * (1.0 - 0.75 * frac)

            sol_refinada = paso_montecarlo_local(
                mejor_sol, pasos_mc=40, amplitud=amp, temperatura=0.0, rng=rng_mc
            )
            energia = calcular_energia_total(sol_refinada)

            ga_instance.population[mejor_idx] = sol_refinada
            ga_instance.last_generation_fitness[mejor_idx] = -energia
        else:
            energia = -float(mejor_fit)

        historial.append(energia)

    # Configuramos los argumentos de PyGAD añadiendo stop_criteria solo si saturacion está activo
    kwargs_ga = dict(
        num_generations=num_gen,
        num_parents_mating=25,
        fitness_func=fitness_func,
        sol_per_pop=80,
        num_genes=2 * N_CARGAS - 1,
        gene_space=espacio_genes,
        parent_selection_type="tournament",
        K_tournament=4,
        keep_elitism=3,
        crossover_type="uniform",
        mutation_type="random",
        mutation_by_replacement=False,
        mutation_percent_genes=6,
        random_mutation_min_val=-0.05,
        random_mutation_max_val=0.05,
        on_generation=on_gen,
        random_seed=SEMILLA,
        suppress_warnings=True
    )
    if saturacion is not None:
        kwargs_ga["stop_criteria"] = [f"saturate_{saturacion}"]

    ga = pygad.GA(**kwargs_ga)
    ga.run()

    # Seleccionamos el mejor individuo real de la población final
    energias_finales = np.array([calcular_energia_total(ind) for ind in ga.population])
    mejor_sol = ga.population[int(np.argmin(energias_finales))].copy()
    return mejor_sol, historial, ga.generations_completed


def ejecutar_montecarlo_puro(num_pasos_equivalentes=400):
    """Recocido Simulado (Simulated Annealing) puro con Metropolis-Hastings."""
    rng = np.random.default_rng(SEMILLA)
    sol = np.empty(2 * N_CARGAS - 1, dtype=np.float64)
    sol[0] = rng.uniform(0.0, RADIO_DISCO)
    sol[1::2] = rng.uniform(0.0, RADIO_DISCO, N_CARGAS - 1)
    sol[2::2] = rng.uniform(0.0, 2.0 * np.pi, N_CARGAS - 1)

    historial_mc = []
    temp_inicial = 0.5
    temp_final = 1e-4

    for epoca in range(num_pasos_equivalentes):
        fraccion = epoca / max(1, num_pasos_equivalentes - 1)
        temp_actual = temp_inicial * ((temp_final / temp_inicial) ** fraccion)
        amplitud_actual = 0.12 * (1.0 - 0.85 * fraccion)

        sol = paso_montecarlo_local(
            sol, pasos_mc=200, amplitud=amplitud_actual, temperatura=temp_actual, rng=rng
        )
        historial_mc.append(calcular_energia_total(sol))

    return sol, historial_mc, len(historial_mc)


# =====================================================================
# 4. COMPARATIVA Y VISUALIZACIÓN
# =====================================================================
if __name__ == "__main__":
    GEN = 400
    print(f"Comparando métodos para N = {N_CARGAS} cargas (límite: {GEN} generaciones | saturación: {SATURACION})...\n")

    t0 = time.time()
    sol_ga, hist_ga, gen_ga = ejecutar_pygad(usar_hibrido_mc=False, num_gen=GEN, saturacion=SATURACION)
    t_ga = time.time() - t0
    print(f"1. PyGAD Puro         -> U_min = {hist_ga[-1]:.5f} ({t_ga:.2f} s)")
    verificar_parada("PyGAD Puro", gen_ga, GEN)

    t0 = time.time()
    sol_mc, hist_mc, gen_mc = ejecutar_montecarlo_puro(num_pasos_equivalentes=GEN)
    t_mc = time.time() - t0
    print(f"2. Montecarlo Puro    -> U_min = {hist_mc[-1]:.5f} ({t_mc:.2f} s)")
    verificar_parada("Montecarlo Puro", gen_mc, GEN)

    t0 = time.time()
    sol_hib, hist_hib, gen_hib = ejecutar_pygad(usar_hibrido_mc=True, num_gen=GEN, saturacion=SATURACION)
    t_hib = time.time() - t0
    print(f"3. Híbrido (GA + MC)  -> U_min = {hist_hib[-1]:.5f} ({t_hib:.2f} s)")
    verificar_parada("Híbrido (GA + MC)", gen_hib, GEN)

    # Comprobación de seguridad física: todas las cargas dentro del disco
    r_h, _, x_h, y_h = decodificar_cargas(sol_hib)
    assert np.all((r_h >= 0.0) & (r_h <= RADIO_DISCO + 1e-12)), "¡Error: hay cargas fuera del disco!"

    # --- VISUALIZACIÓN ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Convergencia (eje X individual para soportar paradas tempranas sin errores)
    axes[0].plot(
        np.arange(1, len(hist_ga) + 1), hist_ga,
        label=f"PyGAD Puro ($U = {hist_ga[-1]:.3f}$ | gen {gen_ga}/{GEN})",
        color="#1f77b4", lw=2
    )
    axes[0].plot(
        np.arange(1, len(hist_mc) + 1), hist_mc,
        label=f"Montecarlo Metropolis ($U = {hist_mc[-1]:.3f}$ | gen {gen_mc}/{GEN})",
        color="#ff7f0e", lw=2, ls="--"
    )
    axes[0].plot(
        np.arange(1, len(hist_hib) + 1), hist_hib,
        label=f"Híbrido PyGAD + MC ($U = {hist_hib[-1]:.3f}$ | gen {gen_hib}/{GEN})",
        color="#2ca02c", lw=2.5
    )
    axes[0].set_title(f"Comparativa de Convergencia ($N={N_CARGAS}$ cargas)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Generación / Época", fontsize=11)
    axes[0].set_ylabel("Energía Potencial $U$", fontsize=11)
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend(fontsize=9.5)

    # Panel 2: Estado fundamental alcanzado por el Híbrido
    circulo = plt.Circle((0, 0), RADIO_DISCO, color='navy', fill=False, lw=2, ls='--')
    axes[1].add_patch(circulo)
    axes[1].scatter(x_h[1:], y_h[1:], c='crimson', edgecolors='black', s=55, zorder=5, label=f'Cargas libres ({N_CARGAS - 1})')
    axes[1].scatter(x_h[0], y_h[0], c='limegreen', edgecolors='black', marker='D', s=90, zorder=6, label=r'Carga con $\theta_0 = 0$ ($r_0$ libre)')
    axes[1].set_title(f"Configuración Óptima Híbrida ($N={N_CARGAS}$)", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("$x / R$", fontsize=11)
    axes[1].set_ylabel("$y / R$", fontsize=11)
    axes[1].set_aspect('equal')
    axes[1].set_xlim(-1.2, 1.2)
    axes[1].set_ylim(-1.2, 1.2)
    axes[1].grid(True, linestyle=':', alpha=0.5)
    axes[1].legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.show()