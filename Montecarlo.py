"""
TFG: Comparativa y Fusión de Algoritmos Genéticos (PyGAD) con el Método de Montecarlo
Sistema: Disco conductor 2D con N cargas (reducción 2N - 2 grados de libertad).
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
import pygad

# =====================================================================
# PARÁMETROS FÍSICOS
# =====================================================================
N_CARGAS= 500
RADIO_DISCO = 1.0
EPSILON = 1e-6
SEMILLA = 42

# =====================================================================
# FUNCIONES FÍSICAS Y OPERADOR ELEMENTAL DE MONTECARLO O(N)
# =====================================================================
def decodificar_cargas(solution):
    """Convierte el cromosoma de 2*(N-1) genes en coordenadas (r, theta, x, y) de N cargas"""
    polares_libres = solution.reshape((N_CARGAS - 1,2))
    r = np.empty(N_CARGAS)
    theta = np.empty(N_CARGAS)
    
    r[0]        = solution[0]
    theta[0]    = 0.0
    r[1:]       = polares_libres[:,0]
    theta[1:]   = polares_libres[:,1]
    
    x = r*np.cos(theta)
    y = r*np.sin(theta)
    return r, theta, x, y

def calcular_energia_total(solution):
    """Evaluación completa O(N^2) mediante pdist."""
    _, _, x, y = decodificar_cargas(solution)
    coordenadas = np.column_stack((x, y))
    distancias = pdist(coordenadas, metric='euclidean')
    return np.sum(1.0 / np.sqrt(distancias**2 + EPSILON**2))


def fitness_func(ga_instance, solution, solution_idx):
    return -calcular_energia_total(solution)


def paso_montecarlo_local(solution, pasos_mc=25, amplitud=0.04, temperatura=0.0, rng=None):
    """
    Aplica 'pasos_mc' intentos de Montecarlo moviendo UNA sola carga libre cada vez.
    Calcula el cambio de energía Delta_U en tiempo O(N) en lugar de O(N^2).
    - Si temperatura == 0.0: Aceptación voraz (solo acepta si Delta_U < 0).
    - Si temperatura > 0.0: Criterio térmico de Metropolis-Hastings.
    """
    if rng is None:
        rng = np.random.default_rng()
        
    sol_actual = solution.copy()
    r, theta, x, y = decodificar_cargas(sol_actual)
    
    for _ in range(pasos_mc):
        # 1. Elegimos al azar una de las N-1 cargas libres (índices del 1 al N-1)
        idx = rng.integers(1, N_CARGAS)
        
        # 2. Proponemos un desplazamiento aleatorio (paso de Montecarlo)
        nuevo_r = np.clip(r[idx] + rng.uniform(-amplitud, amplitud), 0.0, RADIO_DISCO)
        nuevo_theta = (theta[idx] + rng.uniform(-amplitud, amplitud)) % (2.0 * np.pi)
        
        nuevo_x = nuevo_r * np.cos(nuevo_theta)
        nuevo_y = nuevo_r * np.sin(nuevo_theta)
        
        # 3. Calculamos SOLO la interacción de la carga 'idx' con las demás: O(N)
        mascara = np.arange(N_CARGAS) != idx
        dx_viejo = x[mascara] - x[idx]
        dy_viejo = y[mascara] - y[idx]
        u_vieja_local = np.sum(1.0 / np.sqrt(dx_viejo**2 + dy_viejo**2 + EPSILON**2))
        
        dx_nuevo = x[mascara] - nuevo_x
        dy_nuevo = y[mascara] - nuevo_y
        u_nueva_local = np.sum(1.0 / np.sqrt(dx_nuevo**2 + dy_nuevo**2 + EPSILON**2))
        
        delta_u = u_nueva_local - u_vieja_local
        
        # 4. Regla de aceptación de Metropolis
        aceptar = False
        if delta_u < 0.0:
            aceptar = True
        elif temperatura > 0.0:
            if rng.random() < np.exp(-delta_u / temperatura):
                aceptar = True
                
        if aceptar:
            r[idx], theta[idx] = nuevo_r, nuevo_theta
            x[idx], y[idx] = nuevo_x, nuevo_y
            # Actualizamos el gen correspondiente en el cromosoma
            gen_r = 2 * (idx - 1)
            sol_actual[gen_r] = nuevo_r
            sol_actual[gen_r + 1] = nuevo_theta
            
    return sol_actual


# =====================================================================
# 3. EJECUCIÓN DE LOS 3 MÉTODOS PARA COMPARATIVA DEL TFG
# =====================================================================
espacio_genes = []
for _ in range(N_CARGAS - 1):
    espacio_genes.append({'low': 0.0, 'high': RADIO_DISCO})
    espacio_genes.append({'low': 0.0, 'high': 2.0 * np.pi})


def ejecutar_pygad(usar_hibrido_mc=False, num_gen=500):
    """Ejecuta PyGAD en modo estándar o en modo Híbrido (Genético + Montecarlo)."""
    historial = []
    rng_mc = np.random.default_rng(SEMILLA)

    def on_gen(ga_instance):
        # Si el modo híbrido está activo, refinamos al mejor individuo con Montecarlo
        if usar_hibrido_mc:
            mejor_sol, _, mejor_idx = ga_instance.best_solution()
            sol_refinada = paso_montecarlo_local(
                mejor_sol, pasos_mc=30, amplitud=0.03, temperatura=0.0, rng=rng_mc
            )
            # Inyectamos el individuo mejorado de vuelta en la población de PyGAD
            ga_instance.population[mejor_idx] = sol_refinada
            energia = calcular_energia_total(sol_refinada)
        else:
            _, mejor_fit, _ = ga_instance.best_solution()
            energia = -mejor_fit
            
        historial.append(energia)

    ga = pygad.GA(
        num_generations=num_gen,
        num_parents_mating=25,
        fitness_func=fitness_func,
        sol_per_pop=80,
        num_genes=2 * (N_CARGAS - 1),
        gene_space=espacio_genes,
        parent_selection_type="tournament",
        K_tournament=4,
        keep_elitism=3,
        crossover_type="uniform",
        mutation_type="random",
        mutation_by_replacement=False,
        mutation_percent_genes=10,
        random_mutation_min_val=-0.06,
        random_mutation_max_val=0.06,
        on_generation=on_gen,
        random_seed=SEMILLA,
        suppress_warnings=True
    )
    ga.run()
    mejor_sol, _, _ = ga.best_solution()
    return mejor_sol, historial


def ejecutar_montecarlo_puro(num_pasos_equivalentes=500):
    """
    Ejecuta Recocido Simulado (Simulated Annealing) puro mediante Metropolis-Hastings.
    Cada época realiza tantos sub-pasos como el tamaño de población del AG.
    """
    rng = np.random.default_rng(SEMILLA)
    # Inicialización aleatoria uniforme en el disco
    sol = np.empty(2 * (N_CARGAS - 1))
    sol[0::2] = rng.uniform(0.0, RADIO_DISCO, N_CARGAS - 1)
    sol[1::2] = rng.uniform(0.0, 2.0 * np.pi, N_CARGAS - 1)
    
    historial_mc = []
    temp_inicial = 0.5
    temp_final = 1e-4
    
    for epoca in range(num_pasos_equivalentes):
        # Enfriamiento exponencial de la temperatura T
        fraccion = epoca / max(1, num_pasos_equivalentes - 1)
        temp_actual = temp_inicial * ((temp_final / temp_inicial) ** fraccion)
        amplitud_actual = 0.15 * (1.0 - 0.85 * fraccion)
        
        sol = paso_montecarlo_local(
            sol, pasos_mc=150, amplitud=amplitud_actual, temperatura=temp_actual, rng=rng
        )
        historial_mc.append(calcular_energia_total(sol))
        
    return sol, historial_mc


if __name__ == "__main__":
    GEN = 400
    print(f"Comparando métodos para N = {N_CARGAS} cargas durante {GEN} épocas...")
    
    t0 = time.time()
    sol_ga, hist_ga = ejecutar_pygad(usar_hibrido_mc=False, num_gen=GEN)
    t_ga = time.time() - t0
    print(f"1. PyGAD Puro         -> U_min = {hist_ga[-1]:.5f} ({t_ga:.2f} s)")

    t0 = time.time()
    sol_mc, hist_mc = ejecutar_montecarlo_puro(num_pasos_equivalentes=GEN)
    t_mc = time.time() - t0
    print(f"2. Montecarlo Puro    -> U_min = {hist_mc[-1]:.5f} ({t_mc:.2f} s)")

    t0 = time.time()
    sol_hib, hist_hib = ejecutar_pygad(usar_hibrido_mc=True, num_gen=GEN)
    t_hib = time.time() - t0
    print(f"3. Híbrido (GA + MC)  -> U_min = {hist_hib[-1]:.5f} ({t_hib:.2f} s)")

    # --- VISUALIZACIÓN COMPARATIVA ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Panel 1: Curvas de convergencia
    epocas = np.arange(1, GEN + 1)
    axes[0].plot(epocas, hist_ga, label=f"PyGAD Puro ($U = {hist_ga[-1]:.3f}$)", color="#1f77b4", lw=2)
    axes[0].plot(epocas, hist_mc, label=f"Montecarlo Metropolis ($U = {hist_mc[-1]:.3f}$)", color="#ff7f0e", lw=2, ls="--")
    axes[0].plot(epocas, hist_hib, label=f"Híbrido PyGAD + MC ($U = {hist_hib[-1]:.3f}$)", color="#2ca02c", lw=2.5)
    axes[0].set_title(f"Comparativa de Convergencia ($N={N_CARGAS}$ cargas)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Generación", fontsize=11)
    axes[0].set_ylabel("Energía Potencial $U$", fontsize=11)
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend(fontsize=10)

    # Panel 2: Estado fundamental alcanzado por el Híbrido
    _, _, x_h, y_h = decodificar_cargas(sol_hib)
    circulo = plt.Circle((0, 0), RADIO_DISCO, color='navy', fill=False, lw=2, ls='--')
    axes[1].add_patch(circulo)
    axes[1].scatter(x_h[1:], y_h[1:], c='crimson', edgecolors='black', s=80, zorder=5, label='Cargas libres')
    axes[1].scatter(x_h[0], y_h[0], c='limegreen', edgecolors='black', marker='D', s=100, zorder=6, label='Carga anclada')
    axes[1].set_title(f"Configuración Óptima Híbrida ($N={N_CARGAS}$)", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("$x / R$", fontsize=11)
    axes[1].set_ylabel("$y / R$", fontsize=11)
    axes[1].set_aspect('equal')
    axes[1].set_xlim(-1.2, 1.2)
    axes[1].set_ylim(-1.2, 1.2)
    axes[1].grid(True, linestyle=':', alpha=0.5)
    axes[1].legend(loc='upper right')

    plt.tight_layout()
    plt.show()