import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter, FuncAnimation


# ==========================================================
# PARTE 4 - VISUALIZACIÓN, MAPAS DE CALOR, CURVAS DE NIVEL
# Proyecto: Localización de una fuente sísmica
# Integrante: Alejandro
# ==========================================================

# Rutas principales del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "datos", "datos_sismicos_simulados_final.xlsx")
GRAFICAS_DIR = os.path.join(BASE_DIR, "graficas_parte_4")
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")

# Datos definidos por las partes anteriores
FUENTE_REAL = np.array([1.2, -0.8, -1.1])
FUENTE_ESTIMADA = np.array([1.200079, -0.776502, -1.138095])
A0 = 10.0


def cargar_datos():
    """
    Carga los datos simulados desde el archivo de Excel.
    """
    df = pd.read_excel(DATA_PATH, sheet_name="Datos simulados", header=2)

    df = df.rename(columns={
        "Sensor": "sensor",
        "x_i": "x",
        "y_i": "y",
        "z_i": "z",
        "R_i": "distancia",
        "A_ideal": "amplitud_ideal",
        "sigma_i": "sigma",
        "Ruido": "ruido",
        "A_observada": "amplitud_observada"
    })

    return df


def calcular_amplitudes_predichas(punto_candidato, sensores, amplitud_inicial):
    """
    Calcula las amplitudes predichas para un punto candidato (x, y, z)
    usando el modelo Az' = A0 * e^(-R) / R.
    """
    x, y, z = punto_candidato

    distancias = np.sqrt(
        (sensores[:, 0] - x) ** 2 +
        (sensores[:, 1] - y) ** 2 +
        (sensores[:, 2] - z) ** 2
    )

    # Evita división por cero si un punto candidato coincide con un sensor
    distancias = np.maximum(distancias, 1e-8)

    amplitudes_predichas = amplitud_inicial * np.exp(-distancias) / distancias

    return amplitudes_predichas


def funcion_error(punto_candidato, sensores, amplitudes_observadas):
    """
    Calcula la función de error E(x,y,z).
    """
    amplitudes_predichas = calcular_amplitudes_predichas(
        punto_candidato,
        sensores,
        A0
    )

    error = np.sum((amplitudes_observadas - amplitudes_predichas) ** 2)

    return error


def calcular_matriz_error(x_grid, y_grid, z_fijo, sensores, amplitudes_observadas):
    """
    Calcula la matriz de errores para un corte z = k.
    """
    error_grid = np.zeros_like(x_grid)

    filas, columnas = x_grid.shape

    for i in range(filas):
        for j in range(columnas):
            punto = np.array([x_grid[i, j], y_grid[i, j], z_fijo])
            error_grid[i, j] = funcion_error(punto, sensores, amplitudes_observadas)

    return error_grid


def encontrar_minimo_en_plano(x_grid, y_grid, error_grid):
    """
    Encuentra el punto (x,y) donde el error es mínimo en un plano z = k.
    """
    indice_minimo = np.unravel_index(np.argmin(error_grid), error_grid.shape)

    x_min = x_grid[indice_minimo]
    y_min = y_grid[indice_minimo]
    error_min = error_grid[indice_minimo]

    return x_min, y_min, error_min


def generar_mapa_calor(z_fijo, x_grid, y_grid, sensores, amplitudes_observadas, df):
    """
    Genera un mapa de calor con curvas de nivel para un valor fijo de z.
    """
    error_grid = calcular_matriz_error(
        x_grid,
        y_grid,
        z_fijo,
        sensores,
        amplitudes_observadas
    )

    x_min, y_min, error_min = encontrar_minimo_en_plano(x_grid, y_grid, error_grid)

    plt.figure(figsize=(9, 7))

    limite_visual = np.percentile(error_grid, 95)
    error_visual = np.clip(error_grid, np.min(error_grid), limite_visual)

    mapa = plt.contourf(
        x_grid,
        y_grid,
        error_visual,
        levels=60,
        cmap="viridis"
    )

    plt.colorbar(mapa, label="Error E(x,y,z)")

    curvas = plt.contour(
        x_grid,
        y_grid,
        error_grid,
        levels=15,
        colors="white",
        linewidths=0.6,
        alpha=0.8
    )

    plt.clabel(curvas, inline=True, fontsize=7)

    # Sensores proyectados en el plano xy
    plt.scatter(
        df["x"],
        df["y"],
        marker="^",
        s=70,
        color="black",
        label="Sensores"
    )

    # Fuente real proyectada
    plt.scatter(
        FUENTE_REAL[0],
        FUENTE_REAL[1],
        marker="x",
        s=140,
        color="red",
        linewidths=3,
        label="Fuente real"
    )

    # Fuente estimada proyectada
    plt.scatter(
        FUENTE_ESTIMADA[0],
        FUENTE_ESTIMADA[1],
        marker="*",
        s=170,
        color="orange",
        edgecolors="black",
        label="Fuente estimada"
    )

    # Mínimo del plano
    plt.scatter(
        x_min,
        y_min,
        marker="o",
        s=100,
        color="cyan",
        edgecolors="black",
        label="Mínimo en este corte"
    )

    plt.title(f"Mapa de calor y curvas de nivel para z = {z_fijo:.2f}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.25)

    nombre_archivo = f"mapa_calor_z_{z_fijo:.2f}".replace("-", "menos_").replace(".", "_")
    ruta = os.path.join(GRAFICAS_DIR, f"{nombre_archivo}.png")

    plt.tight_layout()
    plt.savefig(ruta, dpi=300)
    plt.close()

    return {
        "z": z_fijo,
        "x_min": x_min,
        "y_min": y_min,
        "error_min": error_min,
        "ruta": ruta
    }


def generar_error_minimo_vs_z(z_values, x_grid, y_grid, sensores, amplitudes_observadas):
    """
    Calcula y grafica E_min(z) = min_{x,y} E(x,y,z).
    """
    resultados = []

    for z in z_values:
        error_grid = calcular_matriz_error(
            x_grid,
            y_grid,
            z,
            sensores,
            amplitudes_observadas
        )

        x_min, y_min, error_min = encontrar_minimo_en_plano(x_grid, y_grid, error_grid)

        resultados.append({
            "z": z,
            "x_min": x_min,
            "y_min": y_min,
            "error_min": error_min
        })

    df_resultados = pd.DataFrame(resultados)

    ruta_csv = os.path.join(RESULTADOS_DIR, "minimos_por_corte_z.csv")
    df_resultados.to_csv(ruta_csv, index=False, encoding="utf-8-sig")

    # Gráfica E_min(z)
    plt.figure(figsize=(9, 5))
    plt.plot(df_resultados["z"], df_resultados["error_min"], marker="o", linewidth=1.8)
    plt.axvline(FUENTE_REAL[2], linestyle="--", label="z real")
    plt.axvline(FUENTE_ESTIMADA[2], linestyle=":", label="z estimado")
    plt.title("Error mínimo en función de la profundidad z")
    plt.xlabel("z")
    plt.ylabel("E_min(z)")
    plt.grid(alpha=0.3)
    plt.legend()

    ruta = os.path.join(GRAFICAS_DIR, "error_minimo_vs_z.png")
    plt.tight_layout()
    plt.savefig(ruta, dpi=300)
    plt.close()

    # Gráfica trayectoria de mínimos en xy
    plt.figure(figsize=(7, 6))
    plt.plot(df_resultados["x_min"], df_resultados["y_min"], marker="o", linewidth=1.5)
    plt.scatter(FUENTE_REAL[0], FUENTE_REAL[1], marker="x", s=130, label="Fuente real")
    plt.scatter(FUENTE_ESTIMADA[0], FUENTE_ESTIMADA[1], marker="*", s=160, label="Fuente estimada")
    plt.title("Trayectoria del mínimo en el plano (x,y) al variar z")
    plt.xlabel("x mínimo")
    plt.ylabel("y mínimo")
    plt.grid(alpha=0.3)
    plt.legend()

    ruta_trayectoria = os.path.join(GRAFICAS_DIR, "trayectoria_minimos_xy.png")
    plt.tight_layout()
    plt.savefig(ruta_trayectoria, dpi=300)
    plt.close()

    return df_resultados


def generar_animacion(z_values, x_grid, y_grid, sensores, amplitudes_observadas, df):
    """
    Genera una animación GIF mostrando los cortes de la función de error al variar z.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Para mantener escala visual similar durante la animación
    errores = []
    for z in z_values:
        error_grid = calcular_matriz_error(
            x_grid,
            y_grid,
            z,
            sensores,
            amplitudes_observadas
        )
        errores.append(error_grid)

    error_min_global = min(np.min(e) for e in errores)
    error_max_global = max(np.percentile(e, 95) for e in errores)

    def actualizar(frame):
        ax.clear()

        z = z_values[frame]
        error_grid = errores[frame]
        x_min, y_min, error_min = encontrar_minimo_en_plano(x_grid, y_grid, error_grid)

        mapa = ax.contourf(
            x_grid,
            y_grid,
            error_grid,
            levels=50,
            cmap="viridis",
            vmin=error_min_global,
            vmax=error_max_global
        )

        ax.contour(
            x_grid,
            y_grid,
            error_grid,
            levels=12,
            colors="white",
            linewidths=0.5,
            alpha=0.75
        )

        ax.scatter(df["x"], df["y"], marker="^", s=50, color="black", label="Sensores")
        ax.scatter(FUENTE_REAL[0], FUENTE_REAL[1], marker="x", s=110, color="red", linewidths=2.5, label="Fuente real")
        ax.scatter(FUENTE_ESTIMADA[0], FUENTE_ESTIMADA[1], marker="*", s=130, color="orange", edgecolors="black", label="Fuente estimada")
        ax.scatter(x_min, y_min, marker="o", s=80, color="cyan", edgecolors="black", label="Mínimo del corte")

        ax.set_title(f"Corte de la función de error para z = {z:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

        return []

    animacion = FuncAnimation(
        fig,
        actualizar,
        frames=len(z_values),
        interval=120,
        blit=False
    )

    ruta_gif = os.path.join(GRAFICAS_DIR, "animacion_cortes_z.gif")
    animacion.save(ruta_gif, writer=PillowWriter(fps=8))

    plt.close()

    return ruta_gif


def guardar_resumen(resultados_mapas, df_minimos_z):
    """
    Guarda un resumen textual de la Parte 4.
    """
    ruta = os.path.join(RESULTADOS_DIR, "resumen_visualizacion_parte_4.txt")

    mejor_fila = df_minimos_z.loc[df_minimos_z["error_min"].idxmin()]

    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("RESULTADOS - PARTE 4: VISUALIZACIÓN\n")
        archivo.write("=" * 60 + "\n\n")

        archivo.write("Fuente real simulada:\n")
        archivo.write(f"x0 = {FUENTE_REAL[0]:.6f}\n")
        archivo.write(f"y0 = {FUENTE_REAL[1]:.6f}\n")
        archivo.write(f"z0 = {FUENTE_REAL[2]:.6f}\n\n")

        archivo.write("Fuente estimada por la Parte 3:\n")
        archivo.write(f"x* = {FUENTE_ESTIMADA[0]:.6f}\n")
        archivo.write(f"y* = {FUENTE_ESTIMADA[1]:.6f}\n")
        archivo.write(f"z* = {FUENTE_ESTIMADA[2]:.6f}\n\n")

        archivo.write("Mapas de calor generados:\n")
        for r in resultados_mapas:
            archivo.write(
                f"z = {r['z']:.4f} | "
                f"x_min = {r['x_min']:.4f} | "
                f"y_min = {r['y_min']:.4f} | "
                f"E_min = {r['error_min']:.12f}\n"
            )

        archivo.write("\nMejor corte según E_min(z):\n")
        archivo.write(f"z = {mejor_fila['z']:.6f}\n")
        archivo.write(f"x_min = {mejor_fila['x_min']:.6f}\n")
        archivo.write(f"y_min = {mejor_fila['y_min']:.6f}\n")
        archivo.write(f"E_min = {mejor_fila['error_min']:.12f}\n\n")

        archivo.write("Interpretación breve:\n")
        archivo.write(
            "Los mapas de calor muestran que las regiones de menor error se concentran "
            "cerca de la fuente real y de la fuente estimada. En los cortes cercanos a la "
            "profundidad estimada, las curvas de nivel se cierran alrededor de la zona de "
            "mínimo, lo que permite visualizar la estabilidad de la solución obtenida.\n"
        )


def main():
    os.makedirs(GRAFICAS_DIR, exist_ok=True)
    os.makedirs(RESULTADOS_DIR, exist_ok=True)

    print("Cargando datos simulados...")
    df = cargar_datos()

    sensores = df[["x", "y", "z"]].to_numpy(dtype=float)
    amplitudes_observadas = df["amplitud_observada"].to_numpy(dtype=float)

    print("Datos cargados correctamente.")
    print(f"Número de sensores: {len(sensores)}")

    # Malla para evaluar E(x,y,z)
    # 160 puntos da buenas gráficas sin ser demasiado pesado
    x_values = np.linspace(-5, 5, 160)
    y_values = np.linspace(-5, 5, 160)
    x_grid, y_grid = np.meshgrid(x_values, y_values)

    # Cortes principales para entregar como imágenes
    cortes_z = [-0.50, -1.10, -1.138095, -1.70]

    print("\nGenerando mapas de calor y curvas de nivel...")
    resultados_mapas = []

    for z in cortes_z:
        print(f"Procesando corte z = {z:.4f}...")
        resultado = generar_mapa_calor(
            z,
            x_grid,
            y_grid,
            sensores,
            amplitudes_observadas,
            df
        )
        resultados_mapas.append(resultado)

    # Valores de z para E_min(z)
    z_values_error = np.linspace(-3, 1, 80)

    print("\nGenerando gráfica E_min(z) y trayectoria de mínimos...")
    df_minimos_z = generar_error_minimo_vs_z(
        z_values_error,
        x_grid,
        y_grid,
        sensores,
        amplitudes_observadas
    )

    # Valores de z para la animación
    # 100 cuadros cumple con el mínimo pedido sin ser exageradamente pesado
    z_values_animacion = np.linspace(-3, 1, 100)

    print("\nGenerando animación GIF de cortes en z...")
    ruta_gif = generar_animacion(
        z_values_animacion,
        x_grid,
        y_grid,
        sensores,
        amplitudes_observadas,
        df
    )

    print("\nGuardando resumen de resultados...")
    guardar_resumen(resultados_mapas, df_minimos_z)

    print("\nProceso finalizado correctamente.")
    print(f"Gráficas guardadas en: {GRAFICAS_DIR}")
    print(f"Resultados guardados en: {RESULTADOS_DIR}")
    print(f"Animación generada en: {ruta_gif}")


if __name__ == "__main__":
    main()