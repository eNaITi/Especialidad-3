rm -f /home/er/autocalibrar_homografia.py
cat << 'EOF' > /home/er/autocalibrar_homografia.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import sys
import time
import numpy as np
from huskylib import HuskyLensLibrary

RUTA_CALIB = '/home/er/homografia_calib.json'
PUERTO_HUSKY = '/dev/ttyAMA1'
BAUD_HUSKY = 9600
PUERTO_ROBOT = '/dev/ttyAMA0'
BAUD_ROBOT = 1000000
ID_OBJETIVO = 1
ALPHA_RIDGE = 0.05


def conectar_huskylens():
    husky = HuskyLensLibrary("SERIAL", PUERTO_HUSKY, BAUD_HUSKY)
    time.sleep(0.3)
    return husky


def leer_promedio_husky(husky, id_obj=ID_OBJETIVO, muestras=10):
    xs, ys, ss = [], [], []
    intentos = 0
    while len(xs) < muestras and intentos < 80:
        intentos += 1
        try:
            bloques = husky.blocks()
        except Exception:
            bloques = []

        if bloques:
            lista = bloques if isinstance(bloques, list) else [bloques]
            validos = [b for b in lista if hasattr(b, 'ID') and b.ID == id_obj]
            if validos:
                b = max(validos, key=lambda item: item.width * item.height)
                xs.append(float(b.x))
                ys.append(float(b.y))
                ss.append(float(b.width * b.height))
        time.sleep(0.05)

    if len(xs) < max(3, muestras // 2):
        return None
    return float(np.mean(xs)), float(np.mean(ys)), float(np.mean(ss))


def ajustar_ridge_3_variables(X_raw, Y, alpha=ALPHA_RIDGE):
    """
    Ajusta y = w0 + wx*x + wy*y + ws*s mediante Regresion Ridge (L2)
    con estandarizacion interna y reconversion exacta a escala original.
    """
    X_raw = np.asarray(X_raw, dtype=np.float64)  # columnas: [x, y, s]
    Y = np.asarray(Y, dtype=np.float64)          # columnas: [J1, J2, J3]

    medias = X_raw.mean(axis=0)
    stds = X_raw.std(axis=0)
    stds[stds < 1e-9] = 1.0

    X_norm = (X_raw - medias) / stds
    Z = np.column_stack([np.ones(len(X_norm)), X_norm])

    # No penalizar el intercepto (indice 0)
    reg = np.diag([0.0, alpha, alpha, alpha])
    W_norm = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y)

    # Transformar pesos estandarizados a coeficientes directos sobre [1, x, y, s]
    W_escala = W_norm[1:, :] / stds[:, None]
    w0 = W_norm[0, :] - (medias @ W_escala)
    coef = np.vstack([w0, W_escala])  # shape (4, 3)

    X_diseno = np.column_stack([np.ones(len(X_raw)), X_raw])
    pred = X_diseno @ coef
    rmse = float(np.sqrt(np.mean((Y - pred) ** 2)))
    return coef, rmse


def main():
    print("\n=== AUTOCALIBRACION EYE-TO-HAND (RIDGE 3 VARIABLES: x, y, s) ===")
    print("Asegurate de haber detenido 'pick_place.launch.py' antes de calibrar.\n")

    try:
        from pymycobot.mycobot import MyCobot
        mc = MyCobot(PUERTO_ROBOT, BAUD_ROBOT)
        time.sleep(0.5)
    except Exception as e:
        print(f"[ERROR] No se pudo abrir el puerto del robot ({PUERTO_ROBOT}): {e}")
        sys.exit(1)

    try:
        husky = conectar_huskylens()
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a HuskyLens ({PUERTO_HUSKY}): {e}")
        sys.exit(1)

    # Llevar a posicion inicial y liberar servomotores para guiado manual
    mc.send_angles([0, 0, 0, -90, 0, 0], 40)
    time.sleep(2.0)
    mc.release_all_servos()
    print("[OK] Servomotores liberados. Puedes guiar el brazo con la mano.\n")
    print("Instrucciones:")
    print("  1. Coloca la pieza ID 1 en un punto de la mesa (usa entre 6 y 9 puntos distintos).")
    print("  2. Mueve manualmente la pinza hasta tocar el centro superior de la pieza.")
    print("  3. Retira tu mano de la camara, presiona ENTER para capturar.")
    print("  4. Escribe 'fin' cuando tengas al menos 5 puntos.\n")

    puntos_xys = []
    puntos_j = []

    while True:
        cmd = input(f"[Punto {len(puntos_xys) + 1}] Presiona ENTER para capturar (o 'fin' para calcular): ").strip().lower()
        if cmd == 'fin':
            if len(puntos_xys) < 5:
                print(f"[AVISO] Necesitas al menos 5 puntos (llevas {len(puntos_xys)}).")
                continue
            break

        angulos = None
        for _ in range(5):
            angulos = mc.get_angles()
            if angulos and len(angulos) == 6:
                break
            time.sleep(0.1)

        if not angulos or len(angulos) != 6:
            print("[ERROR] No se pudieron leer los angulos del brazo. Intenta de nuevo.")
            continue

        print("  -> Aparta el brazo levemente si tapa la camara y espera 1 segundo...")
        time.sleep(1.2)
        vis = leer_promedio_husky(husky, ID_OBJETIVO, muestras=10)
        if vis is None:
            print("[ERROR] HuskyLens no detecto ID 1 de forma estable. Reintenta este punto.")
            continue

        x_p, y_p, s_p = vis
        j1, j2, j3 = float(angulos[0]), float(angulos[1]), float(angulos[2])
        puntos_xys.append([x_p, y_p, s_p])
        puntos_j.append([j1, j2, j3])
        print(f"  [CAPTURED] Pixel=({x_p:.1f}, {y_p:.1f}), Area={s_p:.0f}  <-->  J1={j1:.2f}°, J2={j2:.2f}°, J3={j3:.2f}°\n")

    coef, rmse = ajustar_ridge_3_variables(puntos_xys, puntos_j, alpha=ALPHA_RIDGE)

    data_calib = {
        "tipo_modelo": "lineal",
        "metodo": "ridge_3_variables",
        "alpha_ridge": ALPHA_RIDGE,
        "variables": ["1", "x", "y", "s"],
        "puntos": len(puntos_xys),
        "rmse_deg": round(rmse, 4),
        "coef": np.round(coef, 6).tolist()
    }

    with open(RUTA_CALIB, 'w', encoding='utf-8') as f:
        json.dump(data_calib, f, indent=2)

    mc.focus_servo(1)
    mc.send_angles([0, 0, 0, -90, 0, 0], 40)
    print(f"\n[EXITO] Calibracion Ridge (3 variables) guardada en {RUTA_CALIB}")
    print(f"        Puntos: {len(puntos_xys)} | RMSE: {rmse:.3f}° | Modelo: lineal")


if __name__ == '__main__':
    main()
EOF
chmod +x /home/er/autocalibrar_homografia.py