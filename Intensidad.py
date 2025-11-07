import numpy as np
import matplotlib.pyplot as plt


distancia = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]
intensidad = [920, 610, 455, 360, 300, 260, 225, 200, 180, 165, 150, 140]


X = np.array(distancia)
Y = np.array(intensidad)

print("--- Análisis de Regresión Lineal (Intensidad vs. Distancia) ---")


corr_matrix = np.corrcoef(X, Y)
pearson_r = corr_matrix[0, 1]

print(f"\n2. Coeficiente de Correlación de Pearson (r): {pearson_r:.4f}")


m, b = np.polyfit(X, Y, 1)


Y_predicha = m * X + b       
Y_media = np.mean(Y)         

RSS = np.sum((Y - Y_predicha)**2) 
TSS = np.sum((Y - Y_media)**2)    
r2 = 1 - (RSS / TSS)

print(f"\n3. Recta de Regresión y R^2:")
print(f"   Pendiente (m): {m:.4f}")
print(f"   Ordenada al origen (b): {b:.4f}")
print(f"   Ecuación: Y = {m:.4f}X + {b:.4f}")
print(f"   Coeficiente de Determinación (R^2): {r2:.4f}")
print("\n1. Generando diagrama de dispersión...")
plt.figure(figsize=(10, 6))

plt.scatter(X, Y, color='blue', label='Datos Originales (Distancia, Intensidad)')

plt.plot(X, Y_predicha, color='red', linestyle='-', 
         label=f'Recta de Regresión: Y = {m:.2f}X + {b:.2f}')

plt.title(f'Diagrama de Dispersión y Regresión Lineal\n(r = {pearson_r:.4f} | R^2 = {r2:.4f})', fontsize=14)
plt.xlabel('Distancia (m)', fontsize=12)
plt.ylabel('Intensidad de Luz (lux)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()


plt.show()


