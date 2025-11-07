import numpy as np
import matplotlib.pyplot as plt
velocidad= [
    1.2, 2.3, 3.1, 1.5, 2.6, 3.3, 1.8, 2.9, 3.6, 1.0, 
    2.1, 3.2, 1.6, 2.4, 3.4, 1.9, 2.5, 3.0, 1.4, 2.7, 
    3.5, 1.1, 2.2, 3.7, 1.7, 2.8, 3.8, 1.3, 2.0, 3.9
]

energia = [
    1.3, 5.4, 9.1, 2.2, 6.8, 9.7, 3.1, 8.4, 11.0, 0.9, 
    4.5, 9.5, 2.8, 6.3, 10.3, 3.7, 6.9, 8.9, 2.1, 7.6, 
    10.8, 1.1, 5.0, 11.5, 3.0, 8.0, 12.0, 1.8, 4.0, 12.3
]

X = np.array(velocidad)
Y = np.array(energia)
covariance_matrix = np.cov(X, Y)
covariance_xy = covariance_matrix[0, 1]
std_x = np.std(X, ddof=1)
std_y = np.std(Y, ddof=1)
pearson_r = covariance_xy / (std_x * std_y)
print("El coeficiente de correlación de Pearson es:", pearson_r)
m, b = np.polyfit(velocidad, energia, 1)

print(f"Pendiente (m): {m:.4f}")
print(f"Ordenada al origen (b): {b:.4f}")
print(f"La ecuación de la recta de regresión es: Y = {m:.4f}X + {b:.4f}")
m = 4.1379
b = -3.8046
pearson_r = 0.9973
plt.scatter(velocidad, energia, color='blue', alpha=0.7, label='Puntos de Datos')
X_line = np.array(velocidad)
Y_predicha = m * X_line + b
plt.plot(X_line, Y_predicha, color='red', linestyle='-', label=f'Recta de Regresión: Y = {m:.2f}X {b:.2f}')

plt.title(f'Diagrama de Dispersión con Recta de Regresión\nCorrelación de Pearson (r): {pearson_r:.4f}')
plt.xlabel('velocidad')
plt.ylabel('energia cinetica')
plt.savefig('diagrama_dispersion_regresion.png')
plt.legend()
plt.grid()
plt.show()
b, a = np.polyfit(X, Y, 1)
Y_pred = b * X + a

Y_mean = np.mean(Y)

SCT = np.sum((Y - Y_mean) ** 2)

SCE = np.sum((Y_pred - Y_mean) ** 2)

SCR = np.sum((Y - Y_pred) ** 2)
R2 = SCE / SCT

print(f"Suma de los Cuadrados Totales (SCT): {SCT:.4f}")
print(f"Suma de los Cuadrados Explicada (SCE): {SCE:.4f}")
print(f"Suma de los Cuadrados de los Residuos (SCR): {SCR:.4f}")
print(f"Coeficiente de determinación (R^2): {R2:.4f}")

