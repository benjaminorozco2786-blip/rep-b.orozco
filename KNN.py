from sklearn.neighbors import KNeighborsClassifier

# 1. DATOS DE EJEMPLO (Súper sencillos)
# Tenemos dos grupos en un plano (x, y)
X = [[1, 2], [1, 4], [2, 2],   # Grupo A: Puntos con valores bajos
     [8, 9], [9, 8], [9, 9]]   # Grupo B: Puntos con valores altos

# Etiquetas: 0 para Grupo A, 1 para Grupo B
y = [0, 0, 0, 1, 1, 1] 

# 2. CREAR EL MODELO
# k=3 significa que mirará a los 3 vecinos más cercanos
knn = KNeighborsClassifier(n_neighbors=3)

# 3. ENTRENAR EL MODELO
knn.fit(X, y)

nuevo_punto = [[2, 3]]
prediccion = knn.predict(nuevo_punto)

print(f"Predicción KNN para el punto {nuevo_punto[0]}: Clase {prediccion[0]}")