from sklearn.svm import SVC

# 1. DATOS DE EJEMPLO
X = [[1, 2], [1, 4], [2, 2], 
     [8, 9], [9, 8], [9, 9]]
y = [0, 0, 0, 1, 1, 1]

# 2. CREAR EL MODELO
# kernel='linear' crea una simple línea recta para separar los datos
svm = SVC(kernel='linear')

# 3. ENTRENAR EL MODELO
svm.fit(X, y)

# 4. PRUEBA EN VIVO
# Este punto [8, 8] está claramente en la zona del Grupo B (1)
nuevo_punto = [[8, 8]]
prediccion = svm.predict(nuevo_punto)

print(f"Predicción SVM para el punto {nuevo_punto[0]}: Clase {prediccion[0]}")