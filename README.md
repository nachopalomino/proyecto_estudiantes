# Proyecto: Predicción del rendimiento académico de estudiantes

Este proyecto aborda un dataset simulado de estudiantes con el objetivo de:
- **Regresión:** predecir la nota final (0–100).
- **Clasificación:** predecir si un estudiante aprueba o no (nota ≥ 60).

Se han desarrollado notebooks para cada fase:  
1. **01_EDA** – Análisis exploratorio de datos  
2. **02_Preprocesamiento** – Preparación de variables  
3. **03_Modelo_Regresion** – Regresión lineal  
4. **04_Modelo_Clasificacion** – Regresión logística  
5. **05_Modelo_Random_Forest** - Regresión no Lineal Regresión y Clasificación (default + tunning)

Los resultados se guardan en la carpeta `results/` y las gráficas en `results/figures/`.

---

## 1. Análisis Exploratorio (EDA)

**Insights principales:**
- Mayor correlación con la nota final:  
  - `horas_estudio_semanal` (0.51)  
  - `nota_anterior` (0.47)  
  - `tasa_asistencia` (0.32)  
- La variable **edad** y las horas de sueño no muestran relación relevante con el rendimiento.  
- La distribución de `nota_final` es aproximadamente normal, centrada en 70–75.  
- La clase `aprobado` está **desbalanceada**: la mayoría de estudiantes aprueban (>85%).  
- Estilos de aprendizaje: predominio visual, seguido de auditivo.  
- Horario de estudio preferido: más frecuente tarde y noche.  
- La mayoría de alumnos reporta un nivel de dificultad “medio”.  
- Se detectan **outliers** en `horas_estudio_semanal` (>20h/semana) y en `nota_final` (notas muy bajas y 100).

**Figuras clave:**
- `results/figures/correlaciones.png`  
- `results/figures/target_aprobado.png`  

---

## 2. Preprocesamiento

- Variables numéricas: imputación por **mediana** + estandarización (`StandardScaler`).  
- Variables categóricas: imputación por **moda** + **OneHotEncoding**.  
- Se genera automáticamente la variable `aprobado` (=1 si `nota_final` ≥ 60).  
- Este esquema se implementó en un `ColumnTransformer` reutilizable para ambos modelos.

---

## 3. Modelo de Regresión (Regresión Lineal)

**Métricas:**
- Cross-validation R²: 0.36 (±0.03)  
- Test R²: 0.36  
- Test RMSE: 7.25 puntos  

**Interpretación:**
- El modelo explica aproximadamente el 36% de la variabilidad de la nota final.  
- El error medio es de ±7 puntos, moderado en relación al rango (0–100).  
- Tiende a **subestimar notas altas y sobreestimar notas bajas**.  

**Análisis de residuos:**
- Los residuos se distribuyen alrededor de 0, sin patrón sistemático → la linealidad se cumple razonablemente.  
- Se observa dispersión amplia y algunos outliers (residuos hasta ±20).  

**Figuras clave:**
- `results/figures/reg_real_vs_pred.png`  
- `results/figures/reg_residuos_vs_pred.png`  

---

## 4. Modelo de Clasificación (Regresión Logística)

**Métricas:**
- Cross-validation AUC: 0.81 (±0.02)  
- Test Accuracy: 69.5%  
- Test Precision (aprobado): 94.1%  
- Test Recall (aprobado): 70.6%  
- Test F1: 0.81  
- Test AUC: 0.81  

**Interpretación:**
- El modelo distingue bien entre aprobados y suspensos (AUC=0.81).  
- Es **muy fiable prediciendo aprobados** (precisión alta del 94%).  
- Sin embargo, deja escapar ~29% de aprobados reales (recall=70%).  
- Tendencia conservadora: minimiza falsos positivos pero a costa de falsos negativos.  

**Figuras clave:**
- `results/figures/cls_confusion_matrix.png`  
- `results/figures/cls_roc_curve.png`  

---

## 5. Modelo no Lineal Random Forest Regresión (default)

**Métricas**
- Test RMSE: 7.37  
- Test R²: 0.336  

**Interpretación**
- El Random Forest con parámetros por defecto obtiene un rendimiento inferior al modelo lineal.  
- Explica menos variabilidad y presenta mayor error medio. Esto sugiere que con los hiperparámetros estándar el modelo está 
en **underfitting**, incapaz de aprovechar relaciones más complejas.

**Figuras clave**
- `results/figures/rf_reg_real_vs_pred.png`  

## 6. Modelo no lineal Random Forest Regresión (tuning)

**Métricas**
- Test RMSE: 7.31  
- Test R²: 0.347  

**Interpretación**
- Tras el **ajuste de hiperparámetros**, el Random Forest mejora ligeramente respecto a la versión por defecto, pero sigue sin superar a la regresión lineal.  
- Las variables más influyentes resultaron ser:  
1. Horas de estudio semanal (~50%)  
2. Nota anterior (~25%)  
3. Tasa de asistencia (~15%)  

- El resto de variables tienen un peso marginal. Esto confirma que la relación entre predictores y nota final es esencialmente **lineal**, y que un modelo más complejo no añade ventaja.

**Figuras clave**
- `results/figures/rf_reg_tuned_real_vs_pred.png`  
- `results/figures/rf_reg_tuned_importances.png`  

## 7. Random Forest Classifier (default)

**Métricas**
- Test Accuracy: 0.910  
- Test Precision: 0.909  
- Test Recall: 1.000  
- Test F1: 0.952  
- Test AUC: 0.757  

**Interpretación**
- Excelente equilibrio entre precisión y recall, con un F1 muy alto (0.95).  
- Recall=1.00 → detecta **todos los aprobados**, sin falsos negativos.  
- Sin embargo, AUC=0.76 es inferior al de la logística (0.81), lo que indica menor capacidad discriminativa global.  
- Compensa discriminación con recall perfecto.  

**Figuras clave:**
- `results/figures/rf_cls_confusion_matrix.png`
- `results/figures/rf_cls_roc_curve.png`

## 8. Random Forest Classifier (tuning)

**Métricas**
- Test Accuracy: 0.785
- Test Precision: 0.920
- Test Recall: 0.833
- Test F1: 0.875
- Test AUC: 0.733

**Interpretación**
- El modelo tuneado mejora el equilibrio entre precisión y recall respecto a la logística, reduciendo falsos negativos y logrando un F1 superior (0.87).
- Sin embargo, el AUC (0.73) es inferior al de la regresión logística (0.81), lo que indica menor capacidad discriminativa global.
- Es más adecuado cuando se prioriza detectar la mayoría de los aprobados, incluso si se sacrifica parte de la discriminación general.

**Figuras clave:**
- `results/figures/rf_cls_tuned_confusion_matrix.png`
- `results/figures/rf_cls_tuned_roc_curve.png`

## 9. Conclusiones

- **EDA**: el rendimiento se relaciona principalmente con horas de estudio, nota anterior y asistencia.  
- **Regresión lineal**: poder predictivo limitado (R²=0.36), con error medio de ±7 puntos. Los modelos más complejos probados (Random Forest) no mejoraron el desempeño, lo que confirma que la relación entre predictores y nota final es esencialmente lineal.  
- **Random Forest (default + tunning):** No superan a la regresión lineal, confirmando que la relación entre predictores y nota final es fundamentalmente lineal. El análisis de importancias revela que solo tres variables aportan la mayor parte de la señal predictiva.  
- **Clasificación**: buen desempeño (AUC=0.81), especialmente útil para identificar alumnos aprobados con alta seguridad, aunque con falsos 
negativos elevados.  
- **Clasificación (Random Forest):** El modelo tuneado tiene un mejor equilibrio entre precisión y recall que la regresión logística, pero tiene menor capacidad discriminativa. Es más útil cuando se quiere detectar la mayoría de aprobados.

### Comparación de modelos de regresión

| Modelo                  | Test RMSE | Test R² |
|--------------------------|-----------|---------|
| Regresión Lineal         | **7.25**  | **0.358** |
| Random Forest (default)  | 7.37      | 0.336   |
| Random Forest (tuneado)  | 7.31      | 0.347   |

**Conclusión:**
- La regresión lineal ofrece mejor rendimiento que los modelos Random Forest, incluso tras el tuning.  
- Esto muestra que los datos no contienen suficientes relaciones no lineales para justificar un modelo más complejo.

### Comparación de modelos de clasificación

| Modelo                   | Accuracy | Precision | Recall | F1   | AUC  |
|---------------------------|----------|-----------|--------|------|------|
| Regresión Logística       | 0.695    | 0.941     | 0.706  | 0.806| 0.811|
| Random Forest (default)   | 0.910    | 0.909     | 1.000  | 0.952| 0.757|
| Random Forest (tuneado)   | **0.785**| 0.920     | **0.833**| **0.875**| 0.733|

**Conclusión:**  
- La Regresión Logística logra mejor AUC (0.81), mostrando mayor capacidad discriminativa global. 
- El Random Forest default logra el mejor F1 (0.95) y recall perfecto, detectando todos los aprobados aunque con menor AUC (0.76). 
- El Random Forest tuneado mejora en recall y F1 respecto a la logística, pero no alcanza al RF default.  
- La elección depende del objetivo:  
  - **Máxima discriminación global → Logística.**  
  - **Detectar todos los aprobados → RF default.**
  - **Compromiso entre precisión y recall → RF tuneado.**

---

## 10. Conclusión Global

En este dataset, los **modelos simples (lineales)** rinden tan bien o incluso mejor que los modelos complejos (Random Forest) en **regresión**.
Esto sugiere que no hay relaciones no lineales significativas y que el éxito depende sobre todo de variables clásicas y directas: horas de estudio, nota anterior y asistencia.

En **clasificación**, los **Random Forest** superan a la regresión logística en recall y F1, siendo más efectivos para detectar aprobados, aunque sacrifican discriminación global (AUC). La **logística** sigue siendo más estable si se busca máxima capacidad discriminativa.

---

## 11. Requisitos

Instalar dependencias con:
```bash
pip install -r requirements.txt
