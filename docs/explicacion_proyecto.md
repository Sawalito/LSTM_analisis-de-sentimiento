# Reconocimiento de emociones en la voz: explicación del proyecto

Guía de estudio para la presentación final. Tiene tres partes:

1. Revisión de `presentacion_final_resumida.pdf` contra los puntos que pide la entrega.
2. El proyecto explicado paso a paso: datos, protocolo, cada modelo y sus decisiones de diseño, y por qué
   a la SVM le va bien.
3. Las conclusiones importantes con su contexto, y preguntas probables con su respuesta.

Todas las cifras salen de `resultados_final/` y coinciden con el reporte y la presentación. Accuracy con
actores no vistos, promedio de 6 folds.

---

## Parte 1. Revisión de la presentación resumida (25 diapositivas)

| Punto que pide la entrega | ¿Se cumple? | Dónde | Observación |
|---|---|---|---|
| Casos de éxito | Sí, pero solo uno | Diap. 22 (ejemplo 1) | La rúbrica dice "casos" en plural. Conviene recuperar el ejemplo de **asco** (éxito por firma acústica, los tres modelos aciertan) de la versión larga. |
| Ejemplos concretos | Sí | Diap. 22–23 | Cada ejemplo tiene archivo, actor, espectrograma, probabilidades y la predicción de los 3 modelos. Bien. |
| Áreas de posible mejora | Sí, pero solo una | Diap. 23 (ejemplo 2) | Falta el ejemplo del **error con mucha confianza** (miedo predicho como tristeza con 99.4 %, que la LogReg base sí acertaba). Es el que justifica la sugerencia de combinar modelos. Las diap. 20–21 (confusión y recall) muestran los errores en agregado, y eso ayuda. |
| Justificación de las decisiones de diseño | Sí | Diap. 6, 8, 9, 11, 16, 24 | La tabla de la diap. 24 resume bien decisión → evidencia. La versión resumida quitó la tabla de **por qué cada hiperparámetro de la red a priori** (lr, weight decay, máscara…). Si preguntan "¿por qué esos valores?", la respuesta está en la Parte 2 de este documento. |
| A qué se deben los éxitos | Sí | Diap. 24 (columna "Éxitos") | Bien: conocimiento externo, quitar al hablante, usar solo la voz, metodología. |
| A qué se deben las limitaciones | Parcial | Diap. 25 | Se enumeran las limitaciones, pero casi no se dice **su causa**. Falta: (a) por qué cae en SAVEE (otro acento, micrófono, frases y estilo de actuación); (b) por qué la valencia es difícil (las pistas acústicas de agrado o desagrado son más sutiles que las de energía, y las dos frases de RAVDESS son neutras, sin contenido que ayude); (c) por qué varía tanto entre folds (hay actores cuya manera de actuar se parece poco a la del resto). Basta media línea por cada una. |
| Conclusiones | Sí | Diap. 25 | Son 5 y son claras. Se podría añadir "la activación está casi resuelta (96.0 %)", que hoy solo aparece como limitación. |
| Sugerencias de mejora | Débil | Diap. 25, una sola línea | Solo 3 sugerencias, en letra pequeña al pie. Faltan dos que salen de los propios resultados: incorporar la **calibración con ~16 clips** del hablante como paso del sistema, y **combinar modelos con errores distintos** (ejemplo del error confiado). Conviene que se vean como lista. |

### Errores o detalles a corregir

1. **Diap. 18: aparece "AUC nan"** en las barras de la LogReg y la CNN sobre el vector plano. Esos modelos
   vienen de la búsqueda original, que no guardó probabilidades. Ya lo corregí en
   `scripts/figuras_final.py`: ahora dice "sin AUC". La figura `latex/figures/final_comparacion.pdf` está
   regenerada. No tengo el `.tex` de la versión resumida; hay que recompilarla con la figura nueva.
2. **Diap. 13 contra la diap. 14:** la tabla de la diap. 13 da 88.7 % y 83.0 %, y la diap. 14 da 88.4 % y
   82.8 %. No es un error: la diap. 13 se mide sobre 1392 clips (sin los 48 de calibración), para comparar los
   tres escenarios con los mismos clips. Lo dice el primer bullet, pero preparen la respuesta porque es una
   pregunta probable.
3. **Diap. 17–18:** las capas ponderadas (89.0 %) encabezan la tabla, pero el "mejor modelo" es la selección
   anidada (88.4 %). La razón: las capas ponderadas no ganan de forma consistente (4 de 6 folds con
   normalización, 2 de 6 sin ella). Es un empate, y la cifra principal es la del procedimiento fijado de
   antemano. Si no, estaríamos eligiendo el máximo con la prueba.

---

## Parte 2. El proyecto paso a paso

### 2.1 Qué problema resolvemos

Dado un clip de voz de **una persona que el modelo nunca escuchó**, decir cuál de 8 emociones expresa:
neutral, calma, alegría, tristeza, enojo, miedo, asco o sorpresa.

- Es **clasificación multiclase**, no regresión: las etiquetas son categorías sin orden y RAVDESS no trae
  valores continuos (como "nivel de agrado del 1 al 10").
- Azar: 12.5 %.

**Métricas** (todas se calculan en cada fold y se promedian):

- **Accuracy:** ¿la emoción con más puntaje es la correcta?
- **F1 macro:** lo mismo, pero cada emoción pesa igual. Importa porque neutral tiene la mitad de clips (96
  contra 192).
- **AUC macro (uno contra el resto):** ¿la clase correcta recibe más puntaje que las demás, sin importar el
  umbral? Mide si el modelo **ordena** bien.
- **Top-2:** ¿la correcta está entre las dos primeras?

> Por qué un modelo puede tener AUC alto y accuracy baja: la SVM base tiene AUC 0.864 pero accuracy 51.6 %.
> Casi siempre pone la emoción correcta "arriba", pero no en primer lugar: la confunde con una vecina de
> energía parecida (top-2 = 73.0 %). El AUC premia ordenar bien; la accuracy exige ganar.

### 2.2 Datos

- **RAVDESS:** 1440 clips de habla actuada de 24 actores (12 mujeres y 12 hombres) y 2 frases en inglés.
- **Diseño:** 8 emociones × 2 intensidades × 2 repeticiones. Neutral no tiene intensidad fuerte, por eso tiene
  menos clips.
- **Formato:** WAV a 48 kHz de 2.9 a 5.3 s. Las etiquetas vienen codificadas en el nombre del archivo.
- **Almacenamiento:** el audio está en un bucket de Supabase y los metadatos en una tabla de solo lectura; el
  código descarga bajo demanda.

**Hallazgos del EDA y la decisión que provocó cada uno:**

| Hallazgo | Decisión |
|---|---|
| Neutral tiene la mitad de clips | Reportar F1 macro además de accuracy |
| ~50 % de cada clip es silencio | Promediar solo sobre los tramos con voz |
| La energía es el descriptor que más separa (ε² = 0.446), pero ninguno separa las 8 clases solo | Modelos multivariados, no reglas por umbral |
| Los "atípicos" de energía son emociones intensas | Conservarlos: son información, no ruido |
| En el t-SNE, los puntos se agrupan por hablante y género, no por emoción (F0 de 149 Hz en hombres contra 257 Hz en mujeres) | Evaluar con actores no vistos y normalizar por hablante |

Este último hallazgo es el más importante de todo el proyecto: **la voz de cada persona pesa más que su
emoción**. Casi todas las decisiones posteriores salen de ahí.

### 2.3 Protocolo de evaluación (la "metodología limpia")

**Problema de la referencia de Kaggle.** Reportaba ~90 % porque aumentaba los datos *antes* de dividir y
mezclaba hablantes. Copias casi idénticas de un mismo clip caían en entrenamiento y en prueba, y el modelo
reconocía a la persona y a la grabación, no la emoción. Con actores no vistos, su CNN baja a 34–43 %.

**Nuestro protocolo: validación cruzada anidada por actor.**

```
24 actores → 6 bloques de 4 (1–4, 5–8, …, 21–24)

Para cada bloque (fold externo):
    prueba         = esos 4 actores (se usan UNA sola vez, al final)
    entrenamiento  = los otros 20
        └─ validación interna: GroupKFold(5) por actor sobre esos 20
           → aquí se elige TODO: capa, pooling, clasificador, C, γ, épocas…
    se reentrena con los 20 y se mide en los 4 de prueba
```

- **Por actor:** la prueba siempre es una persona nueva, que es el caso de uso real.
- **Anidada:** si eligiéramos hiperparámetros mirando la prueba, la cifra sería optimista. La prueba solo se
  toca una vez.
- **Una cifra principal fijada de antemano:** se reporta el *procedimiento* "elige con validación interna",
  no el mejor de los 50 modelos que probamos. Por eso el mejor modelo es 88.4 % y no 89.0 %.
- **Aumentación y escalado se ajustan solo con entrenamiento.**

### 2.4 Cuatro representaciones del audio

Un modelo no recibe el audio crudo, sino números que lo resumen:

| Representación | Qué es | Para qué |
|---|---|---|
| **Vector plano (2376)** | Por cada uno de 108 cuadros de ~23 ms: ZCR (qué tan "ruidosa" es la señal), RMS (energía) y 20 MFCC (forma del espectro, el "timbre"), todo concatenado | Es la entrada de la CNN de Kaggle |
| **289 descriptores** | Media y desviación en el tiempo de 40 MFCC, sus deltas (cómo cambian), energía, ZCR, contraste espectral, croma, centroide (brillo), rolloff y log-F0 (tono) | Resumen compacto de todo el clip; no importa *cuándo* ocurre algo |
| **Secuencia 22×108** | Los mismos 2376 valores reacomodados: 22 canales a lo largo de 108 instantes | Darle a la red un eje temporal real |
| **WavLM congelado** | Las capas internas de un transformer preentrenado con 94 mil horas de habla, promediadas en el tiempo | Traer conocimiento de miles de voces, que es lo que 24 actores no dan |

### 2.5 Normalización por hablante

$$\tilde{x} = \frac{x - \mu_{\text{actor}}}{\sigma_{\text{actor}}}$$

A cada rasgo se le resta el promedio *de esa persona* (y se divide entre su desviación). En vez de "este clip
tiene tono de 210 Hz", el modelo ve "este clip tiene un tono más alto de lo normal **para esta persona**".
210 Hz es tono alto para un hombre (mediana 149 Hz) y bajo para una mujer (257 Hz).

- **No usa etiquetas de emoción:** solo audio de la persona.
- **Evidencia de que hace falta:** una LogReg adivina **qué actor habla** (entre 24) con 95.0 % usando los
  descriptores y con 99.9 % usando WavLM. Los rasgos son casi una huella de identidad. Normalizados, esa
  información desaparece.
- **Tres escenarios:**
  - **ninguna** (un clip aislado de alguien nuevo);
  - **transductiva** (60 clips sin etiquetar de la persona, el caso favorable);
  - **calibración** (solo 2 clips neutrales; aquí solo se resta la media, porque la desviación con 2 clips es
    ruido).
- **¿Cuánto audio hace falta?** Con *n* clips al azar de la persona, restando solo la media:
  - 2 clips: 70.9 % (peor que no normalizar);
  - 8 clips: 83.7 % (empata);
  - 16 clips: 86.0 %;
  - 60 clips: 87.7 %;
  - sin normalizar: 82.9 %.

  Con unos 16 clips ya conviene normalizar.

---

## Parte 3. Los modelos, uno por uno

### 3.1 CNN de la referencia (línea base): 39.2 %

- **Qué es:** 5 bloques Conv1D → ReLU → BatchNorm → MaxPool y una capa densa de 512, sobre el vector plano.
  Tiene 656 312 parámetros, el 94 % en la capa densa.
- **Por qué falla:**
  1. **La convolución no recorre el tiempo.** Una convolución 1D supone que valores vecinos están
     relacionados (instantes contiguos). En el vector plano `[ZCR(108) | RMS(108) | MFCC1(t1) … MFCC20(t1) |
     MFCC1(t2) …]`, un filtro de tamaño 5 mezcla coeficientes MFCC distintos y cada 20 valores salta de
     cuadro. El "patrón local" que busca no existe.
  2. **Memoriza.** Llega a 100 % en entrenamiento y a 43 % máximo en validación. Con ~960 clips y 656 mil
     parámetros, aprende a reconocer clips, no emociones.
- **Decisión:** no rediseñarla, sino reemplazarla por una red con la entrada bien formada. Una simple LogReg
  sobre el mismo vector ya la supera (45.1 %).

### 3.2 Regresión logística (LogReg) sobre 289 descriptores: 51.1 %; con normalización, 60.0 %

- **Qué es:** un modelo lineal. Por cada emoción calcula una suma ponderada de los 289 rasgos y las convierte
  en probabilidades con softmax.
- **Hiperparámetro:** solo **C**, el inverso de la regularización (C chico = pesos chicos = modelo más
  simple). La rejilla va de 10⁻⁴ a 1 (5 órdenes de magnitud), de casi constante a casi sin regularizar.
- **Qué eligió la validación:** C = 0.01 en 5 de 6 folds, es decir, **mucha regularización**. Es lo esperable
  con ~1000 clips y 289 rasgos.
- **Por qué está:** es la referencia más simple posible. Además da probabilidades bien calibradas, y por
  eso se usa para los ejemplos y las curvas ROC.

### 3.3 SVM con kernel RBF sobre 289 descriptores: 51.6 %; con normalización, 60.3 %

- **Qué es:** busca la frontera entre clases que deja el **mayor margen** posible con los ejemplos más
  cercanos (los "vectores de soporte"). Con kernel RBF, la frontera puede curvarse: la similitud entre dos
  clips es `exp(−γ·distancia²)`.
- **Hiperparámetros:**
  - **C** ∈ {1, 3, 10, 30}: cuánto castigar los errores de entrenamiento. C grande ajusta más; C chico tolera
    errores a cambio de un margen más amplio.
  - **γ** ∈ {10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³}: qué tan local es la similitud. γ grande hace que cada clip solo se
    parezca a sí mismo (memoriza); γ chico da una frontera suave, casi lineal. La rejilla se centró en
    1/289 ≈ 3.5·10⁻³, el valor estándar con datos estandarizados, y baja un orden de magnitud.
- **Qué eligió la validación:** C = 3 y γ = 10⁻³ en 5 de 6 folds. Es un γ **menor** que el estándar: la
  validación prefirió una frontera suave.

#### ¿Por qué a la SVM le va "tan bien"?

Primero hay que precisar qué tan bien. Con los 289 descriptores, la SVM saca 51.6 %: es 4 veces el azar y
12 puntos más que la CNN de Kaggle, pero lejos del 88 % del mejor modelo. Lo interesante es que un modelo
"clásico" le gane con claridad a una red neuronal. Las razones:

1. **Pocos datos, y la SVM controla su complejidad.** Hay ~960 clips de entrenamiento por fold. La CNN tiene
   656 mil parámetros libres y memoriza. La complejidad de la SVM la limita el **margen**: solo importan los
   clips cercanos a la frontera, y C y γ (elegidos por validación) evitan que se ajuste al ruido.
2. **Optimización convexa.** El problema de la SVM tiene una única solución óptima: no hay mínimos locales, ni
   tasa de aprendizaje, ni épocas, ni semillas. Con dos hiperparámetros, la búsqueda en rejilla es
   exhaustiva y estable. La red tiene ~7 hiperparámetros interactuando y resultados que cambian con la
   semilla.
3. **Recibe una buena representación.** Los 289 descriptores ya hacen el trabajo difícil: resumen todo el
   clip en estadísticas que **no dependen de cuándo** empieza la voz, e incluyen el tono (F0), que el vector
   plano no tiene. La CNN tenía que descubrir esa estructura sola, con una entrada mal formada.
4. **La pérdida hinge es robusta.** Los clips que ya están bien clasificados con margen no influyen; los
   atípicos (emociones muy intensas) pesan menos que en un modelo que intenta ajustar todo.

**La evidencia clave: no es la SVM, es la representación.** En todos los casos, la LogReg (lineal) queda
prácticamente igual que la SVM:

| Representación | LogReg | SVM |
|---|---|---|
| 289 descriptores | 51.1 % | 51.6 % |
| 289 descriptores + norm. | 60.0 % | 60.3 % |
| WavLM (rep. elegida) + norm. | 88.0 % | 87.8 % |

Además, sobre WavLM la validación eligió siempre el **γ más chico** de la rejilla (0.3/d), es decir, una
frontera casi lineal. Conclusión: cuando los rasgos son buenos, las clases quedan casi linealmente
separables y basta un clasificador simple y bien regularizado. **Lo que mueve la aguja es la representación
y la normalización**, no la complejidad del clasificador. Por eso el salto grande del proyecto es de 60 % a
88 % al cambiar los descriptores por WavLM, y no de LogReg a SVM.

### 3.4 Red Conv1D + BiLSTM sobre la secuencia: 53.0 %; con normalización, 62.2 %

Es la red "bien hecha" que reemplaza a la CNN. Arquitectura (96 520 parámetros, 7 veces menos que la CNN):

```
Entrada 22 canales × 108 cuadros  (ZCR, RMS, MFCC1..20 en el tiempo)
 → Conv1D 64 filtros, kernel 5, BatchNorm, ReLU, Dropout 0.2     → 64 × 108
 → Conv1D 64 filtros, kernel 5, BatchNorm, ReLU, MaxPool 2       → 64 × 54
 → BiLSTM 64 unidades por dirección                              → 54 × 128
 → media y máximo en el tiempo                                   → 256
 → Dropout 0.3, Lineal → 8 emociones
```

**Decisiones de diseño y su porqué:**

| Decisión | Por qué |
|---|---|
| Reacomodar el vector como 22 canales × 108 cuadros | Corrige el error de la CNN: ahora la convolución recorre el tiempo |
| Kernel 5 ≈ 115 ms | Del orden de una sílaba: patrones locales de energía y timbre |
| BiLSTM | La emoción vive en la **prosodia** de la frase completa (cómo sube y baja el tono y la energía); la LSTM lee la secuencia hacia adelante y hacia atrás |
| Pooling de media + máximo | Media: el tono general; máximo: el momento más intenso. No importa dónde empieza la voz |
| Sin capa densa grande | Le quita capacidad de memorizar (la densa era el 94 % de la CNN) |
| Time masking (SpecAugment) | Borra al azar hasta 16 cuadros (~370 ms): obliga a no depender de un solo instante |
| Suavizado de etiquetas 0.1 | Evita confianza excesiva entre emociones parecidas |
| AdamW, weight decay 10⁻² | Regularización fuerte: pocos hablantes |
| OneCycle, lr pico 2·10⁻³ | Sube y baja la tasa de aprendizaje; estándar en redes pequeñas |
| Paro temprano, 40 épocas, paciencia 10 | 4 actores de validación deciden cuándo parar |

**Hiperparámetros: a priori y luego Optuna.** La configuración a priori se fijó con las razones de la tabla,
antes de ver la prueba. Después, Optuna (búsqueda bayesiana TPE, 12 pruebas por fold, con la a priori como
primera) buscó dentro de cada fold. El resultado es instructivo: en validación, Optuna siempre encontró algo
mejor (hasta +10 puntos), pero en prueba quedó por debajo en 5 de 6 folds (60.3 % contra 62.2 %). Con solo
240 clips de validación, el error de estimación (~±3 puntos) es mayor que las diferencias entre
configuraciones, así que la búsqueda elige "la que tuvo suerte". **Los hiperparámetros no son el cuello de
botella de la red.**

**Ablación:**
- Normalizar aporta ~9 puntos.
- La aumentación (ruido y +0.7 semitonos) aporta ~1 punto: son copias del mismo hablante, no voces nuevas.

**¿Por qué la red no llega más lejos?** Aprende desde cero con 24 voces. No tiene de dónde sacar
conocimiento general sobre cómo suena la gente. Eso es justo lo que aporta WavLM.

### 3.5 WavLM congelado + clasificador (el mejor modelo): 88.4 % con normalización; 82.8 % sin ella

**Qué es WavLM.** Un transformer de Microsoft preentrenado **sin etiquetas** con 94 mil horas de habla:
aprendió a predecir partes ocultas del audio, y para eso tuvo que aprender cómo suena la voz humana. Hay dos
tamaños: **Base+** (12 capas, 768 dimensiones) y **Large** (24 capas, 1024).

**Decisiones de diseño:**

| Decisión | Por qué |
|---|---|
| WavLM y no un modelo de emociones | Los modelos ya ajustados para emociones (emotion2vec, checkpoints "-ravdess") pudieron haber visto RAVDESS: sería fuga. WavLM no lo vio |
| **Congelado** (no se reentrena) | Ajustar 95–300 millones de parámetros con 24 hablantes sobreajustaría; además, sin GPU no es viable |
| Usar las capas intermedias | Cada capa codifica algo distinto: las primeras, acústica cruda; las últimas, fonemas y palabras. La emoción (prosodia y timbre) vive en medio. No lo supusimos: lo eligió la validación |
| Pooling solo sobre voz | La mitad del clip es silencio (EDA); promediarlo diluye la representación |
| Clasificador simple (LogReg, SVM o MLP pequeño) | ~1000 ejemplos para 1024–2048 dimensiones: un modelo complejo encima sobreajustaría |

**Selección anidada en dos etapas** (dentro de cada fold, con validación interna):

1. **Representación:**
   - modelo (Base+ o Large);
   - pooling (todo el clip o solo voz, y media o media+desviación);
   - capa (todas: 13 o 25).

   Cada combinación se puntúa con una LogReg (C ∈ {10⁻³, 10⁻², 10⁻¹}).
2. **Clasificador** sobre la representación ganadora:
   - LogReg (7 valores de C);
   - SVM-RBF (C ∈ {1, 3, 10, 30}, γ ∈ {0.3, 1, 3}/d);
   - MLP de una capa (128 o 256 neuronas, 4 valores de regularización α).

**Qué eligió:** en los **18 de 18** folds (6 folds × 3 regímenes) ganó **WavLM Large con pooling sobre la
voz y una capa intermedia (7 a 12 de 24)**. Que la elección sea tan estable indica que es real, no suerte.
El clasificador alternó entre LogReg y SVM (con γ mínimo), con resultados casi iguales; el MLP quedó debajo.

**Resultado:**

| Métrica | Con normalización | Sin normalización |
|---|---|---|
| Accuracy | 88.4 ± 5.1 % | 82.8 ± 6.2 % |
| F1 macro | 0.879 | 0.822 |
| AUC macro | 0.987 | 0.979 |
| Top-2 | 96.7 % | 93.4 % |

Gana a la SVM base en 6 de 6 folds.

### 3.6 Variantes cercanas (sugerencias implementadas)

- **Capas ponderadas (estilo SUPERB):** en vez de elegir una capa, aprende un peso por capa (softmax) junto
  con un clasificador lineal. Da 89.0 % con normalización y 83.4 % sin ella: un **empate** con elegir una
  capa (gana 4/6 y 2/6 folds). Los pesos aprendidos se concentran en las capas intermedias, lo que confirma
  la elección de la validación.
- **Promedio fijo Base+ y Large:** 88.5 %. También empata.
- **Prueba entre corpus (SAVEE):** se entrenó con RAVDESS (7 emociones, sin calma) y se probó en SAVEE (4
  hombres británicos) sin reentrenar. Baja de 84.9 % a 50.0 % (sin normalizar) y de 89.8 % a 50.2 %
  (normalizado), con AUC 0.869–0.889 (azar 14.3 %). El modelo sigue *ordenando* razonablemente, pero sus
  fronteras no se trasladan a otro acento, otras frases y otro estilo de actuación.

### 3.7 La escalera completa

| Paso | Accuracy | Ganancia |
|---|---|---|
| CNN de la referencia (vector plano) | 39.2 % | – |
| 289 descriptores + SVM | 51.6 % | +12.4 |
| + normalización por hablante | 60.3 % | +8.7 |
| WavLM congelado (sin normalizar) | 82.8 % | +22.6 |
| WavLM + normalización (selección anidada) | **88.4 %** | +5.6 |

Todos los pasos se miden con los mismos 6 folds.

---

## Parte 4. Ejemplos concretos

Para mostrar probabilidades reales se usa la variante LogReg de cada modelo (88.0 %, prácticamente igual a la
selección completa). Los casos se eligieron con criterios fijos, no a mano.

1. **Éxito por normalización:** neutral, actor 19. La base predice alegría; WavLM sin normalizar, tristeza;
   con normalización, neutral con 98.6 %. Su forma de decir "neutral" se parecía a otras emociones *de otros
   actores*; medida contra su propia voz, deja de parecerlo.
2. **Éxito por firma acústica:** asco. Los tres modelos aciertan: frase alargada, contornos de tono marcados y
   pausas. El asco fue la emoción más lenta en el EDA.
3. **Área de mejora, valencia:** tristeza, actor 11. El mejor modelo duda entre calma (50.5 %) y tristeza
   (41.1 %): ambas tienen poca energía y tono bajo, y la frase es neutra.
4. **Área de mejora, error con confianza:** miedo con una entrega "quebrada" (una palabra, una pausa de ~1
   s y el resto). El mejor modelo dice tristeza con 99.4 %; la LogReg base acertaba (46.5 % a miedo). Sugiere
   combinar modelos con errores distintos.

---

## Parte 5. Conclusiones importantes, con su contexto

1. **Es clasificación multiclase, y medirla bien cambia todo.** La referencia "90 %" era un artefacto de
   fuga. Con hablantes nuevos y selección anidada, la misma CNN da 39 %. *Contexto:* sin un protocolo
   limpio, cualquier comparación entre modelos habría sido engañosa. Es la base de todo lo demás.
2. **La CNN falla por la entrada, no por falta de ajuste.** Al darle a la red un eje temporal real sube a
   53 %, y la búsqueda de hiperparámetros no ayuda. *Contexto:* antes de afinar un modelo hay que revisar si
   el dato tiene la forma que el modelo supone.
3. **La normalización por hablante es la mejora más general.** Sube todos los modelos, en todos los folds
   (+8.7 la SVM, +9.2 la red, +5.6 WavLM). *Contexto:* los rasgos identifican al actor con 95–100 %; la
   identidad es el principal confusor. *Límite práctico:* requiere unos 16 clips sin etiquetar de la persona;
   con un clip aislado, lo honesto es no normalizar (82.8 %).
4. **El salto grande viene del conocimiento externo.** WavLM congelado pasa de 60 % a 83–88 %. *Contexto:* el
   problema real es que 24 voces no bastan para aprender cómo suena la gente; un modelo que escuchó miles de
   voces aporta justo eso. La complejidad del clasificador casi no importa (LogReg ≈ SVM ≈ MLP).
5. **Lo que falta es la valencia, no la activación.** El mejor modelo acierta el nivel de activación (alta:
   enojo, miedo, alegría, sorpresa; baja: neutral, calma, tristeza, asco) en el **96.0 %** de los clips, y
   el 65.9 % de sus 167 errores queda dentro del mismo grupo de activación: sabe *cuánta* energía hay, pero
   confunde *si es agradable o no*. *Contexto:* la energía se ve en la señal; la valencia depende de pistas
   más sutiles (calidad de voz, microvariaciones), y las frases neutras no ayudan.
6. **Lo aprendido depende del corpus.** En SAVEE cae a ~50 %. *Contexto:* 24 actores, dos frases, un idioma y
   emoción actuada. El 88 % es válido para RAVDESS, no para cualquier voz.

### Limitaciones y a qué se deben

| Limitación | Causa |
|---|---|
| Generaliza poco a otro corpus | Pocos hablantes, voz actuada, 2 frases y un acento: el modelo aprende el "estilo RAVDESS" |
| Confusión de valencia (neutral, calma, tristeza; tristeza y miedo) | Mismo nivel de energía; las pistas de agrado o desagrado son sutiles y las frases no aportan contexto |
| La mejor cifra necesita audio de la persona | La normalización transductiva usa sus 60 clips; con 2 clips la referencia es ruidosa y sesga hacia neutral |
| Varianza entre folds de 3 a 8 puntos | Hay actores atípicos; cada fold tiene solo 4 personas de prueba |
| Búsqueda de la red ruidosa | Solo 4 actores (240 clips) de validación: el error de estimación es mayor que las diferencias |

### Sugerencias

1. Entrenar con varios corpus (RAVDESS, SAVEE, CREMA-D) evaluando por hablante y por corpus.
2. Incorporar la calibración con ~16 clips del hablante como paso del sistema.
3. Ajuste fino parcial de WavLM Large (últimas capas) con GPU.
4. Agregar rasgos de valencia: calidad de voz (jitter, shimmer, relación armónico-ruido) y micro-prosodia.
5. Combinar modelos con errores distintos (descriptores + WavLM).

---

## Parte 6. Preguntas probables y cómo responderlas

**¿Por qué no usaron una red más grande o un transformer entrenado desde cero?**
Con 24 hablantes, más parámetros es más memorización: la CNN de 656 mil parámetros llegó a 100 % en
entrenamiento y 39 % en prueba. Lo que faltaba era conocimiento de muchas voces, y eso lo da WavLM
preentrenado.

**¿Cómo eligieron los hiperparámetros?**
Nada a mano ni con la prueba. Cada valor se eligió con validación interna por actor (GroupKFold(5)) dentro de
cada fold, sobre rejillas con un rango justificado (por ejemplo, γ alrededor de 1/d, el valor estándar con
datos escalados, y C en varios órdenes de magnitud). En la red, la configuración a priori tiene una
justificación por parámetro y compitió contra Optuna.

**¿Por qué el AUC es tan alto si la accuracy no lo es?**
El AUC mide si la clase correcta queda por encima de las demás; la accuracy, si queda primera. Un modelo puede
ordenar bien y aun así perder el primer lugar contra una emoción vecina.

**¿La normalización no es trampa?**
No usa etiquetas de emoción, solo audio de la persona. Es como calibrar un micrófono. Por eso reportamos
también la cifra sin normalizar (82.8 %) y cuánto audio hace falta (~16 clips).

**¿Por qué 88.4 % y no 89.0 %, si las capas ponderadas dan más?**
Porque 88.4 % es el procedimiento fijado de antemano. Las capas ponderadas no ganan consistentemente (4 de 6
folds), y elegir el máximo después de ver la prueba inflaría el resultado.

**¿Por qué la diap. 13 dice 88.7 % y la 14 dice 88.4 %?**
La 13 compara los tres escenarios sobre los mismos 1392 clips (quitando los 48 de calibración); la 14 usa los
1440.

**¿Sirvió la aumentación?**
Poco, ~1 punto: el ruido y el cambio de tono crean copias del mismo hablante, no voces nuevas, y el problema
era la falta de voces.
