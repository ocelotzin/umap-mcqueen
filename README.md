# umap-mcqueen

Clasificador de espigas (*spike sorter*) **en línea**, escrito en Rust. Entrena una vez una red neuronal que aproxima
UMAP (**UMAP paramétrico**, con [`fast-umap`](https://crates.io/crates/fast-umap)) y con ella proyecta cada forma
de onda nueva a un plano en tiempo constante. Sobre ese plano, cada espiga toma la etiqueta de sus vecinas recientes;
las que quedan lejos de toda unidad se acumulan y, si forman un grupo denso, nacen como unidad nueva. Una auditoría
periódica corrige uniones y separaciones y, dentro de cada grupo, una mezcla de gaussianas sobre las formas de onda
separa neuronas que el plano solapa. Funciona como programa de terminal y como motor `engine='umap'` del Peeler de
[tridesclous](https://github.com/tridesclous/tridesclous).

![Salida de la CLI para un lote: encaje coloreado, raster y formas de onda](img/graf-terminal.png)

*Salida de la CLI para un lote: a la izquierda, el encaje 2D con una etiqueta por color (ruido en gris); a la derecha,
el raster del lote y sus formas de onda con la media de cada etiqueta.*

La explicación completa (teoría de PCM, GMM, distancia de Mahalanobis y EROLSC, pseudocódigo, parámetros y
resultados) está en el documento *umap-mcqueen: explicación del método y del programa*. Este README resume lo
necesario para entender y usar el programa.

-----

## Qué es el *spike sorting*

Un electrodo extracelular registra a la vez la actividad de varias neuronas cercanas. Cada potencial de acción aparece
en la señal como una deflexión breve (1–2 ms), una **espiga**, cuya forma depende de la geometría de la neurona y de su
distancia y orientación respecto al electrodo. El *spike sorting* asigna cada espiga detectada a la neurona que la
produjo, bajo la hipótesis de que una misma neurona produce formas de onda parecidas entre sí y distintas de las de
sus vecinas. La cadena clásica tiene cuatro pasos:

1. **Filtrado** pasa banda (típicamente 300–6000 Hz), para quitar los potenciales de campo local.
2. **Detección** por umbral, usualmente un múltiplo de una estimación robusta del ruido, σ̂ = mediana(|x|)/0.6745.
3. **Extracción de rasgos**: cada espiga se recorta en una ventana de *d* muestras (≈ 30–90) y se reduce a pocas
   dimensiones (PCA, ondículas, …).
4. **Agrupamiento** en el espacio de rasgos; cada grupo es una **unidad**, idealmente una neurona.

### Antecedentes

Los primeros métodos usaban discriminadores de ventana y plantillas fijadas a mano. Lewicki (1998) planteó el problema
como uno de modelos de mezcla: cada neurona es una componente con su plantilla y su covarianza de ruido. *Wave_clus*
(Quiroga et al., 2004) combinó ondículas con agrupamiento superparamagnético, sin fijar de antemano el número de
neuronas, y Wood y Black (2008) lo dejaron como una variable más con una mezcla de proceso de Dirichlet. Con las sondas
de alta densidad llegaron los métodos por plantillas y GPU: Kilosort, MountainSort y, en Python, tridesclous y
SpikeInterface, que unifica la ejecución y la comparación de todos ellos.

**UMAP + HDBSCAN.** Una línea más reciente sustituye PCA por una reducción no lineal. [UMAP](https://arxiv.org/abs/1802.03426)
construye un grafo difuso de *k* vecinos y busca un encaje de baja dimensión cuyo grafo se le parezca; abre los valles
de densidad entre neuronas. HDBSCAN agrupa por densidad sin conocer el número de grupos y marca como ruido lo que no
pertenece a ninguno. La combinación se volvió una receta frecuente, pero tiene dos limitaciones para trabajar en línea:

- UMAP estándar es **transductivo**: el encaje existe solo para los puntos con que se ajustó, y proyectar uno nuevo
  requiere optimizar de nuevo.
- HDBSCAN es **por lotes**: reajustarlo en cada lote renumera los grupos y pierde la identidad de cada neurona.

umap-mcqueen resuelve la primera con [UMAP paramétrico](https://arxiv.org/abs/2009.12981) (una red
*f*<sub>θ</sub>: ℝ<sup>d</sup> → ℝ<sup>2</sup> entrenada con la pérdida de UMAP: proyectar una espiga es una sola
pasada hacia delante) y la segunda con un agrupador en línea que usa HDBSCAN solo en momentos puntuales y conserva las
identidades.

### *Spike sorting* en línea

En línea, la etiqueta de cada espiga se decide poco después de detectarla, sin conocer el resto del registro. Es lo
que piden las interfaces cerebro–computadora, los experimentos de lazo cerrado y la supervisión durante la sesión. Las
condiciones son: **latencia acotada** (seguir el ritmo de miles de espigas por segundo), **memoria acotada**, **una sola
pasada**, **no estacionariedad** (las formas derivan, aparecen y se silencian neuronas) e **identidad estable** (la
unidad 3 de este minuto es la misma neurona que la del minuto anterior).

OSort (Rutishauser et al., 2006) compara cada espiga con los centros de las unidades y crea una nueva si ninguna está
cerca; Calabrese y Paninski (2011) siguen la deriva con una mezcla de gaussianas y un filtro de Kalman; tridesclous
ofrece un *OnlinePeeler* que resta plantillas de un catálogo obtenido fuera de línea. Todos deciden lo mismo para cada
espiga nueva: *¿pertenece a una unidad conocida o es algo nuevo?* EROLSC (Ibrahim, Du y Keller, 2018) lo resuelve con
PCM, mezclas de gaussianas y distancia de Mahalanobis; umap-mcqueen toma de él la idea central —detectar cambios a
partir de los puntos atípicos— y la adapta al encaje de UMAP. EROLSC también está implementado y se puede elegir como
agrupador (`--agrupador erolsc`).

-----

## Cómo funciona umap-mcqueen

![Flujo de una espiga por umap-mcqueen](img/flujo.png)

*Flujo de una espiga. En línea discontinua, lo que se fija una vez con el entrenamiento y viaja en el manifiesto del
modelo.*

1. **Entrenamiento.** Con las primeras `--train` formas de onda se entrena la red de UMAP. Se guardan los pesos
   (`<base>.bin`) y un manifiesto (`<base>.json`) con la configuración, la semilla, la huella SHA-256 de los datos y
   las dos referencias de normalización. Cargar un modelo es una carga **verificada**: falla si el manifiesto no
   corresponde a los pesos o a la dimensión de entrada.
2. **Normalización con referencia fija.** La entrada y el encaje se normalizan con referencias medidas una vez sobre el
   entrenamiento, no por lote: el mismo punto cae siempre en la misma coordenada de [0, 1]², llegue en el lote que llegue.
   La fracción de puntos que se sale de [0, 1] es una señal: si crece, el modelo ya no representa lo que llega.
3. **Proyección.** Cada lote pasa por la red en la GPU (`fast-umap::transform`, backend `wgpu`/Vulkan).
4. **Agrupamiento.** El agrupador (`src/agrupador.rs` y `src/mezcla.rs`) da una etiqueta por espiga (−1 = ruido).
   Los ids de unidad nunca se reutilizan (`src/identidades.rs`).

### El agrupador

Trabaja en dos escalas de tiempo. **Cada espiga** se clasifica en cuanto llega:

![Agrupador: clasificación de cada espiga](img/agrupador-espiga.png)

- **Arranque.** Las primeras 200 espigas se agrupan con HDBSCAN; los grupos llenan la ventana, el ruido va al búfer y
  se mide el `radio` (percentil 99 de la distancia media a las 10 vecinas).
- **Voto k-NN.** Cada espiga busca sus 10 vecinas en una ventana de las últimas 10 000 espigas etiquetadas. Si la
  distancia media pasa del `radio`, es ruido y va al búfer; si no, toma la etiqueta mayoritaria. Solo entra a la
  ventana (y así propaga su etiqueta) si el voto es claro (≥ 0.7).
- **Segundo nivel.** Si el grupo ganador tiene un modelo de mezcla, la espiga se asigna a la subunidad más probable de
  una GMM sobre el PCA local de su forma de onda: así se separan neuronas que el plano solapa.

**Al terminar cada lote** se hace el mantenimiento:

![Agrupador: mantenimiento al terminar cada lote](img/agrupador-lote.png)

- **Nacimientos.** Con ≥ 300 espigas en el búfer, HDBSCAN busca grupos densos; uno lejos de toda unidad
  (mediana > 2 · `radio`) nace con id nuevo, uno pegado a una unidad es su borde y se descarta.
- **Auditoría** (cada 2 000 espigas, en otro hilo). HDBSCAN sobre una muestra de la ventana propone uniones y
  separaciones; por grupo se ajusta PCA local + GMM con BIC y un filtro temporal (dos subgrupos solo son neuronas
  distintas si coexisten en el tiempo). Una propuesta se aplica solo si se repite en 3 auditorías seguidas, y se veta
  una unión que la GMM separa.

En términos de EROLSC, la ventana hace de modelo de los grupos, el `radio` de umbral y el búfer de lista de atípicos;
los nacimientos son la promoción de regiones densas de atípicos. EROLSC literal (PCM + gaussianas con distancia de
Mahalanobis sobre una ventana movible, `src/erolsc.rs`) está disponible con `--agrupador erolsc`.

-----

## Modo de uso

Compilar (ver [Compilar desde un clon limpio](#compilar-desde-un-clon-limpio)) y correr la CLI sobre un CSV de formas
de onda: una espiga por fila, una columna por muestra, sin cabecera.

```bash
# Entrenar con las primeras 2000 formas de onda, guardar el modelo y clasificar el resto por lotes de 200
./target/release/umap-mcqueen Waveforms.csv --train 2000 --lote 200 --semilla 7 --modelo modelos/m7

# Reutilizar un modelo ya entrenado (mismo sistema de coordenadas)
./target/release/umap-mcqueen Otra_sesion.csv --modelo modelos/m7 --cargar

# Exportar una etiqueta por espiga (−1 = ruido) y el encaje, en el orden del CSV
./target/release/umap-mcqueen spikes.csv --train 2000 --etiquetas etiquetas.csv --encaje encaje.csv

# Agrupar con EROLSC en vez de con la propagación por vecindad
./target/release/umap-mcqueen spikes.csv --train 2000 --agrupador erolsc --ventana 2000

# Probar sin datos: 5 grupos simulados (mezclas de t de Student)
./target/release/umap-mcqueen --simular 5 --vectores-sim 20000
```

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--train <n>` | 400 | formas de onda con que se entrena UMAP |
| `--lote <n>` | 200 | tamaño de lote de proyección y agrupamiento |
| `--semilla <n>` | 9999 | semilla del entrenamiento (misma semilla y datos ⇒ mismos pesos) |
| `--modelo <ruta>` / `--cargar` | — | guarda el modelo en `<ruta>.bin` + `<ruta>.json` / lo carga en vez de entrenar |
| `--etiquetas <ruta>` | — | una etiqueta por forma de onda, incluidas las de entrenamiento; la auditoría corre en el mismo hilo (reproducible) |
| `--encaje <ruta>` | — | coordenadas normalizadas de cada forma de onda (requiere `--etiquetas`) |
| `--dims <n>` | 2 | dimensiones del encaje; la gráfica del encaje solo se dibuja en 2D |
| `--agrupador <knn\|erolsc>` | `knn` | propagación por vecindad (la misma de tridesclous) o EROLSC |
| `--ventana <n>` | 2000 | ventana movible de EROLSC |
| `--separacion-hdbscan` | — | separar en la auditoría con HDBSCAN sobre el encaje en vez de con la GMM |
| `--simular <k>`, `--vectores-sim <n>`, `--semilla-sim <n>` | —, 20000, aleatoria | datos simulados en vez de un CSV |

**Lo que se ve.** Por cada lote: una cabecera con el índice, el estado del agrupador y la fracción fuera de [0, 1]; la
proporción de cada etiqueta en una barra de colores; el encaje 2D en braille, una etiqueta por color y el ruido en
gris; el raster del lote y sus formas de onda con la media de cada etiqueta. Al final: el total de puntos, el raster de
toda la sesión y una galería con la media y una muestra de las formas de onda de cada etiqueta. Con los dos
agrupadores las gráficas son las mismas.

**Por carpetas.** `scripts/etiqueta_carpeta.py` corre la CLI sobre todos los `spikes.csv` de una carpeta (en paralelo,
con un modelo por archivo, uno común o uno ya entrenado) y con `--comparar` los evalúa contra `labels.csv`.

**En tridesclous**, ver [El motor `engine='umap'`](#el-motor-engineumap-para-el-peeler-de-tridesclous).

-----

## Validación del rendimiento

La calidad de la clasificación se mide contra una **verdad de campo**: registros híbridos, en los que se insertaron
espigas de neuronas conocidas, y registros simulados.

**Datos.** El registro híbrido de Janelia de la colección `HYBRID_JANELIA` de
[SpikeForest](https://doi.org/10.7554/eLife.55167) (16 canales, 30 kHz, 74 unidades insertadas), en sesiones de 600 s
y 1 200 s, convertido a canales sueltos con `scripts/hibrido_a_monocanal.py`: cada canal produce `spikes.csv` (90
muestras, 3 ms), `labels.csv` (la neurona de cada espiga), `times.csv` y `unidades.csv`, con las unidades visibles en
ese canal (SNR ≥ `--snr-min`). Por defecto cada unidad se realinea con su plantilla usando la etiqueta;
`--alinear-pico` alinea cada espiga a su propio extremo, como un detector, y es la opción realista. Para datos
simulados, ver [Datos simulados con MEArec](#datos-simulados-con-mearec).

**Procedimiento.**

```bash
# 1. Híbrido → canales sueltos con verdad de campo
python3 scripts/hibrido_a_monocanal.py hibrido.nwb --out data/monocanal

# 2. Etiquetar cada canal (UMAP con sus primeras 2000 espigas, semilla 9999) y comparar con labels.csv
python3 scripts/etiqueta_carpeta.py data/monocanal --train 2000 --paralelo 4 --comparar

# 3. Solo comparar (ARI, ARI tolerante a divisiones, pureza, exactitud por neurona)
python3 scripts/compara_etiquetas.py data/monocanal

# 4. Barrer parámetros del agrupador SIN reentrenar UMAP: guardar el encaje una vez...
for d in data/monocanal/canal_*; do
  ./target/release/umap-mcqueen $d/spikes.csv --train 2000 --etiquetas $d/mcqueen_labels.csv --encaje $d/mcqueen_encaje.csv
done
#    ...y correr el agrupador sobre él, sin GPU y en segundos por canal
cargo build --release --example sonda_en_linea
./target/release/examples/sonda_en_linea data/monocanal/canal_0/mcqueen_encaje.csv \
    data/monocanal/canal_0/spikes.csv salida.csv separar_tras=2 auditoria=2000
```

`examples/sonda_contra_referencia.rs` (y `scripts/compara_carpeta.py`, para una carpeta entera) compara la
clasificación en línea con referencias *offline* (PCA + HDBSCAN de toda la sesión, HDBSCAN sobre el encaje) o con la
verdad de un simulador, por tramos de la sesión. Las comparaciones de EROLSC están en
[Reproducibilidad de los reportes](#reproducibilidad-de-los-reportes).

**Métricas.**

- **ARI** (*adjusted Rand index*): acuerdo entre la clasificación y la verdad, corregido por azar (1 = idénticas,
  ≈ 0 = al azar); el ruido cuenta como una etiqueta más. Se reporta la mediana de los canales.
- **ARI de la segunda mitad**: el mismo ARI sobre la segunda mitad de la sesión, el régimen estable (el segundo nivel
  necesita varias auditorías para instalarse).
- **Exactitud por neurona** (criterio de SpikeForest): con la unidad que más espigas comparte con la neurona,
  aciertos / (espigas de la neurona + espigas de la unidad − aciertos). Una neurona está **recuperada** si su
  exactitud es ≥ 0.8.
- **Unidades frente a neuronas**: muchas más unidades que neuronas indica que el método parte de más; muchas menos,
  que fusiona.
- **Techo supervisado**: un *k*-NN (*k* = 15) entrenado con las etiquetas verdaderas, con validación cruzada en 5
  bloques contiguos en el tiempo; indica cuánto se puede recuperar como máximo de cada representación.

**Resultados actuales** (configuración por defecto, mediana de 16 canales):

| | 600 s (66 neuronas) | 1 200 s (67 neuronas) |
|---|---|---|
| Unidades | 64 | 78 |
| ARI de toda la sesión | 0.49 | 0.53 |
| **ARI de la segunda mitad** | **0.60** | **0.63** |
| Neuronas recuperadas (exactitud ≥ 0.8) | 15 | 16 |
| Techo supervisado (*k*-NN) | 0.67 | 0.71 |

El techo sobre el encaje 2D (0.66) es casi igual al de las formas de onda completas (0.67): UMAP conserva casi toda la
información útil, y lo que falta está en el agrupador. Pendiente: evaluar las variantes alineadas sin etiquetas
(`--alinear-pico`).

**Pruebas automáticas.**

```bash
cargo test --release                                  # núcleo, agrupador, EROLSC y semilla (semilla.rs usa la GPU)
cargo test --release --test agrupador                 # solo el agrupador, sin GPU
pytest python/tdc_umap/tests                          # motor de tridesclous, con un clasificador falso
```

-----

## Qué hay en el repositorio

```
umap-mcqueen/
├── Cargo.toml            # el núcleo (biblioteca `umap_mcqueen` + la CLI `umap-mcqueen`) y el workspace
├── Cargo.lock            # uno solo, para los dos crates
├── src/
│   ├── lib.rs            # la biblioteca umap_mcqueen; configuracion() de UMAP
│   ├── main.rs           # la CLI: entrena o carga, proyecta por lotes, agrupa y grafica
│   ├── modelo.rs         # guardado y carga verificada (pesos + manifiesto)
│   ├── normaliza.rs      # normalización de entrada y del encaje con referencia fija
│   ├── agrupador.rs      # clasificación en línea: voto k-NN, nacimientos, auditoría
│   ├── mezcla.rs         # segundo nivel: PCA local + GMM + BIC + filtro temporal
│   ├── erolsc.rs         # EROLSC con ventana movible (--agrupador erolsc)
│   ├── identidades.rs    # ids estables de unidades entre lotes
│   ├── calidad.rs        # calidad sin verdad de campo (ISI, aislamiento, L-ratio…)
│   ├── vista.rs          # encaje, raster y formas de onda en la terminal
│   └── spikesim.rs       # simulador de espigas
├── tests/                # semilla.rs (GPU) y agrupador.rs (sin GPU)
├── examples/             # sondas de diagnóstico (sonda_en_linea, sonda_contra_referencia, sonda_de_erolsc…)
├── scripts/              # etiquetar carpetas, comparar con verdad de campo, híbridos, MEArec
├── analisis/             # informes en R Markdown (comparaciones de EROLSC)
├── img/                  # imágenes de este README
├── tdc_umap/             # el puente a tridesclous: crate `tdc-umap` (pyo3) = módulo de Python `tdc_umap._core`
├── pyproject.toml        # el paquete de Python `tdc_umap`, construido por maturin
└── python/tdc_umap/      # el motor `engine='umap'` para el Peeler de tridesclous, sus herramientas y sus pruebas
```

`tdc_umap` depende del núcleo **como crate** (`umap-mcqueen = { path = ".." }`), no copiando ficheros: el manifiesto
del modelo, la normalización y la configuración de UMAP existen una sola vez, y el `Cargo.lock` del workspace fija
las mismas versiones de `fast-umap`, `burn`, `cubecl` y `hdbscan` para los dos crates. Lo que la CLI guarda, el motor
lo carga con el mismo formato, por construcción.

## Compilar desde un clon limpio

Hace falta `cargo` ≥ 1.85 (`edition = "2024"`; con `rustup` basta) y, para **correr**, una GPU con Vulkan: el
backend es `wgpu`. Compilar no la necesita.

```bash
git clone https://github.com/ocelotzin/umap-mcqueen && cd umap-mcqueen
cargo build --release      # el núcleo, la CLI y tdc_umap; fast-umap llega del fork de abajo, por git
cargo test --release       # las pruebas de normaliza.rs, modelo.rs e identidades.rs, y las de la semilla (usan la GPU)
./target/release/umap-mcqueen Waveforms.csv --train 2000 --lote 200 --semilla 7 --modelo modelos/m7
```

Las opciones de la CLI están en [Modo de uso](#modo-de-uso).

Y el paquete de Python, con el motor para tridesclous:

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin && pip install -e .    # trae tridesclous (el commit del pipeline) y compila tdc_umap._core
pytest python/tdc_umap/tests               # las pruebas del motor, con un clasificador falso: sin GPU
```

En el entorno del pipeline, que ya tiene tridesclous por su submódulo (el mismo commit), `pip install --no-deps -e .`
para no reinstalarlo.

## El motor `engine='umap'` para el Peeler de tridesclous

Clasifica sin plantillas: recorta cada forma de onda como el constructor de catálogos, la proyecta con la red que
entrenó `umap-mcqueen` y la agrupa con HDBSCAN por ventana (`src/agrupador.rs`). Vive en `python/tdc_umap/`:

* `peeler_engine_umap.py` — el motor: `change_params(engine='umap', catalogue=..., umap_modelo='modelos/s1', ...)`,
  en modo `sincrono` o `asincrono` (un hilo que agrupa lotes; con `umap_campo_canal=True` cada espiga lleva su canal).
* `umap_tools.py` — exporta las formas de onda de un `CatalogueConstructor` al CSV que entrena `umap-mcqueen`, con
  su descripción de la extracción (`<base>.tdc.json`), y produce el catálogo sin plantillas:
  `python -m tdc_umap.umap_tools <dir DataIO> <base del modelo>`.
* `tdc_umap.Clasificador` — la clase compilada (Rust): carga el modelo por su manifiesto, lo comprueba y clasifica
  lotes `(n, n_dim)`; devuelve etiquetas, encaje, fracción fuera de rango y recuentos del agrupador (ajustes y unidades).

**El alta es explícita.** tridesclous no sabe que este paquete existe; `Peeler.change_params` busca el motor en el
diccionario `peeler_engines`, y `tdc_umap.registrar()` lo pone ahí:

```python
import tdc_umap
tdc_umap.registrar()                      # una vez por proceso; repetirlo no hace nada nuevo
peeler.change_params(engine='umap', catalogue=catalogo, umap_modelo='modelos/s1')
```

**La versión de tridesclous** es la que corre el pipeline, fijada por commit en `pyproject.toml`
(`josemal98/tridesclous-edited`, rama `upstream-mas-mmap`, 5e3fac8). El motor solo le importa
`peakdetector`, `peeler_tools` y `signalpreprocessor`, en forma absoluta; nada se parchea.

El puente `tdc_umap/` (Rust) tiene dos ficheros propios: `motor.rs` (normaliza → `transform` → normaliza →
`umap_mcqueen::agrupador`, por lote, una etiqueta por forma de onda; los ids estables viven en el núcleo,
`src/identidades.rs`) y `lib.rs` (la clase de Python y la configuración de UMAP,
reconstruida del manifiesto del modelo). Si `modelo.rs` cambia su API pública (`carga_verificada`, `Manifiesto`,
`RutasDelModelo`), habrá que ajustar `motor.rs`/`lib.rs`; nada más.

## La semilla

`--semilla <n>` (por defecto 9999) siembra **todos** los generadores del entrenamiento: la inicialización de la red en
el backend y el muestreo de aristas de cada época. Con los mismos datos, la misma configuración y la misma semilla
salen los mismos pesos, byte a byte; con otra semilla, otro modelo. El manifiesto del modelo la guarda (`"semilla"`,
formato 4); los manifiestos de formato 3, anteriores, se siguen cargando con la semilla desconocida.

Comprobarlo es `cargo test --release --test semilla`: entrena dos veces con la semilla 7 y una con la 8, carga los
tres modelos y proyecta los mismos datos con ellos; los dos de la semilla 7 coinciden coordenada a coordenada
(diferencia máxima 0) y el de la 8 no. Lo mismo, con `fast-umap` directo, para el encaje de entrenamiento.

Lo que **no** sirve es comparar los `.bin` byte a byte: burn sortea un identificador por parámetro al crear la red
y lo escribe en el fichero, así que dos modelos con los mismos pesos difieren en unos 50 bytes (medido: 51 de 13 022
con la misma semilla, frente a 12 190 con otra). Lo que viene después del encaje (`src/agrupador.rs`) es
determinista: con el mismo encaje da las mismas etiquetas.

Antes de esto, dos entrenamientos idénticos diferían hasta un 19 % de la escala del encaje: `fast-umap` 1.6.0 solo
siembra el backend, y sus generadores de CPU salían de la entropía.

## fast-umap: por qué un `[patch]`, y cuándo se retira

`fast-umap` 1.6.0 (crates.io) no deja fijar la semilla. Mientras upstream no publique una versión que sí, `Cargo.toml`
sustituye el crate por el fork [`josemal98/fast-umap`](https://github.com/josemal98/fast-umap), rama `seed-config`:
un solo commit sobre el `master` de upstream (que es la 1.6.0 exacta) con `UmapConfig::seed`, propuesto a upstream
como PR. `Cargo.lock` fija el commit.

**Se retira** el día que crates.io traiga `fast-umap` con semilla configurable: se borra el bloque `[patch.crates-io]`
de `Cargo.toml`, se sube la versión de `fast-umap` y se archiva el fork. Nada más cambia.

-----

## Datos simulados con MEArec

`scripts/simula_monocanal_mearec.py` simula registros extracelulares con [MEArec](https://mearec.readthedocs.io)
(neuronas biofísicas de capa 5 del Blue Brain Project alrededor de una sonda Neuronexus-32) y exporta canales
sueltos como electrodos monocanal, con los mismos archivos que `monocanal` (`spikes.csv`, `labels.csv`,
`times.csv`, `unidades.csv`). Cada registro sortea, con una semilla maestra, el número de neuronas, las tasas,
las ráfagas, el ruido, la deriva y las amplitudes dentro de rangos fisiológicos (`RANGOS` en el script).

Generar plantillas necesita NEURON 8 y LFPy, que no funcionan en Windows: se corre en WSL. Preparación (Arch,
como root; en otra distribución, el equivalente de `gcc make perl`):

```sh
pacman -S --needed gcc make perl                  # NEURON compila los mecanismos .mod con ellos
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv, en ~/.local/bin
uv venv ~/mearec-env --python 3.12                # NEURON 8 no tiene versión para Python 3.14
uv pip install --python ~/mearec-env/bin/python 'MEArec[templates]'
```

Si una generación de plantillas falla a medias (por ejemplo, porque faltaba `perl`), MEArec deja la carpeta
`~/.config/mearec/<versión>/cell_models/bbp/mods` sin compilar y no la vuelve a compilar: hay que borrarla.

```sh
PY=~/mearec-env/bin/python
# Una vez: 780 plantillas con deriva a 30 kHz (unos 7 min con 20 núcleos, ~670 MB)
$PY scripts/simula_monocanal_mearec.py plantillas --out ~/mearec/plantillas_nnx32_30k.h5
# Registros: 8 canales al azar por registro, en serie para que la misma semilla dé exactamente
# los mismos datos (~4 min por registro de 1200 s). Desde la raíz del repo, en WSL:
$PY scripts/simula_monocanal_mearec.py registros --plantillas ~/mearec/plantillas_nnx32_30k.h5 \
    --out data/mearec --n-registros 6 --duracion 1200 --semilla 1
```

La frecuencia de muestreo se fija con las plantillas (`--fs-khz`, 30 por defecto): MEArec 1.11 falla al
remuestrear plantillas con deriva, así que los registros salen siempre a la frecuencia de su biblioteca.

-----

## Reproducibilidad de los reportes

Los informes comparan EROLSC (`--agrupador erolsc`, `src/erolsc.rs`) con la propagación de etiquetas de `dev` en el commit `7cc6874` y con dos referencias
offline (UMAP de R + HDBSCAN, PCA + HDBSCAN), contra la verdad de campo, en tres conjuntos de datos:

| Conjunto | Carpeta | Papel |
|---|---|---|
| Registro híbrido (Janelia, 16 canales, 1200 s) | `data/monocanal` | fuera de muestra |
| Simulados con MEArec, semilla maestra 1 (6 registros) | `data/mearec` | **calibración** de EROLSC |
| Simulados con MEArec, semilla maestra 2 (6 registros) | `data/mearec_validacion` | **validación** |

Los parámetros por defecto de EROLSC (ventana 2000, `Td` 4.5, `Tn` 0.3, `M` 100; ver `src/erolsc.rs`) se eligieron
sólo con `data/mearec`. `data/` y `reportes/` no se versionan: todo lo que contienen se regenera con lo que sigue.

**Organización.** `analisis/` tiene los dos Rmd (fuente); `reportes/` recibe los HTML; `data/<conjunto>/` tiene una
subcarpeta por canal, con las formas de onda (`spikes.csv`), la verdad (`labels.csv`) y lo que se genera junto a ellas.

**Versiones con que se generaron.** Rust 1.99 (fast-umap: el fork con semilla, fijado en `Cargo.toml`); rama `dev` en
el commit `7cc6874`; R 4.6.2 con readr, dplyr, tidyr, ggplot2, uwot, dbscan y rmarkdown; pandoc de RStudio; en WSL
(Arch), Python 3.12.16 con MEArec 1.11.0, NEURON 8.2.7 y LFPy 2.3.6.

### 1. Datos

- `data/monocanal`: canales del registro híbrido `sub-hybrid-janelia_ses-hybrid-drift-siprobe-rec-16c-1200s-31_ecephys.nwb`,
  exportados con `scripts/hibrido_a_monocanal.py` de la rama `dev`.
- `data/mearec` y `data/mearec_validacion`: la biblioteca de plantillas (semilla 0) y los registros de la sección
  anterior, con `--semilla 1` y `--semilla 2` respectivamente (6 registros de 1200 s cada uno). Para ir más rápido se
  pueden simular por tandas en varios procesos con `--primero 0/2/4 --n-registros 2`: cada registro depende sólo de la
  semilla maestra y de su índice. Los canales con menos de 2000 espigas no se pueden etiquetar (el UMAP se entrena con
  2000) y quedan fuera de la comparación.

### 2. Etiquetas (UMAP con semilla 9999, entrenado con las primeras 2000 espigas, lotes de 200)

```sh
cargo build --release && cargo build --release --example sonda_de_erolsc
for c in data/monocanal data/mearec data/mearec_validacion; do
  sh scripts/etiqueta_erolsc.sh $c 3        # erolsc_labels.csv y erolsc_encaje.csv
  sh scripts/etiqueta_dev.sh   $c 3         # mcqueen_labels.csv (dev en 7cc6874, worktree temporal)
done
# Otras semillas de UMAP en monocanal (sección «Otras semillas» del informe):
for s in 1 2 3; do sh scripts/etiqueta_erolsc.sh data/monocanal 3 $s _s$s; sh scripts/etiqueta_dev.sh data/monocanal 3 $s _s$s; done
```

Con la misma semilla, el encaje con `--agrupador erolsc` es idéntico, valor por valor, al de `dev`: la comparación sólo depende
del agrupador.

### 3. Rejillas de EROLSC

Calibración, sobre `data/mearec` (archivos `erolsc_cal_*.csv`), y la elección de parámetros:

```sh
for d in data/mearec/r*/r*_canal_*; do
  [ -f $d/erolsc_encaje.csv ] || continue
  SONDA_TD=1.5,2.0,2.5,3.0,3.5,4.0 SONDA_TN=0.1,0.3,0.5,0.7 SONDA_M=20,50,100,200 \
    ./target/release/examples/sonda_de_erolsc $d/erolsc_encaje.csv $d/labels.csv 200 500,1000,2000,4000 > $d/erolsc_cal_v.csv
  SONDA_TD=3.0,4.0,4.5,5.0,6.0 SONDA_TN=0.3,0.5,0.7 SONDA_M=20,50,100 \
    ./target/release/examples/sonda_de_erolsc $d/erolsc_encaje.csv $d/labels.csv 200 1500,2000,3000 > $d/erolsc_cal_ext.csv
done
python scripts/analiza_calibracion.py data/mearec
```

Validación cruzada y barrido de ventana en `data/monocanal` (secciones del informe; no intervienen en la calibración):

```sh
for d in data/monocanal/canal_*; do
  ./target/release/examples/sonda_de_erolsc $d/erolsc_encaje.csv $d/labels.csv > $d/erolsc_rejilla.csv
  ./target/release/examples/sonda_de_erolsc $d/erolsc_encaje.csv $d/labels.csv 200 500,1000,2000,4000,8000 > $d/erolsc_rejilla_ventana.csv
done
```

### 4. Referencias offline

Los Rmd calculan UMAP + HDBSCAN y PCA + HDBSCAN de cada canal si faltan, pero con un hilo; con muchos canales
conviene precalcularlas en paralelo (mismas funciones y parámetros que los Rmd):

```sh
for c in data/monocanal data/mearec data/mearec_validacion; do
  for k in 0 1 2 3 4 5; do Rscript scripts/referencias_offline.R $c $k 6 & done; wait
done
```

### 5. Informes

Desde la raíz del repo (en Windows, fuera de RStudio, antes `export RSTUDIO_PANDOC="C:/Program Files/RStudio/resources/app/bin/quarto/bin/tools"`).
`carpeta` es relativa a `analisis/`; `fuera_de_muestra = FALSE` sólo para los datos de calibración:

```sh
for rmd in comparacion_cuatro_etiquetados comparacion_erolsc_dev_umap_hdbscan; do
  Rscript -e "rmarkdown::render('analisis/$rmd.Rmd', output_dir = 'reportes', output_file = '${rmd}_monocanal.html')"
  Rscript -e "rmarkdown::render('analisis/$rmd.Rmd', output_dir = 'reportes', output_file = '${rmd}_mearec_calibracion.html',
              params = list(carpeta = '../data/mearec', fuera_de_muestra = FALSE))"
  Rscript -e "rmarkdown::render('analisis/$rmd.Rmd', output_dir = 'reportes', output_file = '${rmd}_mearec_validacion.html',
              params = list(carpeta = '../data/mearec_validacion'))"
done
```

Cada informe lleva en el nombre el conjunto de datos: `_monocanal` (registro híbrido), `_mearec_calibracion`
(`data/mearec`) y `_mearec_validacion` (`data/mearec_validacion`).

Resultado con los parámetros actuales (ARI medio contra la verdad; EROLSC / propagación de dev / UMAP + HDBSCAN):
validación 0.428 / 0.407 / 0.573; registro híbrido 0.173 / 0.171 / 0.172. EROLSC y la propagación quedan empatados
(intervalos de confianza que incluyen el cero); EROLSC recupera algunas neuronas completas más.
