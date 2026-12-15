//Librerías para leer el csv
use csv::ReaderBuilder;
use std::error::Error;
use std::fs::File;

//Fast UMAP
use cubecl::wgpu::WgpuRuntime;
use fast_umap::prelude::*;

//Para graficar
use std::collections::BTreeMap;

//Lo que se muestra de las etiquetas: proporciones, encaje coloreado y raster
mod vista;

//Para clustering: el agrupador de propagación por vecindad (por defecto) o
//EROLSC con ventana movible (`--agrupador erolsc`).
use umap_mcqueen::agrupador::Agrupador;
use umap_mcqueen::erolsc::{self, Erolsc};

//El núcleo es la biblioteca `umap_mcqueen` (src/lib.rs): el guardado y la carga
//verificada del modelo, la normalización con referencia fija, el simulador de
//espigas y la configuración de UMAP. Esta CLI la usa, y `tdc_umap` también.
use umap_mcqueen::configuracion_en;
use umap_mcqueen::modelo;
use umap_mcqueen::normaliza::{Normalizador, NormalizadorDeEntrada};
use umap_mcqueen::spikesim::GeneradorMezclaT;

//Para generar la semilla aleatoria
use rand::Rng;

//Tamaño de entrenamiento y lotes, ahora puestos por el usuario desde la línea
//de órdenes (ver `Opciones`), con estos valores por defecto.
const TRAIN_SIZE: usize = 400;
const BATCH_SIZE: usize = 200;
const NVEC_SIM:   usize = 20000;

//Tamaño de lo que se dibuja: el encaje en puntos braille (2×4 por carácter) y
//los raster en caracteres. Encaje + raster caben en una terminal de ~180 columnas.
const ANCHO_ENCAJE_PX: u32 = 160;
const ALTO_ENCAJE_PX: u32 = 120;
const ANCHO_RASTER: usize = 80;
//Las formas de onda del lote van debajo del raster, en la misma columna.
const ANCHO_FORMAS_PX: u32 = 160;
const ALTO_FORMAS_PX: u32 = 64;
//Filas del raster del lote: lo que queda de la altura del encaje.
//Galería final: un panel por etiqueta con su media y una muestra de sus formas.
const GALERIA_MUESTRAS: usize = 40;
const GALERIA_POR_FILA: usize = 3;
const GALERIA_ANCHO_PX: u32 = 100;
const GALERIA_ALTO_PX: u32 = 48;
const GALERIA_MAX_PANELES: usize = 12;
const FILAS_RASTER: usize = (ALTO_ENCAJE_PX / 4 - ALTO_FORMAS_PX / 4) as usize - 6;
const ANCHO_RASTER_SESION: usize = 150;

const INCOMPLETE_BUFF: bool = false; // Permite que se analizen buffers incompletos
                                    // Esto es indeseado dado que el rendimiento
                                    // de UMAP respecto a encajes pequeños es peor

//Backend de la red neuronal, ncesito ver si esto puede ser optimizable
type MyBackend = burn::backend::wgpu::CubeBackend<WgpuRuntime, f32, i32, u32>;
type MyAutodiffBackend = burn::backend::Autodiff<MyBackend>;

//Opciones de uso
struct Opciones {
    csv: String, //Ruta del dataset
    train_size: usize, // Lote de entrenamiento
    batch_size: usize, // Lote de trabajo
    modelo: Option<String>, // Pesos y datos del modelo a usar
    cargar: bool,
    sim: usize,
    nsim: usize,
    sim_seed: u64,
    semilla: u64, // Semilla de todos los generadores del entrenamiento
    etiquetas: Option<String>, // CSV donde escribir una etiqueta por forma de onda
    encaje: Option<String>, // CSV donde escribir las coordenadas de cada forma de onda
    separacion_hdbscan: bool, // separar con HDBSCAN sobre el encaje (lo de antes)
    dims: Option<usize>, // dimensiones del encaje (None: 2, o las del modelo con --cargar)
    erolsc: bool, // agrupar con EROLSC en vez de con la propagación por vecindad
    ventana: Option<usize>, // ventana movible de EROLSC (None: erolsc::VENTANA)
}

const USO: &str = "\
uso: umap-mcqueen <Waveforms.csv> [opciones]

  --modelo <ruta>           guarda el modelo entrenado en <ruta>.bin y <ruta>.json
  --cargar                  carga el modelo de --modelo en vez de entrenar
  --train <n>               formas de onda de entrenamiento (por defecto 400)
  --lote <n>                tamaño de lote (por defecto 200)
  --semilla <n>             semilla del entrenamiento: con los mismos datos y la misma
                            semilla salen los mismos pesos (por defecto 9999). Se guarda
                            en el manifiesto del modelo
  --simular <n>             simular con n clusters
  --vectores-sim <n>        vectores simulados por --simular
  --semilla-sim <n>         semilla para simulación (por defecto aleatoria)
  --etiquetas <ruta>        escribe en <ruta> la etiqueta de cada forma de onda, una por
                            línea y en el mismo orden que el CSV (−1 = ruido), para
                            compararla con otras etiquetas (p. ej. una verdad de campo con
                            scripts/compara_etiquetas.py). Con esta opción se etiquetan
                            TODAS las formas de onda: también las de entrenamiento y las
                            del último lote incompleto, y la auditoría del agrupador corre
                            en este mismo hilo (resultado reproducible)
  --encaje <ruta>           escribe en <ruta> las coordenadas normalizadas del encaje de
                            cada forma de onda (x,y[,z…]), una por línea y en el mismo orden
                            que --etiquetas, que es obligatoria con esta opción
  --dims <n>                dimensiones del encaje de UMAP (por defecto 2; con --cargar, las
                            del modelo guardado). El agrupador trabaja en cualquier
                            dimensión; la gráfica del encaje sólo se dibuja en 2D, todo lo
                            demás (proporciones, raster, formas de onda, galería) se
                            muestra igual
  --separacion-hdbscan      la auditoría separa unidades con HDBSCAN sobre el encaje,
                            como antes, en vez de con la mezcla de gaussianas sobre
                            las formas de onda de cada unidad (ver src/mezcla.rs)
  --agrupador <knn|erolsc>  con qué se agrupa el encaje: knn (por defecto) es la
                            propagación de etiquetas por vecindad de src/agrupador.rs,
                            la misma que usa tdc_umap; erolsc es EROLSC con ventana
                            movible (src/erolsc.rs). Las gráficas son las mismas
  --ventana <n>             ventana movible de EROLSC (por defecto 2000; sólo con
                            --agrupador erolsc). Mientras se llena, las espigas salen
                            como ruido en las gráficas; en --etiquetas se escribe la
                            etiqueta que les da la inicialización
";

//Argumentos de ejecución, regresa una variable tipo opciones y comprueba que
//dadas opciones sean válidas.
fn opciones() -> Result<Opciones, Box<dyn Error>> {
    let mut args = std::env::args().skip(1); //Iterador sobre los argumentos dados
    let mut rng = rand::thread_rng();
    let mut o = Opciones {
        csv: String::new(),
        train_size: TRAIN_SIZE,
        batch_size: BATCH_SIZE,
        modelo: None,
        cargar: false,
        sim : 0,
        nsim : NVEC_SIM,
        sim_seed : rng.gen_range(33333..=9999999),
        semilla: DEFAULT_SEED,
        etiquetas: None,
        encaje: None,
        separacion_hdbscan: false,
        dims: None,
        erolsc: false,
        ventana: None,
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--modelo" => o.modelo = Some(args.next().ok_or("--modelo necesita una ruta")?),
            "--cargar" => o.cargar = true,
            "--train" => o.train_size = args.next().ok_or("--train necesita un número")?.parse()?,
            "--lote" => o.batch_size = args.next().ok_or("--lote necesita un número")?.parse()?,
            "--semilla" => o.semilla = args.next().ok_or("--semilla necesita un número natural")?.parse()?,
            "--simular" => o.sim = args.next().ok_or("--simular necesita un número natural")?.parse()?,
            "--vectores-sim" => o.nsim = args.next().ok_or("--vectores-simulados necesita un número natural")?.parse()?,
            "--semilla-sim" => o.sim_seed = args.next().ok_or("--semilla-sim necesita un número natural")?.parse()?,
            "--etiquetas" => o.etiquetas = Some(args.next().ok_or("--etiquetas necesita una ruta")?),
            "--encaje" => o.encaje = Some(args.next().ok_or("--encaje necesita una ruta")?),
            "--separacion-hdbscan" => o.separacion_hdbscan = true,
            "--dims" => o.dims = Some(args.next().ok_or("--dims necesita un número natural")?.parse()?),
            "--agrupador" => {
                o.erolsc = match args.next().ok_or("--agrupador necesita knn o erolsc")?.as_str() {
                    "knn" => false,
                    "erolsc" => true,
                    otro => return Err(format!("--agrupador: «{otro}» no es knn ni erolsc").into()),
                }
            }
            "--ventana" => o.ventana = Some(args.next().ok_or("--ventana necesita un número")?.parse()?),
            "-h" | "--help" => {
                print!("{USO}");
                std::process::exit(0);
            }
            otro if otro.starts_with('-') => return Err(format!("opción desconocida: {otro}\n\n{USO}").into()),
            ruta => o.csv = ruta.to_string(),
        }
    }
    if o.csv.is_empty() && o.sim == 0 {
        return Err(format!("Requiere un archivo de ondas o argmentos para simulación\n\n{USO}").into());
    }
    if o.cargar && o.modelo.is_none() {
        return Err("--cargar necesita --modelo".into());
    }
    if o.encaje.is_some() && o.etiquetas.is_none() {
        return Err("--encaje necesita --etiquetas (sólo así se procesan todas las formas de onda, en orden)".into());
    }
    if o.dims.is_some_and(|d| d < 1) {
        return Err("--dims necesita al menos 1 dimensión".into());
    }
    if !o.erolsc && o.ventana.is_some() {
        return Err("--ventana sólo tiene sentido con --agrupador erolsc".into());
    }
    if o.erolsc && o.separacion_hdbscan {
        return Err("--separacion-hdbscan es del agrupador knn; EROLSC no tiene auditoría".into());
    }
    Ok(o)
}

//Crea un lector
fn lector(ruta: &str) -> Result<csv::Reader<File>, Box<dyn Error>> {
    Ok(ReaderBuilder::new().has_headers(false).from_reader(File::open(ruta)?))
}

//Del lctor toma un registro y lo convierte en filas
fn fila_de(registro: &csv::StringRecord) -> Result<Vec<f64>, Box<dyn Error>> {
    Ok(registro
        .iter()
        .map(|campo| campo.trim().parse::<f64>())
        .collect::<Result<Vec<f64>, _>>()?)
}

//Los dos agrupadores que puede usar la CLI, con lo que la vista necesita de ellos.
enum Etiquetador {
    Knn(Agrupador),
    Erolsc(Erolsc),
}

impl Etiquetador {
    /// Una etiqueta por punto del lote. En EROLSC, las espigas que llegan
    /// mientras se llena la ventana inicial salen `erolsc::SIN_CLASIFICAR`.
    fn etiqueta(&mut self, puntos: &[Vec<f64>], formas: &[Vec<f64>]) -> Result<Vec<i64>, String> {
        match self {
            Etiquetador::Knn(a) => {
                let p: Vec<Vec<f32>> = puntos.iter().map(|f| f.iter().map(|&v| v as f32).collect()).collect();
                //La forma de onda cruda de cada espiga: la auditoría separa unidades con
                //una mezcla de gaussianas sobre ellas (ver src/mezcla.rs).
                let f: Vec<Vec<f32>> = formas.iter().map(|f| f.iter().map(|&v| v as f32).collect()).collect();
                a.etiqueta_con_formas(&p, Some(&f))
            }
            Etiquetador::Erolsc(e) => e.actualiza_lote(puntos),
        }
    }

    /// El resumen de una línea de cada lote.
    fn estado(&self) -> String {
        match self {
            Etiquetador::Knn(a) => format!(
                "{} unidades ({} ajustes, {:.0}% fuera desde el último)",
                a.n_unidades(), a.n_ajustes(), 100.0 * a.fraccion_fuera()
            ),
            Etiquetador::Erolsc(e) if e.inicializado() => format!(
                "EROLSC: {} grupos ({} activos en la ventana), {} anomalías en la ventana",
                e.n_grupos(), e.n_activos(), e.n_anomalias()
            ),
            Etiquetador::Erolsc(e) => format!(
                "EROLSC: llenando la ventana ({}/{})", e.n_ventana(), e.params().ventana
            ),
        }
    }

    /// El resumen del final de la sesión.
    fn resumen(&self) -> String {
        match self {
            Etiquetador::Knn(a) => format!(
                "unidades vivas al final: {} · ids emitidos: {}", a.n_unidades(), a.n_ids_emitidos()
            ),
            Etiquetador::Erolsc(e) => format!(
                "grupos de EROLSC: {} ({} activos en la ventana al final)", e.n_grupos(), e.n_activos()
            ),
        }
    }

    /// Con EROLSC, rellena en `todas` (las etiquetas de la sesión, en orden) las
    /// `SIN_CLASIFICAR` de las espigas que siguen en la ventana con la etiqueta que
    /// les dio la inicialización. Con knn no hace nada.
    fn rellena(&self, todas: &mut [i64]) {
        let Etiquetador::Erolsc(e) = self else { return };
        if !e.inicializado() {
            return;
        }
        let base = todas.len().saturating_sub(e.n_ventana());
        for (k, (_, etq)) in e.ventana().enumerate() {
            if let Some(t) = todas.get_mut(base + k) {
                if *t == erolsc::SIN_CLASIFICAR {
                    *t = etq;
                }
            }
        }
    }
}

// Procesa los errores en el loop principal para facilitar su lectura
// revisar si esta práctica es común y eficiente
fn main() {
    if let Err(e) = main_err() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn main_err() -> Result<(), Box<dyn Error>> {
    let opts = opciones()?;

    //Este es el buffer que servirá para almacenar lotes
    let mut buffer_crudo: Vec<Vec<f64>> = Vec::new(); // para datos crudos
    //Con --cargar y sin --dims, las dimensiones son las del modelo guardado.
    let dims = match (opts.dims, &opts.modelo) {
        (Some(d), _) => d,
        (None, Some(base)) if opts.cargar => {
            let ruta = modelo::RutasDelModelo::de(base).manifiesto;
            let texto = std::fs::read_to_string(&ruta)
                .map_err(|e| format!("no se pudo leer el manifiesto {}: {e}", ruta.display()))?;
            serde_json::from_str::<modelo::Manifiesto>(&texto)?.n_components
        }
        _ => 2,
    };
    let dibuja_encaje = dims == 2;
    println!(
        "Encaje de UMAP en {dims} dimensiones{}",
        if dibuja_encaje { "" } else { " (la gráfica del encaje sólo se dibuja en 2D)" }
    );
    let config = configuracion_en(opts.semilla, dims);

    //Cada forma de onda toma la etiqueta de sus vecinas recientes en el encaje
    //(propagación por vecindad): lo mismo que usa tdc_umap (ver
    //src/agrupador.rs).
    //Al escribir etiquetas, la auditoría corre en este hilo: al leer un archivo las
    //espigas llegan más rápido que una auditoría en segundo plano, y así el
    //resultado no depende de la velocidad de la máquina.
    let mut etiquetador = if opts.erolsc {
        //EROLSC: se inicializa con los primeros `ventana` puntos del encaje y luego
        //sus gaussianas se estiman siempre sobre los últimos `ventana` puntos.
        let ventana = opts.ventana.unwrap_or(erolsc::VENTANA);
        println!("Agrupador: EROLSC con ventana movible de {ventana} puntos");
        Etiquetador::Erolsc(Erolsc::new(erolsc::Parametros { ventana, ..Default::default() })?)
    } else {
        let mut params = umap_mcqueen::agrupador::ParamsAgrupador {
            auditoria_asincrona: opts.etiquetas.is_none(),
            ..Default::default()
        };
        if opts.separacion_hdbscan {
            params.separacion = None;
        }
        Etiquetador::Knn(Agrupador::new(params)?)
    };
    //Etiqueta de cada forma de onda, en orden (sólo con --etiquetas).
    let mut todas_las_etiquetas: Vec<i64> = Vec::new();
    //Formas de onda por etiqueta en toda la sesión.
    let mut conteo_total: BTreeMap<i64, usize> = BTreeMap::new();
    //Formas de onda por etiqueta en cada lote, para el raster de la sesión.
    let mut historial: Vec<BTreeMap<i64, usize>> = Vec::new();
    //Media y muestra de formas de onda por etiqueta, para la galería final.
    let mut resumen_formas = vista::ResumenFormas::new(GALERIA_MUESTRAS);

    let mut lectr: Option<csv::Reader<File>>;
    let mut records: Box<dyn Iterator<Item = (usize, Result<csv::StringRecord, csv::Error>)>> = Box::new(std::iter::empty());

    //Generador para simulación
    let mut generador = if opts.sim == 0 {
        GeneradorMezclaT::aleatorio(2, opts.sim_seed)
    } else {
        GeneradorMezclaT::aleatorio(opts.sim, opts.sim_seed)
    };

    // Si hay un csv que leer
    if !opts.csv.is_empty() {
        println!("Abriendo CSV: {}", &opts.csv);
        //Lector de CSV
        lectr = Some(lector(&opts.csv)?);
        records = Box::new(lectr
            .as_mut()
            .expect("Error de archivo csv")
            .records()
            .enumerate());
            //lectr.records().enumerate();
        //Datos para entrenamiento
        for (i, result) in &mut records {
            let registro = result?; // Toma los datos del csv y los pasa a un string
            buffer_crudo.push(fila_de(&registro)?); // Añadimos el nuevo vector al buffer

            if buffer_crudo.len() == opts.train_size {
                println!("Entrenamiento en proceso con {} vectores", i);
                break; // Así, buffer es primer lote de vectores de entrenamiento.
            }
        }
        if buffer_crudo.len() < opts.train_size {
            return Err(format!(
                "{} sólo tiene {} formas de onda y se pidieron {} de entrenamiento",
                opts.csv, buffer_crudo.len(), opts.train_size
            )
            .into());
        }
    }
    else if opts.sim != 0 {
        println!("Vamos a simular {} clusters para {} vectores con la semilla: {}", opts.sim, opts.nsim, opts.sim_seed);
        if opts.nsim <= opts.train_size {
            return Err(format!(
                    "El número de vectores a analizar: {} es inferior al lote de entrenamiento: {}",
                    opts.nsim, opts.train_size
                    )
                .into());
        }
        for _ in 0..=opts.train_size {
            let vector_generado = generador.generar_vector();
            buffer_crudo.push(vector_generado.to_vec());
        }
    }

    let n_dim = buffer_crudo[0].len();

    println!("Lote de entrenamiento con {} vectores de dimensión {}", buffer_crudo.len(), n_dim);

    //Crea el encaje primario y parámetros de normalización en base a dos casos:
    let (fitted, normalizador, normalizador_de_entrada) = if opts.cargar {
        let base = opts.modelo.as_ref().expect("--cargar exige --modelo");
        let (m, manifiesto) = modelo::carga_verificada::<MyAutodiffBackend>(
            base,
            config.clone(),
            n_dim,
            Default::default(),
        )?;
        println!(
            "Modelo cargado de {base}.bin — entrenado con {} vectores, huella {}…, semilla {}",
            manifiesto.n_entrenamiento,
            &manifiesto.huella_datos[..12],
            manifiesto
                .semilla
                .map(|s| s.to_string())
                .unwrap_or_else(|| "desconocida (manifiesto de formato 3)".into())
        );
        println!(
            "Nota: el encaje de entrenamiento no se guarda."
        );
        let norm_entrada = manifiesto.normalizacion_de_entrada.clone().ok_or(
            "el manifiesto no trae referencia de normalización de ENTRADA. Sin ella, \
             `transform` recibe datos crudos cuando la red se entrenó con datos \
             normalizados, y devuelve coordenadas cinco órdenes de magnitud fuera \
             del encaje (ver normaliza::NormalizadorDeEntrada).",
        )?;
        let norm = manifiesto.normalizacion.ok_or(
            "el manifiesto no trae referencia de normalización (¿formato 1?). Sin ella \
             las coordenadas de esta sesión no son comparables con las de la sesión que \
             entrenó el modelo.",
        )?;
        (m, norm, norm_entrada)
    } else {
        println!("Semilla del entrenamiento: {}", opts.semilla);
        //Reducimos el encaje primario y a la par entrenamos
        let m = fast_umap::Umap::<MyAutodiffBackend>::new(config.clone()).fit(buffer_crudo.clone(), None); // UMAPEAR
        //La red se entrena sobre datos normalizados por caracteristica; hay que
        //quedarse con ESA referencia para poder aplicarla luego en `transform`.
        let norm_entrada = NormalizadorDeEntrada::ajusta(&buffer_crudo).ok_or(
            "no se pudo medir la normalización de entrada sobre el lote de entrenamiento",
        )?;
        let encaje = m.embedding();
        println!("Dimensión reducida del encaje primario: {} × {}", encaje.len(), encaje[0].len());

        //La referencia de normalización se mide UNA VEZ, aquí, sobre el encaje de
        //entrenamiento. Antes se medía por lote, y eso movía el suelo bajo el
        //agrupador más que su propio umbral (ver `normaliza.rs`).
        let norm = Normalizador::ajusta(encaje).ok_or(
            "no se pudo medir la referencia de normalización sobre el encaje de \
             entrenamiento (¿vacío, o todos los valores iguales?)",
        )?;
        println!("Referencia de normalización fijada: [{:.4}, {:.4}]", norm.min, norm.max);

        if let Some(base) = &opts.modelo {
            let rutas = modelo::guarda(&m, &config, &buffer_crudo, Some(norm), Some(norm_entrada.clone()), base)?;
            println!("Modelo guardado:");
            println!("  pesos      : {}", rutas.pesos.display());
            println!("  manifiesto : {}", rutas.manifiesto.display());
        }
        (m, norm, norm_entrada)
    };

    //Las formas de onda de entrenamiento se guardan: con --etiquetas también se etiquetan.
    let entrenamiento = std::mem::take(&mut buffer_crudo);

    let mut total_puntos: Vec<Vec<f32>> = Vec::new();
    //Procesa un lote: encaje, normalización, agrupador y gráfica.
    let procesa_lote = |lote: &[Vec<f64>], i: usize, etq: &mut Etiquetador, total: &mut Vec<Vec<f32>>,
                        conteo_total: &mut BTreeMap<i64, usize>,
                        historial: &mut Vec<BTreeMap<i64, usize>>,
                        resumen_formas: &mut vista::ResumenFormas| {
        //`fast-umap` NO normaliza en `transform`, aunque sí lo hace al entrenar.
        //Sin esta línea la red recibe datos crudos y devuelve coordenadas cinco
        //órdenes de magnitud fuera del encaje.
        let entrada = normalizador_de_entrada
            .aplica(lote.to_vec())
            .expect("la dimensión del lote no corresponde al modelo");
        let nuevo_embedding = fitted.transform(entrada); // Nuevo embedding UMAP
        //Referencia FIJA, la del entrenamiento: es lo que hace que un punto caiga
        //siempre en la misma coordenada, llegue en el lote que llegue.
        let embedding_normalizado = normalizador.aplica(nuevo_embedding);
        let fuera = normalizador.fuera_de_rango(&embedding_normalizado);

        //Tenemos que normalizar los datos de salida, esto para que
        //el agrupador trabaje en una escala fija.
        let puntos_f32: Vec<Vec<f32>> = embedding_normalizado
            .iter()
            .map(|fila| fila.iter().map(|&v| v as f32).collect())
            .collect();

        //Una etiqueta por forma de onda (ETIQUETA_RUIDO = -1 si no tiene unidad).
        let etiquetas = match etq.etiqueta(&embedding_normalizado, lote) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("El agrupador rechazó el lote {i}: {e}");
                //Ruido, para que el archivo de etiquetas siga alineado con el CSV.
                return vec![umap_mcqueen::agrupador::ETIQUETA_RUIDO; lote.len()];
            }
        };
        //Lo que se dibuja: las espigas que EROLSC aún no clasifica, como ruido. Lo
        //que se devuelve conserva SIN_CLASIFICAR, para rellenarlo en --etiquetas.
        let vistas: Vec<i64> = etiquetas
            .iter()
            .map(|&e| if e == erolsc::SIN_CLASIFICAR { umap_mcqueen::agrupador::ETIQUETA_RUIDO } else { e })
            .collect();
        let mut conteo_lote: BTreeMap<i64, usize> = BTreeMap::new();
        for &e in &vistas {
            *conteo_lote.entry(e).or_default() += 1;
            *conteo_total.entry(e).or_default() += 1;
        }

        //Con referencia fija, salirse de [0,1] deja de ser imposible y pasa a ser
        //una señal: si crece, el modelo ya no representa lo que llega.
        println!(
            "--- Lote en índice {}: {} · {} etiquetas en el lote · {:.1}% fuera de [0,1] ---",
            i, etq.estado(), vista::n_etiquetas(&conteo_lote), 100.0 * fuera
        );
        println!("{}", vista::proporciones_en_linea(&conteo_lote));
        historial.push(conteo_lote);
        resumen_formas.agrega(lote, &vistas);

        total.extend(puntos_f32);

        //El raster del lote (un color por etiqueta) y, debajo, las formas de onda
        //crudas del lote en sus colores. `i` es el índice de la última forma de onda del lote.
        let primera = (i + 1).saturating_sub(vistas.len());
        let mut derecha = vista::raster_lote(&vistas, primera, ANCHO_RASTER, FILAS_RASTER);
        derecha.push(String::new());
        derecha.extend(vista::formas_de_onda(lote, &vistas, ANCHO_FORMAS_PX, ALTO_FORMAS_PX));
        if dibuja_encaje {
            //En 2D, a la izquierda, el encaje con los mismos colores.
            let puntos: Vec<(f32, f32)> = embedding_normalizado
                .iter()
                .map(|fila| (fila[0] as f32, fila[1] as f32))
                .collect();
            let encaje = vista::encaje_coloreado(&puntos, &vistas, ANCHO_ENCAJE_PX, ALTO_ENCAJE_PX);
            println!("--- Embedding, raster y formas de onda en el índice {} ---", i);
            print!("{}", vista::lado_a_lado(&encaje, &derecha, 3));
        } else {
            println!("--- Raster y formas de onda en el índice {} ---", i);
            for linea in &derecha {
                println!("{linea}");
            }
        }
        etiquetas
    };

    println!("Lotes:");

    //Con --etiquetas, las formas de onda de entrenamiento se etiquetan primero (son
    //las primeras del CSV). En simulación no: ahí el entrenamiento es aparte.
    if opts.etiquetas.is_some() && !opts.csv.is_empty() {
        for (k, trozo) in entrenamiento.chunks(opts.batch_size).enumerate() {
            let i = (k * opts.batch_size + trozo.len()).saturating_sub(1);
            let e = procesa_lote(trozo, i, &mut etiquetador, &mut total_puntos, &mut conteo_total, &mut historial, &mut resumen_formas);
            todas_las_etiquetas.extend(e);
            etiquetador.rellena(&mut todas_las_etiquetas);
        }
    }

    let mut ultimo = 0usize;
    for (i, result) in records { // si hay archivo, seguimos
        let registro = result?;
        buffer_crudo.push(fila_de(&registro)?);
        ultimo = i;

        if buffer_crudo.len() == opts.batch_size {
            let e = procesa_lote(&buffer_crudo, i, &mut etiquetador, &mut total_puntos, &mut conteo_total, &mut historial, &mut resumen_formas);
            todas_las_etiquetas.extend(e);
            etiquetador.rellena(&mut todas_las_etiquetas);
            buffer_crudo.clear();
        }
    }

    if opts.sim != 0 {
        for i in 1..=opts.nsim {
            let vector_generado = generador.generar_vector();
            buffer_crudo.push(vector_generado.to_vec());

            if buffer_crudo.len() == opts.batch_size {
                let e = procesa_lote(&buffer_crudo, i, &mut etiquetador, &mut total_puntos, &mut conteo_total, &mut historial, &mut resumen_formas);
                todas_las_etiquetas.extend(e);
                etiquetador.rellena(&mut todas_las_etiquetas);
                buffer_crudo.clear();
            }
        }
    }

    // Procesa el último buffer, aunque tenga pocos vectores (poco recomendado)
    //Con --etiquetas también: cada forma de onda tiene que tener su etiqueta.
    if !buffer_crudo.is_empty() && (INCOMPLETE_BUFF || opts.etiquetas.is_some()) {
        println!("--- Último lote, incompleto: {} formas ---", buffer_crudo.len());
        let e = procesa_lote(&buffer_crudo, ultimo, &mut etiquetador, &mut total_puntos, &mut conteo_total, &mut historial, &mut resumen_formas);
        todas_las_etiquetas.extend(e);
        etiquetador.rellena(&mut todas_las_etiquetas);
    }

    if let Some(ruta) = &opts.etiquetas {
        let mut texto = String::with_capacity(todas_las_etiquetas.len() * 3);
        //Una espiga que salió de la ventana de EROLSC antes de que éste se
        //inicializara (archivo más corto que la ventana) queda como ruido.
        for &e in &todas_las_etiquetas {
            let e = if e == erolsc::SIN_CLASIFICAR { umap_mcqueen::agrupador::ETIQUETA_RUIDO } else { e };
            texto.push_str(&e.to_string());
            texto.push('\n');
        }
        std::fs::write(ruta, texto)?;
        println!("\nEtiquetas: {} formas de onda, una por línea y en el orden del CSV, en {}", todas_las_etiquetas.len(), ruta);
    }
    if let Some(ruta) = &opts.encaje {
        //`total_puntos` se llena en el mismo orden que `todas_las_etiquetas`.
        let mut texto = String::with_capacity(total_puntos.len() * 20);
        for p in &total_puntos {
            let campos: Vec<String> = p.iter().map(|v| v.to_string()).collect();
            texto.push_str(&campos.join(","));
            texto.push('\n');
        }
        std::fs::write(ruta, texto)?;
        println!("Encaje: {} formas de onda en {}", total_puntos.len(), ruta);
    }

    println!("\nTotal de puntos procesados: {}", total_puntos.len());
    println!(
        "Etiquetas en la sesión: {} · {}\n",
        vista::n_etiquetas(&conteo_total), etiquetador.resumen()
    );
    vista::imprime_proporciones(&conteo_total);
    println!();
    print!("{}", vista::raster_sesion(&historial, ANCHO_RASTER_SESION, 24));
    println!("\nResumen de formas de onda por etiqueta (mismo eje vertical en todos los paneles, percentiles 0,5–99,5; lo que se sale va pegado al borde):\n");
    print!("{}", resumen_formas.galeria(GALERIA_POR_FILA, GALERIA_ANCHO_PX, GALERIA_ALTO_PX, GALERIA_MAX_PANELES));

    Ok(())
}
