# Room Eigenmodes Simulator (Python)

Calculadora de **modos propios (autofrecuencias) de salas**, de código
abierto y multiplataforma (macOS, Windows, Linux), a partir de un modelo 3D
exportado como `.stl` (por ejemplo, desde SketchUp).

No depende de ningún software ni licencia comercial: usa únicamente
librerías de código abierto (FEM, mallado y visualización).

## Origen y créditos

Este proyecto es una reimplementación independiente, en Python, de la idea
y el modelo físico del **Room Eigenmodes Simulator** original, desarrollado
por **Agustín Ylio Arias** con el Application Builder de **COMSOL
Multiphysics®** v5.6:

- Repositorio original: https://github.com/Ylio7/room_eigenmodes_simulator
- Contacto: [agustin.arias@outlook.com](mailto:agustin.arias@outlook.com) · [LinkedIn](https://www.linkedin.com/in/agustin-ylio-arias/)

La app original requiere Windows (usa el runtime de COMSOL Multiphysics®,
sin versión para macOS). Este proyecto resuelve el mismo problema físico
(autovalores acústicos de Helmholtz con paredes rígidas) con herramientas
100% open source, para poder correrlo nativamente en macOS y Linux además
de Windows. No reutiliza código ni assets de COMSOL; toda la implementación
de este repositorio es nueva.

## ¿Qué calcula?

Resuelve el problema de autovalores de Helmholtz con paredes rígidas
(condición de Neumann, `dp/dn = 0`), el mismo modelo físico usado para
calcular los modos propios acústicos de un recinto:

```
∇²p + k²p = 0        dentro del volumen de la sala
∂p/∂n = 0             en todas las paredes (rígidas, sin perdidas)
```

La validez del cálculo fue verificada comparando los resultados contra la
fórmula analítica de modos de una sala rectangular (ver
[tests/test_box_validation.py](tests/test_box_validation.py)), con un error
relativo menor al 2% para los primeros modos.

## Funcionalidades

- Importar geometría (`.stl`; también `.step`/`.stp`/`.brep`).
- Reparación automática de la superficie (huecos, auto-intersecciones,
  superficies coincidentes típicas de exportaciones de SketchUp) y
  generación de malla volumétrica tetraédrica, con control de resolución.
- Cálculo de las autofrecuencias de la sala: por cantidad mínima de modos,
  o bien **todos los modos hasta una frecuencia de corte** (por ejemplo,
  hasta 250 Hz).
- Visualización 3D interactiva de la magnitud RMS de presión como SPL
  relativo (máximo 94 dB, mínimo 40 dB) con isocurvas, por modo. Como los
  modos propios no tienen una amplitud física definida, no es un SPL
  absoluto calibrado.
- **Plano de corte interactivo** (móvil y rotable, arrastrándolo con el
  mouse) que corta la malla volumétrica para inspeccionar la distribución
  de presión en el interior de la sala, no solo en las paredes. Muestra en
  pantalla, en tiempo real, el origen y la normal del plano, junto con los
  ejes de coordenadas (X/Y/Z) en el origen del modelo importado.
- Exportación de la tabla de frecuencias a `.txt`.
- Generación automática de un reporte PDF con la tabla de frecuencias y
  una imagen 3D del mapa de presión de **cada** modo calculado, pensado
  para poder ajustar el diseño acústico (ubicación de absorbentes/
  difusores) según las zonas de presión/velocidad de cada modo.

### Todavía no incluido

- Reproductor de tono puro por modo.
- Cálculo de frecuencia de Schroeder y hoja de análisis según criterio de
  Bonello.
- Importación directa de `.dwg`/`.dxf`.

## Instalación

Requiere Python 3.10 o superior.

**Opción rápida (macOS/Linux):**

```bash
./run.sh
```

Este script crea el entorno virtual, instala las dependencias (solo la
primera vez, puede tardar unos minutos) y abre la aplicación.

**Opción manual:**

```bash
python3 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python3 main.py
```

## Uso

Al abrir la aplicación:

1. **Importar modelo**: seleccionar el archivo `.stl` exportado desde
   SketchUp (agrupar todas las caras de la sala en un único sólido cerrado
   antes de exportar).
2. Elegir la **resolución de malla** (Baja/Normal/Alta/Muy alta).
3. Ajustar **cantidad mínima de frecuencias**, **calcular desde (Hz)** y,
   opcionalmente, **calcular todos los modos hasta (Hz)**, y presionar
   **Calcular**.
4. Seleccionar cualquier fila de la tabla de resultados para visualizar el
   mapa de presión de ese modo en el panel 3D (rotar/zoom con el mouse).
5. Activar **"Plano de corte interactivo (ver interior)"** para cortar la
   sala con un plano que se puede mover y rotar arrastrándolo con el mouse,
   y así inspeccionar la presión en el interior del volumen.
6. **Exportar tabla** guarda las frecuencias en un `.txt`.
7. **Generar reporte** produce un PDF con la tabla y una imagen 3D por cada
   modo calculado.

## Modelos de ejemplo

La carpeta [examples/](examples) incluye algunos modelos `.stl` listos para
importar y probar la aplicación:

| Archivo | Descripción |
|---|---|
| `paralelepipedo_2.6x3.2x2.0.stl` | Sala rectangular regular de 2.6 x 3.2 x 2.0 m. |
| `esfera.stl` | Esfera de radio 5.184 m. Sirve para validar el solver contra la fórmula analítica de la cavidad esférica rígida (el primer modo, triple degenerado, da ≈22 Hz tanto en el cálculo como en la fórmula cerrada). |
| `esferoide.stl` | Esferoide (elipsoide) de proporciones irregulares, para probar el mallado sobre superficies curvas no triviales. |
| `nagualito_cascaron.stl` | Cáscara (envolvente) de una sala real, modelada en SketchUp. |

## Tests

```bash
pip install pytest
pytest tests/ -v
```

Los tests generan una caja rectangular de prueba y comparan los modos
calculados contra la fórmula analítica cerrada para una sala rectangular.

## Notas sobre modelos complejos (muebles, molduras, etc.)

Los modelos reales exportados desde SketchUp suelen tener superficies
coincidentes entre grupos (paredes/piso/techo/muebles) y pequeñas
auto-intersecciones. Por eso la geometría se repara automáticamente
(`pymeshfix`) antes de generar la malla volumétrica (`tetgen`). Si un
modelo falla al importarse, revisar en SketchUp que todas las caras estén
agrupadas en un único sólido cerrado (clic derecho > Entity Information
debe mostrar un volumen, no "undefined").

## Unidades del modelo

Esta app asume que el modelo está en **metros**. SketchUp permite modelar
en cualquier unidad (Ventana > Información del modelo > Unidades), y un
archivo exportado en milímetros o pulgadas sin darse cuenta produce
autofrecuencias erróneas (típicamente aparecen como "se calcularon 0
modos", ya que las frecuencias quedan muy por debajo del mínimo
configurado).

Al importar, la app detecta automáticamente si el tamaño del modelo no es
plausible para una sala (por ejemplo, miles de "metros" de lado) y aplica
el factor de conversión correspondiente, avisando con un mensaje. Si la
detección automática no es correcta, se puede elegir manualmente la
unidad desde el desplegable **"Unidades del modelo"** antes de importar.

## Estructura del proyecto

```
main.py                     Punto de entrada (lanza la GUI)
requirements.txt
roommodes/
  geometry.py               Importación STL + reparación + malla tetraédrica
  solver.py                 Ensamblado FEM + autovalores (modos propios)
  visualize.py              Renderizado 3D (PyVista) del mapa de presión
  report.py                 Generación de reporte PDF
  export.py                 Exportación de tabla de frecuencias
  gui.py                    Interfaz gráfica (PySide6 + PyVista)
tests/
  test_box_validation.py    Validación contra la fórmula analítica
examples/
  *.stl                     Modelos de ejemplo (ver sección de arriba)
```

## Licencia

MIT. Ver [LICENSE](LICENSE). No incluye ningún archivo, código ni asset del
proyecto original en COMSOL Multiphysics®.
