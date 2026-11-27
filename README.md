# Modelo SIR: propagación de epidemias y malware

Proyecto final de Computación Científica (Ingeniería de Sistemas), línea 9.
Autores: Juan Felipe Borbón, Isabella Garzón y Juan José López. Profesor: Andrés Julián Castrillón Vásquez.

Comparamos los métodos de Euler y Runge–Kutta de orden 4 (RK4) sobre el modelo SIR y ajustamos β y γ por mínimos cuadrados a un brote real de gripe (internado inglés, 1978).

## Contenido
- `sir_final.py`: todo el código (Parte A: Euler y RK4; Parte B: ajuste a datos reales).
- `figuras/`: las cinco figuras que genera el programa.
- `salida_del_programa.txt`: lo que imprime el programa al ejecutarlo.
- `Informe_Final_Modelo_SIR.pdf` y `Poster_Modelo_SIR.pdf`.

## Cómo ejecutarlo
```
pip install numpy scipy matplotlib
python sir_final.py
```
Imprime los resultados y guarda las figuras en la carpeta `figuras/`.

## Resultados principales
- Con los parámetros del libro (β = 1.4247, γ = 0.14286, R₀ ≈ 10), RK4 con paso de 1 día es unas 10 veces más preciso que Euler con paso de 0.125 días.
- Ajuste al brote de 1978: β = 1.665 ± 0.026, γ = 0.448 ± 0.016 por día, R₀ = 3.72.
- Ajustar con Euler y paso de 1 día sesga los parámetros (β +28 %, γ +36 %).

## Créditos y fuentes
- Base: Programa 2.1 de Keeling, M. J. y Rohani, P. (2011), *Modeling Infectious Diseases in Humans and Animals*, Princeton University Press (versión Python de Ilias Soumpasis, sitio web del libro, University of Warwick). Nuestros cambios: Python 3, Euler y RK4 propios, estudio de error, contención y ajuste por mínimos cuadrados.
- Datos del brote: Anonymous (1978), *Influenza in a boarding school*, BMJ; valores del paquete `outbreaks` de R.
- Referencias completas en el informe.
