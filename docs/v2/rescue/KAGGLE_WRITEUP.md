# AI ROBOTIX — Scientific Reproducibility Engine
## Starter Collection Edition — propuesta de participación
Autor: Juan César Curay Benites

### Propósito
AI ROBOTIX investiga afirmaciones científicas mediante recuperación de evidencias, asistencia de modelos locales y cálculos deterministas. Una afirmación no se considera verificada únicamente por la opinión de un modelo generativo.

### Flujo
Inventario de documentos y datos → extracción de afirmaciones → recuperación contextual → análisis de métodos, población y procedencia → cálculo admisible → comparación → informe trazable con incertidumbre. El sistema distingue procedimientos sobre observaciones (A), recálculos publicados (B) y evidencia documental o abstenciones (C).

### Resultados observados
RC6 procesó cinco estudios, detectó 20 afirmaciones, realizó 19 investigaciones contextuales y se abstuvo en las 20 afirmaciones. Posteriormente se ejecutaron celdas de adaptación a las estructuras reales de los ejemplos iniciales: Meigs 6 cálculos descriptivos, Cohen 12, Strittmatter 3, Parsons 2 y Mathys 1. Total 24, incluyendo tres cálculos ya disponibles y operaciones relacionadas. No son 24 afirmaciones verificadas.

En CancerSEEK se observaron cuatro coincidencias numéricas de tres indicadores: controles positivos, especificidad y mediana de sensibilidad. Dos filas permanecieron sin clasificación concluyente. El alcance de la comparación sigue limitado; no se promovió ninguna afirmación a verificada ni contradicha. Reproducciones independientes: cero.

### Caso de fallo
El adaptador inicial esperaba columnas explícitas de matriz de confusión. Una implementación posterior rechazó tres filas no reconocidas. La adaptación procesó registros asignados, identificó una nota y conservó dos filas pendientes. La coincidencia numérica no sustituyó la confirmación metodológica.

### Tecnologías, tiempo y costos
Python, BGE-small-en-v1.5 (revision 5c38ec7c405ec4b4b94cc5a9bb96e735b38267a), MedGemma (revision 394ee9f08c07a240872abc64a7b63e0bb8cbc13b), Qwen2.5-7B-Instruct (Kaggle version 1). Modelos locales; configuración y perfiles efectivos descritos en el README y model card. RC6: 14 llamadas locales, 793.3 s de procesamiento de la colección y 839.3 s de celda completa. Costo comercial de APIs: USD 0; costo de hardware no medido. Adaptaciones posteriores sin medición separada.

### Reproducibilidad y límites
El repositorio incluye código, instrucciones, ejemplos sintéticos y módulo experimental de adaptación. La adaptación observada se ejecutó en celdas de Kaggle; el módulo consolidado no se ha vuelto a ejecutar de extremo a extremo. Los dossiers originales conservan las abstenciones. El desarrollo usó los cinco ejemplos iniciales; la generalización a estudios no vistos no está demostrada. No se incluyen datos restringidos, informes privados ni pesos de modelos.

Repositorio: https://github.com/juancesardev/ai-robotix-science-engine
