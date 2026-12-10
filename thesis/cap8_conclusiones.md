<!--
Tesis de maestría — Capítulo 8 (borrador, F6.4): conclusiones y trabajo futuro. Resume los
capítulos 4–7 por objetivo específico; no introduce cifras nuevas.
-->

# Capítulo 8. Conclusiones y trabajo futuro

## 8.1 Conclusiones por objetivo

**OE1 — Conjunto de datos.** Se construyó un conjunto de 1 050 composiciones ABO₃ (226 positivas
y 824 no etiquetadas) a partir de Materials Project, con las perovskitas identificadas por la
conectividad de los octaedros BO₆ y no por la semejanza con un prototipo, que falla en ambos
sentidos. El etiquetado a nivel de composición separa las sintetizadas que no son perovskita, y
la revisión manual de 59 casos límite coincidió con la regla automática en los 42 decisivos. Se
reservó un conjunto externo de 126 composiciones definido por ocho elementos B, congelado antes de
modelar y abierto una sola vez.

**OE2 — Caída de rendimiento al extrapolar.** La partición aleatoria sobreestima la recuperación
de perovskitas no vistas cuando se retira una familia de elementos B (0,21) o un clúster químico
(0,13), pero no, por encima del margen de 0,05, cuando se retira un solo elemento A o B. H1 se
sostiene en dos de los cuatro esquemas. El análisis de distancias explica el nulo parcial: los
esquemas por elemento apenas extrapolan en los óxidos ABO₃. El modelo de grafos conserva su
ventaja sobre el composicional al extrapolar (H3 no se sostiene en ningún esquema), pero los
controles de simetría y de prototipos indican que buena parte de esa ventaja procede de la
estructura de entrada y no de una química transferible.

**OE3 — Modelo composicional frente a τ.** A la tasa de predicción positiva de τ, el modelo PU
composicional es no inferior a τ solo al reservar elementos A; en los demás esquemas el resultado
no es concluyente. A las tasas bajas propias del cribado, el modelo PU ordena las positivas mejor
que τ en todos los esquemas y en el conjunto externo. Sus variables determinantes son el balance
de carga y el factor de tolerancia de Goldschmidt, con un orden estable entre semillas.

**OE4 — Estabilidad acuosa (exploratorio).** La estabilidad electroquímica en la ventana
fisiológica separa las perovskitas conocidas de las hipotéticas, también al descontar la energía
sobre el hull. El frente de Pareto entre sintetizabilidad y estabilidad acuosa propone cinco
candidatas (EuVO₃, CaHfO₃, TbGaO₃, ErAlO₃ y LuAlO₃), cuya pertenencia depende de la partición
con que se mida la sintetizabilidad. Casi todas liberarían su catión A; en las de lantánidos, el
fosfato del medio lo recapturaría como LnPO₄. La bibliografía biomédica se concentra en unos pocos
prototipos que el modelo reconoce, y ninguna de las candidatas se ha estudiado para un uso
biomédico. Las candidatas son hipótesis termodinámicas para un primer cribado.

## 8.2 Conclusión general

Las cifras con que suelen evaluarse los modelos de sintetizabilidad dicen poco sobre su
comportamiento con química nueva. Para las perovskitas óxido ABO₃, la pérdida al extrapolar es
real pero depende de cuánto se aleje la prueba del entrenamiento; las comparaciones con
descriptores simples cambian de signo según la tasa de predicción positiva; y la ventaja de los
modelos estructurales depende en buena parte de la procedencia de la estructura. Ninguna de estas
conclusiones se obtiene con una validación cruzada aleatoria. La contribución de la tesis es una
evaluación preregistrada y reproducible que lo muestra y unas recomendaciones para evaluar estos
modelos (Sección 5.5).

## 8.3 Trabajo futuro

1. **Una regla de procedencia por esquema**: comparar en cada esquema la ventaja del modelo de
   grafos con la de la línea base de simetría, en lugar de hacerlo solo en la partición
   aleatoria.
2. **Modelos estructurales con estructuras relajadas** para todas las composiciones (por ejemplo,
   con potenciales interatómicos universales), para separar la química de la procedencia.
3. **Soluciones sólidas y perovskitas dopadas**, que dominan las aplicaciones y quedan fuera del
   espacio de etiquetas.
4. **Etiquetas de síntesis más finas**: condiciones ambiente frente a alta presión, y vía de
   síntesis, con extracción de la bibliografía.
5. **Otras clases químicas** (ABX₃ con X ≠ O, perovskitas dobles) con el mismo protocolo.
6. **Estabilidad acuosa con cinética y medio biológico**: velocidades de disolución, capas
   pasivantes y competencia entre aniones; y la validación experimental de alguna candidata del
   frente.
7. **Preregistro depositado antes de entrenar**, con el conjunto externo protegido también frente
   a herramientas genéricas de inspección de archivos.
