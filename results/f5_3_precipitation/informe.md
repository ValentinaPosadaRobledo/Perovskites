# F5.3 (opcional): hull extendido con fosfato y carbonato

**Corrida:** `results/f5_3_precipitation/20261208T013930Z_f609f6eea6bc/`
- Código: commit `e7f0664`. Descarga registrada en `data/MANIFEST.json`, commit `ac57c27`.
- Datos: BD de MP 2026.09.28 y GGA/GGA+U (`MaterialsProject2020Compatibility`).
- Tamaño: 122 sistemas (61 elementos A × {P, C}), sin errores, 18 s.

Es un análisis descriptivo y exploratorio, solo para la tesis. Ninguna decisión depende de él.

## Qué se calcula

Para cada catión A y cada anión X ∈ {fosfato (P), carbonato (C)} se construyen dos diagramas
de Pourbaix del sistema {A, X, O, H}. Los parámetros son:

- concentración de A: 10⁻⁶ y 10⁻⁸ M;
- concentración de X: P = 1 mM (plasma) y C = 25 mM (bicarbonato);
- relación A:X = 1:100;
- pH: 7,4, 6,5 y 5,0;
- ventana de potencial de F5.1: −0,2 a 0,4 V frente a SHE.

Los dos diagramas son:

- **completo**, con todos los sólidos;
- **de referencia**, sin los sólidos que contienen A y X a la vez.

La fuerza impulsora de la precipitación es ΔE_hull(completo) − ΔE_hull(referencia), por
átomo de A. Es ≤ 0 por construcción, y 0 significa que no precipita. Un catión A está
**recapturado** si en alguna parte de la ventana la especie estable de A es un sólido A–X.

Para las composiciones de F5.3 en las que se libera A (patrón `only_A` o `both`), se cruza su
catión con este resultado (`by_composition.csv`).

## Resultado 1: el carbonato de DFT no es fiable (contraste con Ksp)

Se compararon los carbonatos de Ca, Sr y Ba con su Ksp experimental (`benchmark.csv`), a pH
7,4 y 1 µM de A. ΔG_exp = kT ln(Ksp/IAP), con α(CO₃²⁻) calculado de pKa 6,35 y 10,33.

| A | ΔG DFT (eV/A) | ΔG exp (eV/A) | DFT − exp | DFT precipita | Exp. precipita |
|---|---|---|---|---|---|
| Ca | −0,025 | +0,124 | −0,149 | sí | no |
| Sr | −0,065 | +0,078 | −0,143 | sí | no |
| Ba | −0,030 | +0,117 | −0,147 | sí | no |

DFT favorece la precipitación del carbonato unos **0,15 eV por átomo de A** más que el
experimento. Por eso predice CaCO₃, SrCO₃ y BaCO₃ en condiciones en las que la disolución
está subsaturada.

En el resto de las condiciones DFT no predice precipitación y su ΔG vale 0. En esas filas,
`dft_minus_exp` es solo una cota; el desacuerdo de signo se limita a los casos en que DFT sí
precipita.

**Consecuencia:** la recaptura por carbonato de los alcalinotérreos (Ca, Sr, Ba, Mg) es un
artefacto. La de los demás cationes (Pb, Cd, Zn, Co, Mn, Fe, Bi y lantánidos) no tiene
contraste y se considera de baja confianza.

## Resultado 2: el fosfato recaptura a los lantánidos, no a los alcalinotérreos

A pH 7,4 y 1 µM, el fosfato recaptura 18 de los 61 cationes A:

- lantánidos (La a Lu), Y y Sc;
- Bi, Al, Fe y Ta.

Para los LnPO₄ la fuerza impulsora es grande: −0,23 eV (La) a −0,68 eV (Lu) por átomo de A.
Su signo coincide con la solubilidad bajísima de los fosfatos de lantánido. El margen supera
con creces un error de DFT del orden del visto en los carbonatos. A pH 5, el LaPO₄ deja de
ser estable; los lantánidos más pesados siguen recapturados.

Ca, Sr, Ba y Mg **no** precipitan como fosfato a 1 µM, aunque la hidroxiapatita
(Ca₅(PO₄)₃OH) sí está entre las entradas. El resultado es coherente con una estimación por
Ksp: a 1 µM de Ca la disolución está subsaturada respecto de la apatita. La formación de
apatita in vivo ocurre con Ca²⁺ milimolar y por nucleación en superficie, y ninguna de las dos
cosas está en el modelo.

## Resultado 3: composiciones de F5.3 que liberan A

Fracción de composiciones que liberan A y cuyo catión se recapturaría:

- columna «C ajustado»: sin los alcalinotérreos, por el resultado 1;
- columna «cualquiera ajustado»: P o C ajustado.

| Etiqueta | pH | [A] (M) | n | P | C ajustado | Cualquiera ajustado |
|---|---|---|---|---|---|---|
| P | 7,4 | 1e-6 | 172 | 0,576 | 0,279 | 0,634 |
| P | 7,4 | 1e-8 | 180 | 0,561 | 0,194 | 0,617 |
| P | 6,5 | 1e-6 | 186 | 0,608 | 0,231 | 0,661 |
| P | 5,0 | 1e-6 | 188 | 0,527 | 0,096 | 0,548 |
| U | 7,4 | 1e-6 | 442 | 0,283 | 0,219 | 0,360 |

`summary.csv` trae las fracciones sin ajustar. A pH 7,4 y 1 µM son 0,576 / 0,517 / 0,872 en
las P, pero la cifra de carbonato está inflada por el artefacto del resultado 1. Las P tienen
más recaptura que las U porque entre ellas abundan los lantánidos en el sitio A.

**Frente de F5.2** (1 µM):

- **ErAlO₃ y TbGaO₃:** el Ln³⁺ liberado precipita como LnPO₄ a los tres pH. Es lo que
  describe la bibliografía del borrador (Li et al., 2014; 2015).
- **LuAlO₃:** no libera nada a pH 7,4. A pH 6,5 y 5 libera Lu³⁺, que precipita como LuPO₄.
- **EuVO₃:** el Eu se recaptura con fosfato y con carbonato, como Eu₅P₃O₁₃ y EuCO₃ (Eu²⁺).
  El vanadato sigue en disolución.
- **CaHfO₃:** a pH 7,4 solo aparece «recaptura» por CaCO₃. Es el artefacto del resultado 1,
  así que el Ca²⁺ seguiría disuelto.

## Limitaciones

1. **Error de DFT en los carbonatos:** unos −0,15 eV por átomo de A frente a Ksp. Invalida la
   recaptura por carbonato de los alcalinotérreos. Las demás predicciones de carbonato no
   tienen contraste.
2. **Equilibrio termodinámico:** no hay cinética, nucleación ni sobresaturación metaestable.
   El La³⁺ puede quedar sobresaturado durante días antes de formar LaPO₄ (Kastenhofer et al.,
   2024).
3. **Sistemas de un solo anión:** no se modela la competencia entre P y C, ni Ca²⁺ o Mg²⁺ del
   medio, ni complejantes orgánicos.
4. **Concentraciones:** las de A son fijas y las de anión, nominales. La relación 1:100 se
   eligió porque 25 000:1 hace fallar a pymatgen; 10 y 100 dan resultados idénticos.
5. **Una sola funcional** (GGA/GGA+U) y datos de iones de MPContribs, como en F5.1.
