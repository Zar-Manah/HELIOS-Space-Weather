# PROTOCOLO V13 — PRE-REGISTRO CONGELADO

Este documento es el contrato previo al entrenamiento de la ola v13. No
contiene resultados, ni puntuaciones, ni tablas de rendimiento. Su única
función es fijar, antes de ver un solo log de entrenamiento, qué datos se
pueden tocar, cómo se construyen las probabilidades, cómo se calibran y qué
decisiones quedan prohibidas.

El bloque 2020–2026 no se lee, no se puntúa y no participa en ninguna decisión
de este protocolo. La evaluación pública de v13, si existe, será un acto
posterior y separado; este documento no la autoriza.

## 1. Artefactos congelados

La única base de datos permitida es `data/processed/icme_dataset_rt_rtsw_native_v13.npz`
(72 columnas, rejilla 1995-01-01 00:00 a 2026-07-31 00:00, 3.321.793 filas).
La física de Stage-2 sale exclusivamente de
`data/processed/icme_phys_rtsw_native_v13.npz`, con la misma rejilla `t`
verificada fila a fila. El catálogo de etiquetas es
`data/processed/icme_events_v13_clean.parquet`. Las etiquetas multitarea
auxiliares salen de `data/processed/icme_multitask_rt_merged_v10.npz`
(`mo, sheath, icme, onset, end`).

Los artefactos v8, v10 y v12 no se tocan, no se reescriben y no se usan como
fuente de física en v13. El manifiesto del constructor
`results/rtsw_native_v13_manifest.json` y el informe de paridad
`results/rtsw_native_v13_parity.json` deben validar con `bench/audit_v13.py`.
El JSON de paridad se escribe con `allow_nan=False`; un `NaN` o un `Infinity`
literal es un fallo del contrato, no un valor admisible.

## 2. Bloques temporales

La línea temporal anterior a 2020 se divide en bloques contiguos y expandibles.
Cada bloque declara su papel, su rango y un mínimo de eventos del catálogo
limpio. El bloque de calentamiento 1995 queda excluido de toda pérdida y de
toda selección mediante `warmup_mask`.

- `warmup`: 1995-01-01 a 1996-01-01. Papel: excluido. No entrena, no calibra,
  no selecciona.
- `train`: 1996-01-01 a 2004-01-01. Papel: entrenamiento base. Cubre ocho años
  efectivos y 271 eventos.
- `val_select`: 2004-01-01 a 2006-01-01. Papel: selección de checkpoint y de
  punto de operación. Nunca se puntúa como OOF. Contiene 54 eventos, por encima
  del mínimo de 20.
- `oof_eval`: 2006-01-01 a 2017-01-01. Papel: evaluación out-of-fold. Contiene
  249 eventos.
- `holdout`: 2017-01-01 a 2020-01-01. Papel: reserva intacta. No entra en
  ningún ajuste, calibración, umbral ni selección de este protocolo. Contiene
  32 eventos.

La expansión de bloques solo puede añadir bloques contiguos, con el mismo orden
`train < val_select <= oof_eval`, y con `val_select` de al menos 20 eventos.
`bench/v13_pipeline.py` rechaza cualquier solapamiento, cualquier hueco y
cualquier `val_select` menor de 20 eventos. Un solo año de mínimo solar (2007
con 7 eventos, 2008 con 5) no puede ser `val_select` ni el único año de una
calibración Platt.

El catálogo se lee con `v13_pipeline.read_events`, que aplica el filtro
`start < 2020-01-01` en el propio parquet: ninguna columna de una fila de
2020–2026 se materializa durante una decisión v13. Además, `DECISION_END` fija
el 2017-01-01 como parada dura: `stage1_stream` se niega a calcular
probabilidades más allá de esa fila y `stage2_fit_for_year` se niega a puntuar
un año fuera de 2006–2017 inclusive (Y=2017 solo usa `label_year < 2017`; todo
Y>2017 lanza `ProvenanceError`). La reserva 2017–2020 no entra en ninguna
calibración, umbral ni métrica de este protocolo.

## 3. Stage-1: arquitecturas y comando

Solo se admiten arquitecturas con contrato causal verificado: `unet`,
`resconformer`, `gatedssm`, `gatedtcn` y `convnextlstm`. `cnnlstm` queda
prohibido en v13. El comando de entrenamiento lo emite
`bench/v13_pipeline.py::train_command` y siempre incluye:

- `--events icme_events_v13_clean.parquet`;
- `--dataset icme_dataset_rt_rtsw_native_v13.npz`;
- `--multitask icme_multitask_rt_merged_v10.npz`;
- `--mt-weights 0.3,0.4,1.0,0.25,0.25` (orden `mo, sheath, icme, onset, end`);
  `icme` es la cabeza puntuada y lleva el peso completo; `mo` es auxiliar y
  nunca recibe `1.0`;
- `--main-head icme`;
- `--use-warmup-mask 1`;
- `--phys-source icme_phys_rtsw_native_v13.npz`;
- `--causal 1`, `--crop 1152`, `--select soft` y un
  `--out-dir checkpoints/v13` propio;
- `--batch 8`, `--epochs 24`, `--steps 180`, `--loss dice` (validado en
  `dice`, `tversky`, `focal`) y `--seed 7` por defecto;
- `--init-encoder` solo cuando se encadena un encoder ya entrenado.

`train_icme.py` debe fallar si `--main-head` no está en los nombres del
multitarea. No existe la caída silenciosa a la cabeza 0. La máscara de pérdida
se multiplica por `~warmup_mask` y la selección `soft` enmascara `soft_dice` y
`average_precision` con la misma `valid` del tramo de selección. `boundary_f1`
se declara nulo cuando hay máscara, porque un hueco no es un borde.

Las probabilidades de Stage-1 se calculan siempre con
`sliding_prob_block(..., crop=1152, stride=288)`: cuatro fases alineadas al día
UTC de 288 muestras, nunca `stride=24`, y nunca leyendo `Z[hi:]`. La cobertura
es exactamente cuatro crops por fila cuando `lo >= 864`; en el warm-up inicial
solo se omiten los inicios negativos, jamás se recortan. La cabeza se selecciona
por nombre con `mt_names` y se reordena a `HEADS`, nunca por posición asumida.
Los logits se copian a CPU antes de acumular en `float64`.

El perfil vivo `LIVE_PROFILES["v13"]` declara
`ckpt=checkpoints/v13/layer1_live_meta_v13.joblib`, `ckpt_dir=checkpoints/v13`,
`arch_order=(unet, resconformer, gatedssm, gatedtcn, convnextlstm)`, los cinco
tags `v13_*` con `suf=""`, `dataset=rtsw_native_v13`, `mask=None` y
`probmean_threshold=None`. `helios_local.L1_ARCH` contiene las cinco entradas
`v13_*` con los `DEFAULT_WIDTHS` de `models/build.py`; `member_order_ok` y
`layer1_live` usan el `arch_order` del perfil y cargan desde `ckpt_dir` sin
alterar el perfil por defecto `v8`. `layer1_live` pasa
`ckpt=live_meta.checkpoint(profile_name)` a `live_meta.calibrate_members` para
que la calibración del boletín use el payload del perfil activo (v13) y no el
de v8.

## 4. Stage-1 OOF y Platt

El modelo base se entrena en `train` y se selecciona en `val_select`. Para cada
fold anual `Y` de 2006 a 2017 se entrena una copia estrictamente anterior:

- entrenamiento: 1996-01-01 hasta el inicio del bloque de selección;
- selección rodante: partiendo de `Y-2` hasta `Y`, siempre anterior a `Y`;
- `Y` no participa en el entrenamiento, en la selección ni en la calibración.

`stage1_fold_ranges` exige al menos 20 eventos verificados del catálogo limpio
pre-`DECISION_END` en el bloque de selección. Si `[Y-2, Y)` no los alcanza,
retrocede `Y-3`, `Y-4`, ... sin bajar de cuatro años de entrenamiento. En el
mínimo solar `Y=2009`, `[2007, 2009)` solo tiene 12 eventos y la selección pasa
a `2006-01-01:2009-01-01` (26 eventos) con entrenamiento
`1996-01-01:2006-01-01`; el resto de años `2006..2016` ya superan 20 con dos
años. El fold terminal `Y=2017` usa entrenamiento
`1996-01-01:2015-01-01` y selección `2015-01-01:2017-01-01` (46 eventos). Se
rechaza con `ProvenanceError` cualquier `Y<2006` o `Y>2017`. La auditoría
verifica los folds 2006..2017 (mínimo de 20 eventos y rango exacto de 2017) y
que `Y=2005` y `Y=2018` lanzan `ProvenanceError`. `fold_tag(arch, Y)` nombra
los checkpoints: `v13_base_{arch}` para `Y=None`, `v13_oof{Y}_{arch}` para
`2006<=Y<2017` y `v13_{arch}` para `Y=2017`.

La calibración Platt de Stage-1 se ajusta **solo** con filas de fase fuera de
muestra: las del `val_select` del fold previo a `Y` (p. ej. 2004-2006 para el
bloque base y el `val_select` rodante para cada OOF). Nunca se ajusta sobre
`1996-2003`, que es in-sample, ni sobre el propio año `Y`. Se usan las filas de
fase cada 288 muestras y solo desde que existen 864 filas reales de lookback;
las primeras fases sin ese pasado no entran. Nunca se ajusta Platt sobre
`stride=24` ni sobre una suavización distinta de la que sirve la inferencia. La
corriente se calcula con `stage1_stream`, que la trunca en la parada dura de
2017 y rechaza cualquier ventana que no empiece en una fase UTC de 288 muestras.

`fit_stage1_platt` acepta también un bloque local `[offset, offset+len(p))`:
valida `0 <= offset <= lo < hi <= offset+len(p)` y desplaza las filas de fase
restando `offset`, de modo que el resultado es idéntico al de la corriente
completa.

`fit_stage1_platt(..., *, offset=0, target_prior=None)` admite además un
desplazamiento causal bayesiano del intercepto Platt. Si `target_prior` no es
`None`, exige que sea finito con `0 < target_prior < 1` (si no,
`ProvenanceError`), toma `pn = prior_now`, calcula
`delta = logit(target_prior) - logit(pn)` y deja la pendiente `a` intacta:
guarda `b_fit = b` y actualiza `b = b_fit + delta`, añadiendo `target_prior` e
`intercept_shift = delta`. El prior objetivo se obtiene con
`_causal_train_prior(t, y_icme, val_lo_i)`: toma
`tr_lo = block_rows(t, "1996-01-01", "1996-01-02")[0]` (excluye el calentamiento
1995), evalúa `phase_rows(tr_lo, val_lo_i)`, exige al menos 20 filas de fase y
que la media de `y_icme` en esas filas esté estrictamente en `(0, 1)`; ninguna
fila `>= val_lo_i` interviene. Con `target_prior=None` el resultado es idéntico
al ajuste sin desplazamiento.

Las probabilidades OOF se cachean por año con `prob_v13_{arch}_oof_{Y}.npz`
(`2006 <= Y < 2017`), además de los bloques fijos del protocolo. Un caché
anual solo contiene `[Y-01-01, Y+1-01-01)` y declara `block="oof_{Y}"`. Con
`--val-fold`, `--year Y` (`2006 <= Y <= 2017`, exigiendo `--block oof_eval`)
evalúa el rango de validación `[val_lo, val_hi)` del fold (que siempre termina
en o antes de `DECISION_END`) y guarda `prob_v13_{arch}_oof_{Y}_val.npz` con
`block="oof_{Y}_val"`. `valid_block_name` acepta `oof_{Y}` para 2006..2016 y
`oof_{Y}_val` para 2006..2017; cualquier otro nombre es un error de
procedencia.

La generación de candidatos es fija y pre-registrada: histéresis con
`open=0.35` y `close=0.15` sobre la corriente calibrada OOF, mediana causal de
3 muestras, longitud mínima de 12 muestras (1 h) y fusión de huecos de hasta 72
muestras (6 h). No se filtra por año de referencia ni se elige el umbral con
los años que se van a puntuar.

## 5. Stage-2: física v13 y OOF anidado

Stage-2 usa exclusivamente `icme_phys_rtsw_native_v13.npz`. Quedan fuera las
columnas que dependen de Wind o de un canal no publicado:
`na_np`, `w_perp`, `strahl_bi`, `RMS_SD_B`, `F_over_RMS` y toda la familia
`pre1h_RMS_SD_B_*` / `pre6h_RMS_SD_B_*`. El filtro
`stage2_feature_columns` elimina cualquier nombre que contenga esos tokens,
también los derivados (`_mean`, `_std`, `_max`, `jump*`, `slope*`).

`features_of` y `phys_extras` reciben siempre `prefix_h` de forma explícita.
Nadie muta `rt_meta_clean.PREFIX_H`. La ventana de decisión es `[s, s+k)` con
`k = min(e-s, prefix_h/CADENCE_H)`; la auditoría envenena todas las filas
posteriores a `s+k` y exige que las features no cambien. `features_of` acepta
`open_thr` para `icme_frac_above_open`: v13 pasa `open_thr=0.35` (su `OPEN`),
también desde `live_meta.predict` con el `hyst_open` del payload cuando
`stage2_contract=="v13"`. `build_stage2_matrix` falla con `ProvenanceError` si
algún array físico no nulo de `phys` no tiene la longitud de la rejilla de `P`
(`P.shape[-1] == len(v)`).

Para cada año `Y` de evaluación OOF (2006–2017) se ajustan el mapa Platt y el
umbral de Stage-2 **solo** con candidatos cuyo `label_year < Y`. `label_year`
es el año en que cierra el candidato, de modo que un candidato que cruza el 31
de diciembre hacia `Y` no entrena el modelo que puntúa `Y`. La misma regla se
aplica a los eventos verdaderos que entran en el recall y en el presupuesto de
falsas alarmas: `stage2_true_runs` recorta la lista a las runs que empiezan
antes de `Y`. El umbral se elige sobre las probabilidades pre-`Y` con
presupuesto de falsas alarmas `FA_BUDGET=0.015` por día y la rejilla fija de
0.05 a 0.95. Una predicción vacía nunca gana. Los años anteriores a 2004 no
entrenan Stage-2; el primer bloque anidado útil empieza en 2004 y el primer año
puntuado es 2006. Tanto `stage2_true_runs` como `stage2_fit_for_year` admiten
`Y <= 2017` inclusive y rechazan cualquier `Y > 2017` con `ProvenanceError`.

Las familias Stage-2 pre-registradas son `logreg`, `hgb`, `hgb3`,
`extratrees`, `rf` y `lgbm`; `stage2_model` rechaza cualquier otra (incluido
`v1_lgbm`). Las mezclas canónicas `blend:<a>+<b>@<w>` exigen que `a` y `b`
pertenezcan a `STAGE2_MODELS`, que `a<b` y que `w` sea una de las ponderaciones
`(0.35, 0.5, 0.65)`; `stage2_spec` devuelve `rt_meta_clean.BlendModel((a, b),
w)` para una mezcla válida y el modelo registrado para un nombre simple. Ambas
listas se sellan en `lock["decoding"]` como `stage2_models` y
`stage2_blend_weights`.

## 6. Duplicados y catálogo

`events_for_eval` elimina las filas con `dup_of` no vacío y las filas con
`eval_ok` falso. Un alias o una copia no verificada no puede mover el prior de
Platt, el número de `true_runs`, una etiqueta ARCADE ni una métrica. La regla de
etiqueta positiva de Stage-2 es la de ARCADE: el candidato cubre al menos el
10 % de la duración de un evento del catálogo.

## 7. Procedencia y cachés

Cada `prob_v13_*.npz` guarda y valida, sin excepción, estos campos:
`ckpt_sha256`, `dataset_sha256`, `phys_sha256`, `code_sha256`, `arch`, `block`,
`tag`, `stride`, `heads` y `mt_names`, además de la matriz `p` con forma
`(5, T)`. Una caché no se reutiliza por existir ni por tener cinco cabezas: se
reutiliza solo si el checkpoint, el dataset, la física, el código, la
arquitectura, el bloque, la etiqueta, el stride y el orden de cabezas coinciden
byte a byte. Un cambio de un solo byte en cualquiera de esos insumos invalida
la caché y obliga a recalcularla.

`CODE_FILES` contiene los dieciséis ficheros que pueden cambiar un resultado
v13: el constructor, los colectores, la física, la capa live, el meta, el
entrenador, el preentrenador SSL, las métricas, el pipeline y esta auditoría.
El manifiesto del constructor guarda el SHA256 de cada uno; la auditoría
compara el conjunto completo y falla si falta uno o si un byte cambió.
`bench/pretrain_ssl.py` resuelve `--dataset` y `--events` aceptando rutas
absolutas o existentes además de nombres en `data/processed/`, escribe en
`--out-dir` (por defecto `checkpoints`, creando el directorio) y con
`--use-warmup-mask 1` prohíbe `--hi` posterior a `2017-01-01`, exige
`warmup_mask` en el `.npz`, multiplica la máscara L1 por
`base_valid * (~warmup_mask)` y omite los pasos con máscara efectiva suma `< 16`.

## 8. Congelación

Antes de entrenar se ejecuta:

`python3 bench/v13_pipeline.py freeze-protocol`

Ese comando escribe `results/v13_protocol_lock.json` con el SHA256 de este
documento, el SHA256 combinado del código, los SHA256 de dataset, física,
eventos y multitarea, la tabla de bloques con sus recuentos de eventos y filas,
y las constantes de decodificación (histéresis, rejilla de umbrales, presupuesto
de falsas alarmas, horizonte de Stage-2, modelos permitidos y pesos de mezcla
`stage2_blend_weights`). La auditoría
`python3 bench/audit_v13.py` verifica el lock, el manifiesto, la paridad, la
física, la causalidad de Stage-2, el filtro de features y todas las cachés
existentes. Si algo no cuadra, sale con código distinto de cero. El pipeline no
entrena: solo planifica, congela, escribe cachés con procedencia y ejecuta el
cierre de evaluación y exportación descrito en la sección 9.

## 9. Cierre del pipeline: `load_v13_phys`, `eval-oof`, `export-deploy` y `eval-holdout`

`load_v13_phys(lo, hi, *, t_ref=None, phys_path=PROC/PHYS, allow_holdout=False)`
lee `t_phys` y la lista `features` del `.npz` de física (nunca devuelve `t` ni
`features` como canales) y devuelve `{name: float32[lo:hi]}`. Exige
`0 <= lo < hi <= len(t_phys)`; sin `allow_holdout` exige
`hi <= decision_rows(t_phys)` (2017-01-01) y con `allow_holdout=True` exige
`hi <= block_rows(t_phys, DECISION_END, HOLDOUT_END)[1]` (2020-01-01). Si se
pasa `t_ref`, exige `np.array_equal(t_phys[lo:hi], t_ref[lo:hi])`. Cualquier
cruce lanza `ProvenanceError`.

`stage2_specs()` devuelve las 51 specs pre-registradas: los 6 modelos de
`STAGE2_MODELS` y los 45 blends canónicos `blend:<a>+<b>@<w>` (`a < b`,
`w in (0.35, 0.5, 0.65)`). `stage2_oof_probs(cand, F, model_name)` usa
`cand["label_year"]` y `cand["label"]` (nunca `rt_meta_clean.oof_scores`, que
lee `cand.year` y cae a un 70/30 cronológico con dos años). Exige
`len(F) == len(cand)` y al menos dos años; hace Leave-One-Year-Out puro
también con dos años (`2004 <-> 2005` al puntuar `Y=2006`). En cada fold
exige `tr.sum() >= 20`, dos clases en `tr` y test no vacío; un fallo es
`ProvenanceError`, nunca un skip silencioso. Devuelve `float64` finito; para
un blend combina `w * oof[a] + (1 - w) * oof[b]`, idéntico a `BlendModel`.

`_assemble_oof_stream(t, y_icme, y_max, *, ckpt_dir, cache_dir=CACHE,
dataset_path=PROC/DATASET, phys_path=PROC/PHYS, code_hash)` valida
`2006 <= y_max <= 2016` y ensambla `P_win` de forma
`(5, len(ARCHS), end_i - s0)` sobre `[2004-01-01, (y_max+1)-01-01)`, con
`s0 = block_rows(t, STAGE2_START, DECISION_END)[0]`. Para `[2004, 2006)`
carga `prob_v13_{arch}_val_select.npz` con
`expected={"arch", "block": "val_select", "tag": fold_tag(arch, None)}` y
`ckpt_dir/icme_{fold_tag(arch, None)}.pt`, exige forma
`(len(HEADS), va_hi - va_lo)` y ajusta Platt solo sobre la cabeza 0 con
`fit_stage1_platt(p_raw[0], y_icme[va_lo:va_hi], va_lo, va_hi,
offset=va_lo, target_prior=_causal_train_prior(t, y, va_lo))`; las cabezas
1..4 quedan en crudo, igual que `live_meta.calibrate`. Para cada año `k` de
`2006..y_max` usa
`y0_k, y1_k = block_rows(t, f"{k}-01-01", f"{k+1}-01-01")`,
`_, val_range_k = stage1_fold_ranges(k)` y
`vl_k, vh_k = block_rows(t, *val_range_k.split(":"))`; carga `oof_{k}` y
`oof_{k}_val` con `tag_k = fold_tag(arch, k)` y el checkpoint
`ckpt_dir/icme_{tag_k}.pt`, exige formas `(len(HEADS), y1_k - y0_k)` y
`(len(HEADS), vh_k - vl_k)`, y ajusta Platt solo sobre la cabeza 0 de
`oof_{k}` con `fit_stage1_platt(p_val[0], y_icme[vl_k:vh_k], vl_k, vh_k,
offset=vl_k, target_prior=_causal_train_prior(t, y, vl_k))`. Las slices de
`y_icme` son locales al bloque cargado. Devuelve
`(P_win, {"platt_base", "platt_by_year", "note_2004_2005",
"platt_prior_shift"})`, con
`note_2004_2005 = "val_select Platt fitted on 2004-2005 (in-sample 2
scalars); 2006+ strictly OOF"` y
`platt_prior_shift = "causal_1996_to_val_lo"`. `P_win` no puede contener
NaN/Inf ni huecos.

`eval-oof --out results/v13_oof_eval.json [--ckpt-dir checkpoints/v13]`
llama a `_assemble_oof_stream(..., 2016, ...)` una sola vez y recorta
`[:, :, :y1 - s0]` en cada año `Y` de `2006..2016`; la física se carga solo
hasta `y1`. Verifica `"torch" not in sys.modules` justo antes de ajustar
Stage-2. Decodifica `cand_pre` con `true_runs_of(..., lo=s0, hi=y0)`
desplazados `-s0`, suma `+s0` a `s` y `e`, filtra
`(label_year >= 2004) & (label_year < Y) & (e < y0)` y hace
`reset_index(drop=True)`; decodifica `cand_y` con la ventana hasta `y1`,
suma `+s0`, filtra `label_year == Y` y, si `Y < 2016`, también `e < y1`.
Prefija `lead = min(288, s0)` columnas NaN a `P_win`, construye
`build_stage2_matrix` con `prefix_h=STAGE2_PREFIX_H` y `open_thr=OPEN` sobre
la ventana física `[s0 - lead, y1)`. Si `cand_y` no está vacío exige que
`F_y` tenga las mismas columnas que `F_pre` y lo reordena a ese orden. Ajusta
una sola vez los 6 modelos base en `F_pre`, obtiene `p_raw_y_by_model` y
`oof_pre_by_model[m] = stage2_oof_probs(cand_pre, F_pre, m)`; para cada una
de las 51 specs combina linealmente `w * a + (1 - w) * b` cuando es blend,
llama a `stage2_fit_for_year(cand_pre, p_pre, Y, true_runs=true_runs_of(ev_dec,
t, lo=s0, hi=y0), t_ns=t, budget=FA_BUDGET)`, calibra `p_raw_y` con
`fit["platt"]` y filtra `>= fit["threshold"]`. Puntúa cada año con
`rt_walkforward.event_scores(..., criterion="overlap")` y `fa_per_day`. El
agregado 2006-2016 usa `i2006, i2017 = block_rows(t, "2006-01-01",
DECISION_END)`, `pred_all` ordenado, `ev_agg` filtrado a eventos con
`start >= 2006-01-01`, `tr_agg = true_runs_of(ev_agg, t, lo=i2006,
hi=i2017)` (sin doble conteo de eventos que cruzan el 31 de diciembre) y
`tr_overlap = true_runs_of(ev_dec, t, lo=i2006, hi=i2017)` solo para
`fa_per_day`. `winning_spec` se elige con la regla lexicográfica `(f1,
-fa_per_day)` bajo `fa_per_day <= FA_BUDGET`; una predicción agregada vacía
nunca gana el `best`, y el fallback es `(-fa_per_day, f1)`. El JSON se
escribe estricto con `allow_nan=False` e incluye `protocol_lock_sha256`,
`code_sha256` y `platt_prior_shift = "causal_1996_to_val_lo"`.

`export-deploy [--oof-json results/v13_oof_eval.json] [--spec ...]
[--ckpt-dir checkpoints/v13] [--out checkpoints/v13/layer1_live_meta_v13.joblib]`
confina la salida a `checkpoints/v13/`: resuelve `out.resolve()` y exige que
esté estrictamente dentro de `(ROOT / "checkpoints" / "v13").resolve()`,
rechazando rutas fuera (incluido `checkpoints/layer1_live_meta*.joblib`).
Solo los tests pueden pasar `allow_custom_out=True` a la función Python; el
CLI no lo expone. Si no se pasa `--spec`, lee `--oof-json` y exige
`oof["protocol_lock_sha256"] == sha256_file(LOCK)` y
`oof["code_sha256"] == code_sha256()` antes de aceptar `winning_spec`.
Valida la spec con `stage2_spec`. Verifica `"torch" not in sys.modules` antes
de ajustar Stage-2, ensambla `_assemble_oof_stream(..., 2016, ...)`, decodifica
`cand_pre` (`2004..2016`, `label_year < 2017`, `e < y2017`), construye `F_pre`
con el mismo `lead` de 24 h y coordenadas globales, obtiene `p_oof_pre` por
`stage2_oof_probs` (o combinación lineal para blends) y
`fit2017 = stage2_fit_for_year(..., 2017, true_runs=true_runs_of(ev_dec, t,
lo=s0, hi=y2017), ...)`. Las 5 `platt_live[arch]` salen exclusivamente de los
cachés terminales `oof_2017_val` (`_, vr17 = stage1_fold_ranges(2017)`,
`vl17, vh17 = block_rows(t, *vr17.split(":"))`,
`tag = fold_tag(arch, 2017)`, checkpoint `ckpt_dir/icme_{tag}.pt`), con
`fit_stage1_platt(p_val[0], y_icme[vl17:vh17], vl17, vh17, offset=vl17,
target_prior=_causal_train_prior(t, y_icme, vl17))`;
`oof_2017_val` nunca se usa para calibrar `cand_pre`. Ajusta
`model = stage2_spec(spec)` sobre `F_pre` y guarda con `joblib.dump`:
`model`, `features = list(F_pre.columns)`, `calibration`, `threshold`,
`threshold_stage2`, `stage1_profile="v13"`, `stage2_contract="v13"`,
`arch_order=list(ARCHS)`, `live_platt=True`, `platt_live`,
`platt_prior_shift="causal_1996_to_val_lo"`,
`hyst_open=float(OPEN)`, `hyst_close=float(CLOSE)`,
`seq_tau_h=float(STAGE2_PREFIX_H)`, `variant="v13"`, `spec`, `sc_model=None`,
`use_distill=False`, `calibrate_distill=False`, `platt_distill={}`,
`protocol_lock_sha256`, `code_sha256` y `trained_through=DECISION_END`.

`run_holdout_eval(ckpt_path, out_path, *, ckpt_dir=None, ...)` (CLI
`eval-holdout --ckpt checkpoints/v13/layer1_live_meta_v13.joblib --out
results/v13_holdout_eval.json [--ckpt-dir checkpoints/v13]`) es un único
disparo atómico sobre `[2017-01-01, 2020-01-01)`. Antes de calcular, si
`out_path` ya existe lanza `ProvenanceError("holdout already read ...")`. Carga
el payload y exige `stage1_profile == "v13"`, `stage2_contract == "v13"`,
`arch_order == ARCHS`, `live_platt is True` y las 5 claves de `platt_live`.
Nunca lee `X[hold_b:]` (se pasa la vista `X[:hold_b]`), nunca lee eventos
`>= 2020-01-01` (`read_events(..., before=HOLDOUT_END)`) y nunca escribe
cachés `prob_v13_*` de holdout. Con `model_loader=None` importa `torch` de
forma local, carga `ckpt_dir/icme_{fold_tag(arch, 2017)}.pt` y valida `arch`,
`features`, `mt_names` y `out_heads == 5`; los tests pueden pasar
`model_loader(arch, path, n_features) -> (model, mt_names)`. Calibra solo la
cabeza 0 con `apply_platt(..., ck["platt_live"][arch])`, fusiona con
`nanmean`, sustituye NaN por 0 y decodifica con `candidate_runs` usando
`hyst_open`/`hyst_close` del payload. `tr_hold` se desplaza a índices locales
respecto a `hold_a`. Si no hay runs, `pred_runs = []` y no se llama a
`predict_proba`; si hay, antepone `lead = min(288, hold_a)` columnas NaN a
`P_cal`, desplaza los runs `+lead`, carga física con `allow_holdout=True` y
`[hold_a - lead, hold_b)`, construye la matriz Stage-2 con
`prefix_h=seq_tau_h` y `open_thr=hyst_open`, exige
`set(ck["features"]) <= set(F.columns)` (fail-closed si falta una columna),
reordena a `ck["features"]`, aplica `calibration` y filtra `>= threshold`.
Puntúa con `criterion="overlap"` y `fa_per_day`; el desglose por año `2017`,
`2018`, `2019` usa índices locales `(ly0, ly1) = (y0 - hold_a, y1 - hold_a)`,
filtra `pred_runs` por punto medio `ly0 <= (s + e) / 2 < ly1` y recorta
`tr_hold` a `[ly0, ly1)`. La escritura es atómica de verdad: serializa con
`json.dumps(..., allow_nan=False).encode("utf-8")` en un temporal en
`out_path.parent` con `os.fsync`, publica con `os.link(tmp_path, out_path)`
(si `FileExistsError`, `ProvenanceError`) y borra el temporal siempre en
`finally`; un fallo a mitad no deja `out_path` de 0 bytes ni truncado ni
archivo candado.
