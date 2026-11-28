# Clasificación de aves de humedal con YOLO11

Se entrenaron dos modelos de **clasificación de imágenes** (YOLO11s-cls y YOLO11m-cls) que reconocen cuatro especies de aves de humedal del Gran Concepción. Luego, ambos modelos se probaron con las mismas imágenes y el mismo video nuevos, que no forman parte del dataset, para evaluar qué tan bien funcionan en condiciones difíciles.

| Especie | Nombre científico |
|---|---|
| Cuervo de pantano | *Plegadis chihi* |
| Huairavillo | *Ixobrychus involucris* |
| Runrún | *Hymenops perspicillatus* |
| Trabajador | *Phleocryptes melanops* |

![Ejemplo de inferencia](resultados/ejemplo_inferencia.jpg)

*Ejemplo de inferencia con el modelo YOLO11s-cls. Arriba de cada imagen aparece la especie predicha y su confianza; abajo a la izquierda, las tres especies más probables con barras de confianza (verde ≥ 0,80, amarillo entre 0,50 y 0,80, rojo < 0,50). El borde es verde cuando la predicción es correcta y rojo cuando es incorrecta.*

## Contenido

1. **Dataset (Avance 2):** imágenes de iNaturalist con licencia Creative Commons, 140 por especie en entrenamiento, aumentadas en Roboflow (volteo horizontal y rotación de ±10°).
2. **Entrenamiento (Avance 3):** se entrenaron YOLO11s-cls y YOLO11m-cls a 960 px, con los mismos hiperparámetros. En el set de prueba, YOLO11s-cls obtuvo una exactitud (*accuracy*) de 0,962 y YOLO11m-cls de 0,938.
3. **Inferencia (Avance 4):** ambos modelos se usan con las mismas imágenes y el mismo video nuevos. El dibujo de los resultados se hace **solo con OpenCV**.

## Pipeline de inferencia

1. Cargar el modelo entrenado (`modelo/yolo11s/best.pt` o `modelo/yolo11m/best.pt`) con Ultralytics.
2. Leer la imagen (o cada cuadro del video) con OpenCV.
3. Rellenar la imagen con bordes grises hasta dejarla cuadrada, igual que en el entrenamiento, para que YOLO no recorte al ave.
4. Predecir la probabilidad de cada especie.
5. Dibujar con OpenCV la especie predicha, su confianza, las tres especies más probables y, si se conoce, la especie real.

## Estructura del repositorio

```
├── Avance3y4_YOLO_aves_S.ipynb   # notebook del modelo S: entrenamiento (secciones 1-10) e inferencia (sección 11)
├── Avance3y4_YOLO_aves_M.ipynb   # notebook del modelo M
├── modelo/yolo11s/best.pt        # pesos del modelo YOLO11s-cls
├── modelo/yolo11m/best.pt        # pesos del modelo YOLO11m-cls
├── pruebas/                      # imágenes y video nuevos + creditos_pruebas.csv
├── resultados/                   # resultados del modelo S: imágenes y video con la predicción dibujada + tabla
├── resultados_M/                 # resultados del modelo M
├── creditos_dataset/             # autores y licencias de las imágenes del dataset
└── requirements.txt
```

## Librerías necesarias

- Python 3.10 o superior
- [Ultralytics](https://docs.ultralytics.com/) (YOLO11) ≥ 8.3, que instala PyTorch
- OpenCV (`opencv-python`)
- NumPy
- pandas

Instalación local:

```bash
pip install -r requirements.txt
```

El entrenamiento usa además `roboflow`, `scikit-learn` y `matplotlib`.

## Cómo ejecutar la inferencia

El notebook se ejecutó en **Google Colab**. La sección 11 es independiente: no necesita el dataset ni volver a entrenar.

1. Abrir `Avance3y4_YOLO_aves_S.ipynb` (o `_M`) en Colab.
2. Ir directo a la **sección 11**.
3. En la celda 11.1, indicar la ruta de `best.pt` (variable `PESOS`) y subir un zip con la carpeta `pruebas/`.
4. Ejecutar las celdas siguientes en orden.

## Resultados con imágenes nuevas

Las imágenes de prueba se obtuvieron de **Wikimedia Commons**, una fuente distinta a la del dataset (iNaturalist), y se eligieron casos difíciles: aves en vuelo, camufladas, pequeñas entre juncos, en blanco y negro, junto a otras especies, hembras y una foto de baja resolución.

### Modelo YOLO11s-cls

**Aciertos: 21 de 22 imágenes (95%).** El detalle de cada imagen está en `resultados/tabla_predicciones.csv`.

**Video** (`pruebas/video_cuervo.webm`, cuervo de pantano): de 930 cuadros, el 99,1 % se predijo como cuervo de pantano y el 0,9 % como runrún, con una confianza promedio de 0,965. El video con la predicción dibujada está en `resultados/video_cuervo_pred.mp4`.

<p align="center"><img src="resultados/video_cuadros_muestra.jpg" width="420" alt="Cuadros del video con la predicción"></p>

*Cuadros del video con la predicción dibujada, uno cada 5 segundos. Cuando el ave está lejos (segundo cuadro), la confianza baja a 0,62 y la barra de runrún sube a 0,38; cuando el ave está cerca, la confianza llega a 0,99-1,00.*

### Comparación con el modelo YOLO11m-cls

Ambos modelos se probaron con las mismas 22 imágenes y el mismo video. Los resultados del modelo M están en `resultados_M/`.

| | YOLO11s-cls | YOLO11m-cls |
|---|---|---|
| Aciertos en imágenes nuevas | 21 de 22 (95 %) | 17 de 22 (77 %) |
| Confianza promedio en aciertos | 0,97 | 1,00 |
| Confianza promedio en errores | 0,99 | 0,82 |
| Video: cuadros predichos como cuervo de pantano | 99,1 % | 97,6 % |
| Video: confianza promedio | 0,965 | 0,893 |

El modelo M falló en 5 imágenes: 3 de los 5 trabajadores (dos predichos como runrún y uno como huairavillo) y 2 huairavillos (el camuflado pescando, predicho como trabajador, y la foto de baja resolución, predicha como runrún). La foto del trabajador muy pequeño entre juncos fue un error para ambos modelos. Aunque M es un modelo más grande, tuvo peores resultados con imágenes nuevas, igual que en el set de prueba del Avance 3 (0,938 frente a 0,962 de S). Una posible explicación es que, con un dataset pequeño, un modelo más grande se ajusta más a las imágenes de entrenamiento y generaliza peor. En cambio, los errores de M tuvieron una confianza más baja (0,82) que el error de S (0,99).

### Principales observaciones (modelo YOLO11s-cls)

- El modelo reconoce al cuervo de pantano incluso en blanco y negro y en vuelo, por lo que no depende solo del color, sino también de la forma del ave.
- El único error fue un trabajador muy pequeño entre juncos, que el modelo predijo como runrún con 0,99 de confianza: una confianza alta no garantiza una predicción correcta.
- Los casos con menor confianza son aves pequeñas, tapadas por juncos o con baja resolución.
- En el video, cuando el ave está lejos, la confianza baja hasta cerca de 0,5.
- Por ser un modelo de clasificación, entrega una sola especie para toda la imagen, no indica dónde está el ave y siempre elige una de las cuatro especies.

El análisis completo está en la sección 11.6 del notebook.

## Créditos de las imágenes

**Dataset:** imágenes de [iNaturalist](https://www.inaturalist.org/) con licencias Creative Commons. El autor y la licencia de cada imagen están en `creditos_dataset/`.

**Imágenes y video de prueba:** obtenidos de [Wikimedia Commons](https://commons.wikimedia.org/).

| Archivo | Autor | Licencia | Fuente |
|---|---|---|---|
| `cuervo_bandada_vuelo.jpg` | USFWS Pacific Southwest Region | Public domain | [enlace](https://commons.wikimedia.org/wiki/File:White-faced_ibis_flock_(52672516737).jpg) |
| `cuervo_blanco_negro.jpg` | USFWS Mountain Prairie | Public domain | [enlace](https://commons.wikimedia.org/wiki/File:Bust_a_Move_(30496030180).jpg) |
| `cuervo_con_patos_tagua.jpg` | USFWS Mountain Prairie | Public domain | [enlace](https://commons.wikimedia.org/wiki/File:White-faced_Ibis_Mallard_and_an_American_Coot_all_share_a_Marsh_(52427486243).jpg) |
| `huairavillo_camuflado_chile.jpg` | Gabriel Barrera Maffioletti | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Huairavillo_II,_Humedal_San_Andr%C3%A9s_29dic15.jpg) |
| `huairavillo_camuflado_pescando.jpg` | ADRIWEAR | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Mirasol_Comun_(Ixobrychus_involucris)_Pescando_camuflado.jpg) |
| `huairavillo_control.jpg` | https://www.flickr.com/photos/viviremco | CC BY 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Ixobrychus_involucris.jpg) |
| `runrun_hembra.jpg` | Cláudio Dias Timm from Rio Grande do Sul | CC BY-SA 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Female_spectacled_tyrant.jpg) |
| `runrun_pareja.jpg` | Lip Kee from Singapore, Republic of Singapore | CC BY-SA 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:060408_spectacled_tryant_pair_IR_-_Flickr_-_Lip_Kee.jpg) |
| `trabajador_control.jpg` | dfaulder | CC BY 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Wren-like_Rush-Bird.jpg) |
| `video_cuervo.webm` | Bureau of Land Management Oregon and Washington | CC BY 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:White-faced_ibis_hunts_for_insects.webm) |
| `runrun_macho_laguna.jpg` | Charles J. Sharp | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Spectacled_tyrant_(Hymenops_perspicillatus_perspicillatus)_male_Laguna_Nimez.jpg) |
| `runrun_hembra_laguna.jpg` | René Mayorga from Accra, Ghana | CC BY-SA 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Hymenops_perspicillatus_-Laguna_Nimez_Reserve,_El_Calafate,_Santa_Cruz,_Argentina_-female-8.jpg) |
| `runrun_ojos.jpg` | Matiasloda | CC BY-SA 3.0 | [enlace](https://commons.wikimedia.org/wiki/File:Ojos_raros.jpg) |
| `runrun_lagoa.jpg` | Nortondefeis | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Viuvinha-de-%C3%B3culos_no_Parque_Nacional_da_Lagoa_do_Peixe.jpg) |
| `runrun_hembra_sherony.jpg` | Dominic Sherony | CC BY-SA 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Spectacled_Tyrant_(Hymenops_perspicillatus)_(15934803886).jpg) |
| `trabajador_peru.jpg` | Jonathan Chancasana | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Junquero_(Phleocryptes_melanops)_en_el_distrito_de_Matahuasi.jpg) |
| `trabajador_peru_2.jpg` | Erick Barzola Ricci | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Phleocryptes_melanops_cerca_del_n%C3%ADspero_patrimonial_de_Matahuasi.jpg) |
| `trabajador_uruguay.jpg` | Hector Bottai | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Phleocryptes_melanops_-_Wren-like_rushbird;_Montevideo,_Uruguay.jpg) |
| `trabajador_sherony.jpg` | Dominic Sherony | CC BY-SA 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Wren-like_Rushbird_(Phleocryptes_melanops)_(15623048784).jpg) |
| `huairavillo_esperando.jpg` | ADRIWEAR | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Mirasol_Comun_esperando_cazar_un_pez.jpg) |
| `huairavillo_brasil.jpg` | Michael Hurben | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Stripe-backed_Bittern,_Sao_Paulo,_Brazil.jpg) |
| `huairavillo_uruguay_2.jpg` | https://www.flickr.com/photos/viviremco | CC BY 2.0 | [enlace](https://commons.wikimedia.org/wiki/File:Ixobrychus_involucris_2.jpg) |
| `huairavillo_socoi.png` | Welington.matias | CC BY-SA 4.0 | [enlace](https://commons.wikimedia.org/wiki/File:Soco%C3%AD_-_Ixobrychus_involucris.png) |

## Autoras

- Catalina Muñoz: modelo YOLO11s-cls
- Javiera Carrasco: modelo YOLO11m-cls
