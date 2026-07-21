# Informe de avance — Verificación de fotos recicladas (TOA)

**Proyecto:** Verifica Fotos  
**Fecha:** 20 de julio de 2026  
**Destinatario:** Cliente / dirección de operación  
**Elaborado a partir de pruebas con fotos reales de campo**

---

## 1. ¿Qué problema estamos resolviendo?

En auditorías de terreno se ha detectado que, en algunos cierres de trabajo, las fotos cargadas al sistema **no corresponden a la instalación real** (por ejemplo, se reutiliza una foto anterior o se fotografía la pantalla de otra foto).

El objetivo de esta herramienta es **ayudar a detectar automáticamente esas fotos recicladas** antes de validar un cierre, reduciendo riesgo operativo y de cumplimiento.

---

## 2. ¿Qué hicimos en esta etapa?

1. Armamos un prototipo local (en computador, sin depender de la nube).  
2. Probamos con un conjunto real de fotos de campo (mezcla de fotos del sistema y recapturas tomadas con celular).  
3. Comparamos distintos métodos de detección.  
4. Validamos los resultados **revisando a ojo** cada coincidencia encontrada.

---

## 3. Resultado principal de las pruebas

### Prueba tipo “operación real”
Se colocaron **39 fotos juntas** en una sola carpeta (sin indicar cuáles eran originales y cuáles recicladas). El sistema debió encontrar por sí solo las que corresponden a la misma escena.

| Indicador | Resultado |
|-----------|-----------|
| Fotos analizadas | 39 |
| Parejas detectadas como misma escena | 34 |
| Grupos de fotos del mismo lugar | 11 |
| Coincidencias revisadas por el equipo | **Todas correctas** |
| Casos conocidos de recaptura recuperados | **11 de 11 (100%)** |

**Conclusión de esta prueba:** el enfoque actual **sí logra identificar** las fotos recicladas / del mismo lugar en un lote mezclado, con un nivel de acierto validado en este set de prueba.

---

## 4. Qué significa esto en lenguaje simple

- Si dos fotos muestran **el mismo poste, mufa o instalación** (aunque una sea más oscura, recortada o tomada de una pantalla), el sistema las **agrupa**.  
- Si una foto es **única** (lugar distinto), queda **sin pareja**.  
- En la prueba, las 11 recapturas que ya conocíamos se vincularon correctamente a su foto original.

---

## 5. Limitaciones (importante ser transparentes)

- Las pruebas se hicieron con un **volumen acotado** (~40 fotos). Hay que repetir con más lotes (ya se preparó una carpeta `BD2` para el siguiente set).  
- El tiempo de análisis crece si el archivo es muy grande; para bases pequeñas/medianas el rendimiento actual es aceptable.  
- Aún **no** está integrada la interfaz final ni el empaquetado para instalación masiva en terreno; hoy es un prototipo técnico validado.  
- No reemplaza la inspección física: es una **ayuda de control** sobre las evidencias fotográficas.

---

## 6. Comparación breve de enfoques probados

| Enfoque | ¿Sirvió en este set? | Comentario para el cliente |
|---------|----------------------|----------------------------|
| Comparación “inteligente” por similitud general de imagen (CLIP) | No de forma confiable | Confunde postes/mufas distintos |
| Ajuste de umbrales / “enderezar” foto de pantalla | No | Las recapturas no muestran marco de pantalla usable |
| Comparación por puntos característicos de la imagen (ORB) | **Sí** | Detectó las coincidencias validadas |

---

## 7. Próximos pasos propuestos

1. **Nueva prueba** con un segundo grupo de fotos (`BD2`).  
2. Si se confirma el mismo nivel de acierto: **integrar** la detección al flujo de uso (pantalla simple + reporte de coincidencias).  
3. Definir con el cliente:  
   - qué hacer cuando hay alerta (bloquear cierre / revisión manual / solo aviso),  
   - tamaño típico del archivo fotográfico a analizar.  
4. Planear despliegue en los equipos de supervisión / calidad.

---

## 8. Mensaje clave

> En el set de prueba real validado, la herramienta **detectó correctamente las fotos recicladas** cuando se mezclaron con el resto del archivo, sin necesidad de etiquetar de antemano qué era original y qué era recaptura.  
> El siguiente hito es **repetir la prueba con más fotos** y luego pasar a una versión usable en operación.

---

*Documento de avance para cliente — sin detalle de implementación. Para el detalle técnico ver `INFORME_TECNICO_HANDOFF.md`.*
