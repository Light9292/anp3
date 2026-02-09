# Modifiche Minimali per Targhe Left

## Obiettivo
Ridurre la complessita' e tornare al flusso originale, applicando solo due modifiche mirate
per migliorare le targhe laterali sinistre.

## Modifiche Applicate
1. Shear per left semplificato:
   - Prima: 5 valori
   - Dopo: `[-0.28, -0.18, -0.10]`

2. Espansione bbox per left (recrop):
   - `pad_left=0.10`
   - `pad_right=1.00`
   - `pad_top=0.35`
   - `pad_bottom=0.40`

## Cosa e' stato rimosso
- Pipeline separata `_aggressive_left_lateral_pipeline` eliminata.
- Il flusso di inferenza e' tornato identico all'originale, con le due modifiche sopra.

## Test Consigliati
- Verificare immagini con targa left fortemente prospettica.
- Confrontare output prima/dopo su almeno 5 immagini.

## Risultato Atteso
Migliore cattura dei caratteri compressi a destra e meno varianti OCR non utili.
