"""Verifica e rimuove crops con lettere non valide nelle targhe italiane"""
from pathlib import Path
from modules.utils import extract_label_from_filename

CROPS_DIR = Path(r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crops_extracted")

print('=' * 70)
print('ANALISI CROPS CON LETTERE NON VALIDE (I, O, Q, U)')
print('=' * 70)

# Pattern per rilevare lettere non valide
invalid_letters = set('IOQU')

all_crops = list(CROPS_DIR.glob("*.jpg"))
print(f'\n📊 Totale crops: {len(all_crops)}')

# Trova crops con lettere non valide
invalid_crops = []
valid_crops = []

for crop_path in all_crops:
    label = extract_label_from_filename(crop_path.name)
    
    if label is None:
        # Crop non valido (contiene I, O, Q, U)
        # Controlla direttamente il nome file
        stem = crop_path.stem
        # Rimuovi suffisso _synXXX se presente
        base_name = stem.split('_syn')[0] if '_syn' in stem else stem
        
        # Controlla se contiene lettere non valide
        if any(c in invalid_letters for c in base_name.upper()):
            invalid_crops.append(crop_path)
        else:
            # Altro motivo di invalidità
            print(f'⚠️  Crop con altro errore: {crop_path.name}')
    else:
        valid_crops.append(crop_path)

print(f'\n✅ Crops validi: {len(valid_crops)}')
print(f'❌ Crops con lettere I,O,Q,U: {len(invalid_crops)}')

if invalid_crops:
    print(f'\n📋 Primi 20 esempi di crops non validi:')
    for crop in invalid_crops[:20]:
        print(f'  - {crop.name}')
    
    print(f'\n🗑️  RIMOZIONE crops non validi...')
    removed_count = 0
    for crop in invalid_crops:
        try:
            crop.unlink()
            removed_count += 1
        except Exception as e:
            print(f'❌ Errore rimozione {crop.name}: {e}')
    
    print(f'✅ Rimossi {removed_count} crops non validi')
    print(f'📊 Crops rimanenti: {len(valid_crops)}')
else:
    print('\n✅ Tutti i crops sono validi!')

print('\n' + '=' * 70)
