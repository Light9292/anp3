"""Test della validazione targhe italiane con 22 lettere"""
from modules.utils import extract_label_from_filename, validate_italian_plate

print('=' * 70)
print('TEST VALIDAZIONE TARGHE ITALIANE')
print('Lettere valide: A,B,C,D,E,F,G,H,J,K,L,M,N,P,R,S,T,V,W,X,Y,Z (22)')
print('Lettere escluse: I, O, Q, U')
print('=' * 70)

print('\n✅ TEST TARGHE VALIDE:')
valid_plates = ['AB123CD', 'VF907MK', 'WA123FW', 'XY789ZT', 'PK456RS']
for plate in valid_plates:
    result = validate_italian_plate(plate)
    print(f'  {plate}: {result}')

print('\n❌ TEST TARGHE INVALIDE (con I, O, Q, U):')
invalid_plates = ['AI123CD', 'AB123OD', 'QB123CD', 'AB123UD', 'IO456QU']
for plate in invalid_plates:
    result = validate_italian_plate(plate)
    print(f'  {plate}: {result}')

print('\n📁 TEST ESTRAZIONE DA FILENAME:')
test_files = [
    'VF907MK_syn334.jpg',
    'AI123CD_syn001.jpg',
    'WA123FW.jpg',
    'IO456QU.jpg',
    'AB123CD.jpg'
]
for filename in test_files:
    result = extract_label_from_filename(filename)
    print(f'  {filename}: {result}')

print('\n' + '=' * 70)
