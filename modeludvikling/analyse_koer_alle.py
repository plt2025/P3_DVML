import runpy
from pathlib import Path

MAPPE = Path(__file__).resolve().parent
SCRIPTS = [
    'analyse_trin0_soegemetode.py',
    'analyse_trin1_vaekst_target.py',
    'analyse_trin2_vaegt_og_klip.py',
    'analyse_trin3_prisindeks.py',
    'analyse_trin4_maengdevaekst.py',
]

for script in SCRIPTS:
    print('\n' + '=' * 70)
    print(script)
    print('=' * 70)
    runpy.run_path(str(MAPPE / script), run_name='__main__')
