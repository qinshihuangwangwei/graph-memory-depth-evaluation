"""Select only the historical tests that do not require withheld text or embedding files."""
from pathlib import Path
import subprocess,sys
excluded = {
 'test_exp3_extensions': [
    'test_minilm_cached_embeddings_integrity',
    'test_locomo_loader_zero_future_vocab_leakage',
    'test_locomo_ooc_tfidf_is_strictly_out_of_conversation',
    'test_locomo_audit_determinism_and_strict_caliper'],
 'test_exp3_g38_and_mc_signflip': [
    'test_gutenberg_extended_manifest_dedup_and_sha256',
    'test_minilm_g38_cache_integrity',
    'test_exp3_g38_summary_protocol_and_findings']}
args=[]
for file,tests in excluded.items():
    for test in tests:
        name=f'tests/{file}.py::{test}'
        print('Requires external files:',name,flush=True)
        args.append('--deselect='+name)
subprocess.run([sys.executable,'-m','pytest','-q','--tb=short',*args],cwd=Path(__file__).resolve().parent/'code',check=True)
