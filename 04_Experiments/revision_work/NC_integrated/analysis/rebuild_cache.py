"""Optional raw LoCoMo preprocessing for a clean archive with locally installed weights."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from exp4_hetero_agent_audit.config import CACHE_DIR,install_offline_network_guard
from exp4_hetero_agent_audit.entity_extractor import extract_entities_for_signals,load_spacy_nlp
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder,encode_and_cache_unique_texts

def main():
    install_offline_network_guard()
    signals=load_locomo10_verified().signals
    nlp=load_spacy_nlp()
    texts=set()
    for mode in ('primary','text_only'):
        data,_=extract_entities_for_signals(signals,mode=mode,cache_path=CACHE_DIR/f'ner_{mode}.json',nlp=nlp)
        for sig in signals:
            mentions=data['conversations'][sig.sample_id]
            texts.update(u.text_for_mode(mode) for u in sig.utterances)
            texts.update(q.question_text for q in sig.questions)
            for batch in mentions['utterance_mentions']+list(mentions['question_mentions'].values()):
                texts.update(batch)
    encode_and_cache_unique_texts(sorted(texts),CACHE_DIR/'minilm_exp4_embeddings.npz',encoder=FrozenMiniLMEncoder())
if __name__=='__main__':
    main()
