from argparse import ArgumentParser
import pandas as pd

def main():
    ap=ArgumentParser(); ap.add_argument('--train',required=True); ap.add_argument('--val',required=True); ap.add_argument('--test',required=True); a=ap.parse_args(); d={k:pd.read_csv(getattr(a,k)) for k in ('train','val','test')}; ids={k:set(v.utt_id.astype(str)) for k,v in d.items()}
    assert ids['train'].isdisjoint(ids['val']); assert ids['train'].isdisjoint(ids['test']); assert ids['val'].isdisjoint(ids['test'])
    if all('speaker_id' in x.columns for x in d.values()):
        sp={k:set(v.speaker_id.astype(str)) for k,v in d.items()}; print('train/test speaker overlap:',sp['train']&sp['test']); print('val/test speaker overlap:',sp['val']&sp['test'])
    print('manifest checks passed')
if __name__=='__main__': main()
