"""Step 12: collect all results into reports/results_summary.json and the website's web/assets/models/results.json.
Also computes the static accuracy when the two 'sign twins' (Tuey ط / Daal ڈ, same hand shape in UAlpha40)
count as one sign, and the per-frame cost of the browser typing engine."""
import json, os, subprocess, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(ROOT, 'reports'); P = os.path.join(ROOT, 'data', 'processed')
J = lambda f: json.load(open(os.path.join(REP, f), encoding='utf-8'))


def main():
    st, im, dy, sd, bt, btv = (J('static_landmarks_test.json'), J('static_images_test.json'), J('dynamic_test.json'),
                               J('space_delete.json'), J('backtest_words.json'), J('backtest_words_val.json'))
    tp = np.load(os.path.join(P, 'static_landmarks_test_probs.npz'), allow_pickle=True)
    au = pd.read_csv(os.path.join(P, 'label_audit.csv')).set_index('rel_path')
    classes = list(tp['classes']); y = au.loc[tp['rel_path'], 'label'].values
    prob = tp['prob'].copy(); it, idd = classes.index('Tuey'), classes.index('Daal')
    pred = np.array(classes)[prob.argmax(1)]
    tw = lambda a: np.where(np.isin(a, ['Tuey', 'Daal']), 'Tuey/Daal', a)
    twin_acc = float((tw(pred) == tw(y)).mean())
    cons = pd.read_csv(os.path.join(P, 'class_consistency.csv'), index_col=0).iloc[:, 0]
    sel = pd.read_csv(os.path.join(REP, 'static_landmarks_model_selection.csv'))
    e2e = json.load(open(os.path.join(REP, 'browser_e2e.json'), encoding='utf-8')) if os.path.exists(os.path.join(REP, 'browser_e2e.json')) else None
    summary = {
        'static_landmarks': st, 'static_twins_merged_test_acc': round(twin_acc, 4), 'static_images': im, 'dynamic': dy,
        'space_delete': sd, 'backtest_test_people': bt, 'backtest_val_people': btv, 'browser_e2e': e2e,
        'label_audit_least_consistent': cons.head(8).round(3).to_dict(),
        'static_model_selection_top5': sel.sort_values('val_macro_f1', ascending=False).head(5).round(4).to_dict('records'),
    }
    json.dump(summary, open(os.path.join(REP, 'results_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
    pct = lambda v: f'{100 * v:.1f}%'
    web = {
        'headline': {'static_letter': pct(st['test_accuracy'])},
        'cards': [
            {'value': pct(st['test_accuracy']), 'title': 'Still letters (36)',
             'detail': f"{st['test_photos']} original photos of {st['test_people']} new signers; {pct(twin_acc)} if the look-alike pair ط/ڈ counts as one sign."},
            {'value': pct(dy['test_real_videos_acc']), 'title': 'Moving letters (آ ج ڑ ہ)',
             'detail': f"{dy['test_real_videos']} videos of new signers; every non-letter test movement was rejected."},
            {'value': pct(bt['lexicon_words_correction_on']['word_accuracy']), 'title': 'Whole words typed right',
             'detail': f"{bt['lexicon_words_correction_on']['words']} dictionary words spelled with new signers' hands in a simulated camera stream; "
                       f"names: {pct(bt['names_correction_on']['word_accuracy'])}."},
        ],
        'note': ('Space (open palm) and delete (thumbs down) were never triggered by a letter in testing. The live webcam check so far is one team '
                 'member, not a fluent signer: ' + pct(st.get('live_frame_acc', 0)) + ' of frames correct.'),
    }
    json.dump(web, open(os.path.join(ROOT, 'web', 'assets', 'models', 'results.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({'static_test': st['test_accuracy'], 'twins_merged': round(twin_acc, 4), 'images': im['test_accuracy'],
                      'fusion': im['test_acc_fusion_chosen_same_images'], 'dynamic': dy['test_real_videos_acc'],
                      'words_lex_on': bt['lexicon_words_correction_on']['word_accuracy'], 'names': bt['names_correction_on']['word_accuracy'],
                      'e2e': e2e and e2e.get('summary')}, indent=1))


if __name__ == '__main__':
    main()
