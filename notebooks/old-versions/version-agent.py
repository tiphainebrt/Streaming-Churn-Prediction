"""
Churn prediction - final pipeline (self-contained).
Framing: stacked "snapshots" of train users every 2 days (cutoffs 2018-10-11 .. 2018-11-10).
For each cutoff c: features from events with ts < c (users already cancelled before c are dropped),
label y = Cancellation Confirmation in [c, c+10 days).  Test = snapshot of test users at 2018-11-20.
Model: 0.8 * HistGradientBoosting (shallow) + 0.2 * logistic regression (log1p + standardisation).
Validation: 5 folds grouped by user (hash of userId), scored on held-out users at cutoff 11-05 (y over 15 days,
comparable to the notebook baseline) and at cutoff 11-10 (y over 10 days); plus a temporal check
(train on cutoffs <= 10-31, i.e. labels ending <= 11-10, evaluate on cutoff 11-10).
"""
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')

DATA = '/Users/noe/.cache/kagglehub/competitions/churn-prediction-26-27/'
OUT = os.path.dirname(os.path.abspath(__file__))
DAY = 86400000
T0 = pd.Timestamp('2018-10-01').value // 10**6
GUEST = 1261737                      # logged-out bucket in test (Login/Register pages)
# pages that can be followed by Cancel
TRIG = ['Downgrade', 'Settings', 'Roll Advert', 'Thumbs Down']
PAGES = ['NextSong', 'Thumbs Up', 'Thumbs Down', 'Roll Advert', 'Add to Playlist', 'Add Friend', 'Downgrade',
         'Submit Downgrade', 'Upgrade', 'Submit Upgrade', 'Error', 'Help', 'Settings', 'Save Settings', 'Home',
         'About', 'Logout']
HORIZON = 10
CUTOFFS = pd.date_range('2018-10-11', '2018-11-10',
                        freq='2D').strftime('%Y-%m-%d').tolist()
HGB_PARAMS = dict(learning_rate=0.02, max_iter=800, max_depth=3, min_samples_leaf=200,
                  max_features=0.5, l2_regularization=1.0, random_state=0)
W_HGB = 0.8


def ms(d): return pd.Timestamp(d).value // 10**6


def load(name):
    df = pd.read_parquet(DATA + name + '.parquet',
                         columns=['userId', 'ts', 'page', 'level', 'sessionId', 'gender', 'registration', 'length'])
    df['userId'] = df.userId.astype('int64')
    df['page'] = df.page.astype(str)
    df['level'] = (df.level == 'paid').astype('int8')
    df['gender'] = (df.gender == 'M').astype('int8')
    df = df[(df.userId != GUEST) & ~df.page.isin(
        ['Login', 'Register', 'Submit Registration'])]
    return df.sort_values(['userId', 'ts'], kind='stable').reset_index(drop=True)


def trigger_probs(ev):
    """P(next event of the same user is 'Cancel' | page, level), estimated on the given (past) events."""
    p = ev.page.values
    u = ev.userId.values
    nxt = np.concatenate([p[1:], ['END']])
    same = np.concatenate([u[1:] == u[:-1], [False]])
    d = pd.DataFrame({'page': p, 'level': ev.level.values,
                     'c': (nxt == 'Cancel') & same})
    g = d[d.page.isin(TRIG)].groupby(['page', 'level']).c.agg(['sum', 'count'])
    return (g['sum'] / g['count']).to_dict()


def build(ev, cutoff, probs):
    co = ms(cutoff)
    e = ev[ev.ts < co]
    gone = e.loc[e.page == 'Cancellation Confirmation', 'userId'].unique()
    e = e[~e.userId.isin(gone)].copy()
    e['age'] = (co - e.ts.values) / DAY
    hz = np.zeros(len(e))
    for (pg, lv), pr in probs.items():
        hz[(e.page.values == pg) & (e.level.values == lv)] = pr
    e['hz'] = hz
    g = e.groupby('userId', sort=True)
    F = pd.DataFrame(index=g.size().index)
    first = g.ts.min()
    last = g.ts.max()
    F['obs_days'] = np.maximum((co - np.maximum(first, T0)) / DAY, 0.5)
    F['tenure'] = (co - g['registration'].first().astype('int64') // 10**3) / DAY
    F['days_since_last'] = (co - last) / DAY
    F['gender'] = g['gender'].first()
    F['paid_now'] = g['level'].last()
    F['frac_paid'] = g['level'].mean()
    F['n_ev'] = g.size()
    F['n_sess'] = g.sessionId.nunique()
    F['act_days'] = e.assign(d=np.floor(e.age)).groupby('userId').d.nunique()
    F['ev_pd'] = F.n_ev / F.obs_days
    F['sess_pd'] = F.n_sess / F.obs_days
    F['actd_frac'] = F.act_days / np.ceil(F.obs_days)
    F['ev_per_sess'] = F.n_ev / F.n_sess
    pc = pd.crosstab(e.userId, e.page).reindex(columns=PAGES, fill_value=0)
    for c in PAGES:
        F['pd_' + c] = pc[c] / F.obs_days
        F['r_' + c] = pc[c] / F.n_ev
    F['hz_sum'] = g['hz'].sum()
    F['hz_pd'] = F.hz_sum / F.obs_days
    for lv, nm in [(1, 'paid'), (0, 'free')]:
        F[f'ev_pd_{nm}'] = e[e.level == lv].groupby(
            'userId').size().reindex(F.index, fill_value=0) / F.obs_days
    for w in (1, 3, 7, 14):
        ew = e[e.age < w]
        gw = ew.groupby('userId')
        ow = np.minimum(F.obs_days, w)
        F[f'ev_pd_{w}d'] = gw.size().reindex(F.index, fill_value=0) / ow
        F[f'hz_pd_{w}d'] = gw['hz'].sum().reindex(F.index, fill_value=0) / ow
        F[f'sess_pd_{w}d'] = gw.sessionId.nunique().reindex(F.index, fill_value=0) / ow
    for pg in TRIG:
        lt = e[e.page == pg].groupby('userId').ts.max()
        F['since_' + pg] = ((co - lt) / DAY).reindex(F.index).fillna(99)
    F['n_upg'] = pc['Submit Upgrade']
    F['n_dng'] = pc['Submit Downgrade']
    lc = e[e.page.isin(['Submit Upgrade', 'Submit Downgrade'])
           ].groupby('userId').ts.max()
    F['since_lvlchg'] = ((co - lc) / DAY).reindex(F.index).fillna(99)
    s = e.groupby(['userId', 'sessionId']).ts.agg(
        ['min', 'max']).reset_index().sort_values(['userId', 'min'])
    s['dur'] = (s['max'] - s['min']) / 3.6e6
    F['sess_dur_mean'] = s.groupby('userId').dur.mean()
    s['gap'] = s.groupby('userId')['min'].diff() / DAY
    F['gap_mean'] = s.groupby('userId').gap.mean().fillna(F.obs_days)
    F['gap_last'] = s.groupby('userId').gap.last().fillna(F.obs_days)
    F['songlen_mean'] = e[e.page == 'NextSong'].groupby(
        'userId').length.mean().reindex(F.index)
    # user "propensities" (smoothed ratios) and level-specific trigger rates
    pl = pd.crosstab(e.userId, [e.page, e.level])
    def gpl(pg, lv): return (pl[(pg, lv)].reindex(F.index, fill_value=0) if (pg, lv) in pl.columns
                             else pd.Series(0, index=F.index))
    npaid = (e.level == 1).groupby(e.userId).sum().reindex(F.index)
    nfree = F.n_ev - npaid
    F['n_paid'] = npaid
    F['n_free'] = nfree
    songs = pc['NextSong']
    a = 50.0
    F['td_ratio'] = (pc['Thumbs Down'] + 1) / (pc['Thumbs Down'] + pc['Thumbs Up'] + 5)
    F['td_per_song_s'] = (pc['Thumbs Down'] + a * 0.0115) / (songs + a)
    F['tu_per_song_s'] = (pc['Thumbs Up'] + a * 0.055) / (songs + a)
    F['dg_per_paid_s'] = (gpl('Downgrade', 1) + a * 0.0085) / (npaid + a)
    F['ad_per_free_s'] = (gpl('Roll Advert', 0) + a * 0.07) / (nfree + a)
    F['set_per_ev_s'] = (pc['Settings'] + a * 0.006) / (F.n_ev + a)
    F['err_per_ev'] = (pc['Error'] + pc['Help']) / F.n_ev
    F['pl_per_song'] = pc['Add to Playlist'] / (songs + 1)
    F['fr_per_song'] = pc['Add Friend'] / (songs + 1)
    for pg in TRIG:
        for lv in (0, 1):
            F[f'pd_{pg}_{lv}'] = gpl(pg, lv) / F.obs_days
    hzl = e.groupby(['userId', 'level'])['hz'].sum().unstack(
        fill_value=0).reindex(F.index, fill_value=0)
    share = np.where(F.paid_now == 1, npaid, nfree) / F.n_ev
    cur = np.where(F.paid_now == 1, hzl.get(1, 0), hzl.get(0, 0))
    F['hz_pd_curlvl'] = cur / (F.obs_days * np.maximum(share, 0.05))
    F['hz_x_td'] = F.hz_pd * F.td_per_song_s * 100
    return F.astype('float64')


def transform(X, ref):
    """log1p on non-negative heavy-tailed columns (decided on the training table ref), median imputation."""
    X = X.copy()
    for c in X.columns:
        if ref[c].min() >= 0 and ref[c].max() > 1.5:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


class Blend:
    def fit(self, X, y):
        self.cols = list(X.columns)
        self.ref = X
        Xt = transform(X, X)
        self.med = Xt.median()
        self.hgb = HistGradientBoostingClassifier(**HGB_PARAMS).fit(Xt, y)
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.03, max_iter=3000)).fit(Xt.fillna(self.med), y)
        self.ref_minmax = {c: (X[c].min(), X[c].max()) for c in X.columns}
        return self

    def predict(self, X):
        Xt = X[self.cols].copy()
        for c in Xt.columns:
            mn, mx = self.ref_minmax[c]
            if mn >= 0 and mx > 1.5:
                Xt[c] = np.log1p(Xt[c].clip(lower=0))
        return (W_HGB * self.hgb.predict_proba(Xt)[:, 1]
                + (1 - W_HGB) * self.lr.predict_proba(Xt.fillna(self.med))[:, 1])


def fold_of(u): return (u * 2654435761 % 2**32) % 5


def main():
    print('loading...', flush=True)
    tr = load('train')
    te = load('test')
    ctime = tr[tr.page == 'Cancellation Confirmation'].groupby('userId').ts.min()
    tabs = []
    for c in sorted(set(CUTOFFS) | {'2018-11-05'}):
        F = build(tr, c, trigger_probs(tr[tr.ts < ms(c)]))
        ct = ctime.reindex(F.index)
        co = ms(c)
        F['y'] = ((ct >= co) & (ct < co + HORIZON * DAY)).astype(int)
        F['y15'] = ((ct >= co) & (ct < co + 15 * DAY)).astype(int)
        F['cutoff'] = c
        tabs.append(F.reset_index())
        print(f'  cutoff {c}: {len(F)} users, churn rate {F.y.mean():.3f}', flush=True)
    D = pd.concat(tabs, ignore_index=True)
    FEATS = [c for c in D.columns if c not in ('userId', 'y', 'y15', 'cutoff')]
    T = D[D.cutoff.isin(CUTOFFS)].reset_index(
        drop=True)              # training snapshots
    E = D[D.cutoff.isin(['2018-11-05', '2018-11-10'])
          ].reset_index(drop=True)  # evaluation snapshots
    print(f'{len(T)} training rows, {len(FEATS)} features', flush=True)

    # grouped CV (folds by user)
    ft, fe = fold_of(T.userId.values), fold_of(E.userId.values)
    p = np.zeros(len(E))
    for k in range(5):
        m = Blend().fit(T.loc[ft != k, FEATS], T.y[ft != k])
        p[fe == k] = m.predict(E.loc[fe == k, FEATS])
    a = (E.cutoff == '2018-11-05').values
    b = ~a
    print(f'CV cutoff 11-05, y=churn within 15d : ROC-AUC {roc_auc_score(E.y15[a], p[a]):.4f}  '
          f'PR-AUC {average_precision_score(E.y15[a], p[a]):.4f}')
    print(f'CV cutoff 11-10, y=churn within 10d : ROC-AUC {roc_auc_score(E.y[b], p[b]):.4f}  '
          f'PR-AUC {average_precision_score(E.y[b], p[b]):.4f}')
    # temporal check: labels of training rows end before the evaluation cutoff
    old = T.cutoff <= '2018-10-31'
    m = Blend().fit(T.loc[old, FEATS], T.y[old])
    pt = m.predict(E.loc[b, FEATS])
    print(f'Temporal (train cutoffs<=10-31 -> eval 11-10, 10d): ROC-AUC {roc_auc_score(E.y[b], pt):.4f}  '
          f'PR-AUC {average_precision_score(E.y[b], pt):.4f}', flush=True)

    # final model on all snapshots, predict test at 11-20
    m = Blend().fit(T[FEATS], T.y)
    Fte = build(te, '2018-11-20', trigger_probs(tr))
    pte = pd.Series(m.predict(Fte[FEATS]), index=Fte.index)
    sub = pd.read_csv(DATA + 'example_submission.csv')[['id']]
    # guest bucket / unseen -> lowest score
    sub['target'] = sub.id.map(pte).fillna(pte.min()).values
    sub.to_csv(os.path.join(OUT, 'submission.csv'), index=False)
    # alternative hard-label file (only if the metric needs 0/1): top 50% flagged, test looks ~balanced
    sub.assign(target=(sub.target >= sub.target.quantile(0.6)).astype(int)).to_csv(
        os.path.join(OUT, 'submission_binary.csv'), index=False)
    print('wrote submission.csv', sub.shape, 'mean score', round(sub.target.mean(), 4))


if __name__ == '__main__':
    main()

# /Users/noe/.venvs/datascience/bin/python "/Users/noe/Desktop/7 - POLYTECHNIQUE/0 - PYTHON FOR DATA SCIENCE/streaming-churn-prediction /Streaming-Churn-Prediction/notebooks/final.py"
