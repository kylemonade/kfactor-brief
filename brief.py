# ★ 최종본 · 규칙 MB-1.5 (2026-12-20)
# K-Factor 300 모닝 브리프 데이터 만들기
# 사용: python brief.py [출력 경로]   (기본: site/brief.json)
# Colab에서도 같은 파일을 그대로 실행할 수 있어요: !pip -q install yfinance  →  !python brief.py brief.json
# 키가 필요 없어요. 무료 공개 시세(yfinance, 15~20분 지연)만 씁니다.
import json, sys, os, math, datetime as dt
import numpy as np, pandas as pd
import yfinance as yf

OUT = sys.argv[1] if len(sys.argv) > 1 else 'site/brief.json'
HERE = os.path.dirname(os.path.abspath(__file__))
KST = dt.timezone(dt.timedelta(hours=9))
NOW = dt.datetime.now(KST)

# ---------------------------------------------------------------- 지표 목록
# kind: idx(지수·가격, % 변화) · rate(금리, bp 변화) · fx · cmd
MK = [
  # 미국
  ('spx',   '^GSPC',     'S&P500',            'us',   'idx'),
  ('ndx',   '^IXIC',     '나스닥',             'us',   'idx'),
  ('dji',   '^DJI',      '다우',               'us',   'idx'),
  ('sox',   '^SOX',      '필라델피아 반도체',     'us',   'idx'),
  ('vix',   '^VIX',      'VIX(변동성)',         'us',   'idx'),
  ('rut',   '^RUT',      '러셀2000',           'us',   'idx'),
  ('nvda',  'NVDA',      '엔비디아',            'usstk','idx'),
  ('mu',    'MU',        '마이크론',            'usstk','idx'),
  ('esf',   'ES=F',      'S&P500 선물',        'fut',  'idx'),
  ('nqf',   'NQ=F',      '나스닥100 선물',      'fut',  'idx'),
  # 유럽·아시아
  ('sx5e',  '^STOXX50E', '유로스톡스50',        'world', 'idx'),
  ('n225',  '^N225',     '니케이225',          'world', 'idx'),
  ('twii',  '^TWII',     '대만 가권',           'world', 'idx'),
  ('sse',   '000001.SS', '상하이종합',          'world', 'idx'),
  # 금리·환율·원자재
  ('us10',  '^TNX',      '미 국채 10년',        'rate', 'rate'),
  ('us3m',  '^IRX',      '미 국채 3개월',        'rate', 'rate'),
  ('dxy',   'DX-Y.NYB',  '달러인덱스',          'fx',   'fx'),
  ('usdkrw','KRW=X',     '원/달러(역외)',        'fx',   'fx'),
  ('usdjpy','JPY=X',     '엔/달러',            'fx',   'fx'),
  ('wti',   'CL=F',      'WTI 원유($/배럴)',     'cmd',  'cmd'),
  ('brent', 'BZ=F',      '브렌트유($/배럴)',      'cmd',  'cmd'),
  ('gold',  'GC=F',      '금($/온스)',           'cmd',  'cmd'),
  ('copper','HG=F',      '구리($/파운드)',        'cmd',  'cmd'),
  # 한국
  ('kospi', '^KS11',     '코스피',             'kr',   'idx'),
  ('kosdaq','^KQ11',     '코스닥',             'kr',   'idx'),
  ('k200',  '069500.KS', '코스피200(KODEX 200 ETF)', 'kr', 'idx'),
  ('ewy',   'EWY',       'MSCI 한국 ETF(EWY)', 'krus', 'idx'),
]
TICK = {k: t for k, t, *_ in MK}

# 사전등록 규칙(결과를 보기 전에 정함, 2026-12-19) ------------------------------
RULE_LOG = [['MB-1.0', '2026-12-19', '처음 등록'],
            ['MB-1.1', '2026-12-19', '현업 검토 반영: 신호 이름을 특이 신호 없음·주의·위험 회피로, 종목 연결은 시험 구간 검증을 통과한 것만, 미국 장중 생성 시 직전 종가 사용 (실제 데이터를 보기 전에 바꿈)'],
            ['MB-1.2', '2026-12-19', '자료 문제 수정: 무료 시세에 없는 미 2년물을 3개월물로, 코스피200을 KODEX 200 ETF로 대체. 갭의 "이미 들어간 몫"을 미국 장과 같은 날 한국 장 기준으로 맞추고, 그날 한국 자료가 없으면 범위를 숨김. 첫 실제 실행(옛 정의, 시험 R² 0.322)을 본 뒤 정렬 오류를 발견해 고친 것이라 이 버전은 사전등록이 아님. 시험 기준(R² 0.30)은 그대로'],
            ['MB-1.3', '2026-12-19', '2차 검토 반영(표시 방식만): 미국 시간대 자산을 마지막으로 끝난 미국 장 날짜에 맞추고, 한국 지수·ETF·종목도 같은 날짜로 맞춤. 한국 자료가 늦으면 표시. 판정 기준은 바꾸지 않음'],
            ['MB-1.4', '2026-12-19', '일간 추정 순위와 공시 추가(결과를 보기 전에 정함): 월말 공식 점수에 기준일 이후 가격 요인(추세·업종 강세·낮은 변동성)의 z 변화만 공식 비중으로 더한다. 기준일 z와 공식 z의 순위상관이 세 요인 모두 0.90 이상일 때만 일간 순위를 켠다. 공시는 OpenDART 최근 30일 목록을 분류만 하고 좋고 나쁨은 판단하지 않는다'],
            ['MB-1.5', '2026-12-20', '사후 수정(결과를 본 뒤 고침): 업종 강세를 동일가중으로 계산해 노트북 규칙 13(시가총액 가중)과 달랐다. 공식 z와의 순위상관이 0.75~0.86으로 나와 일간 순위가 켜지지 않았고, 원인을 찾아 노트북 정의에 맞췄다. 0.90 기준과 다른 규칙은 바꾸지 않았다']]
RULE_VER = 'MB-1.5'
RULE = {
  'signal': '네 지표(VIX, 미 10년물, 달러인덱스, WTI)의 하루 변화가 최근 250거래일 변화의 표준편차 1배보다 크게 나빠졌으면(모두 오름이 나쁨) 1개로 센다. 0~1개 특이 신호 없음, 2개 주의, 3~4개 위험 회피. 좋아진 지표는 세지 않는다.',
  'gap': '코스피 시가 갭 = 오늘 시가 / 직전 종가 − 1. 설명 변수 = 환율로 원화 환산한 EWY의 직전 미국 장 하루 변화에서, 같은 날짜 한국 장의 코스피 변화(이미 종가에 들어간 몫)를 뺀 몫. 그날 한국 자료가 아직 없으면 범위를 숨긴다. 최근 500거래일 중 앞 70%로 맞추고 뒤 30%로 시험. 시험 구간 R²가 0.30 이상일 때만 범위를 보여준다. 범위 = 추정값 ± 시험 구간 잔차 표준편차.',
  'daily': '일간 추정 = 월말 공식 점수 + Σ 공식 비중 × (오늘 z − 기준일 z). 대상 요인: 추세(12-1개월, 업종 내 z를 업종 크기에 따라 전체 z와 섞음), 업종 강세(같은 업종 다른 종목의 6개월 수익률을 시가총액으로 가중, 업종이 작으면 시장 평균 쪽으로 축소), 낮은 변동성(52주 주간 수익률 변동성의 음수). z는 ±3에서 자름. 재무·배당·수급 요인은 월말 값 그대로. 기준일 z와 공식 z의 순위상관이 0.90 미만인 요인이 하나라도 있으면 일간 순위를 쓰지 않는다.',
  'disc': 'OpenDART 공시 목록(최근 30일)을 제목으로 실적·주주환원·지분 변동·자금 조달·기타로 분류해 원문 링크와 함께 보여준다. 공시 내용의 좋고 나쁨은 판단하지 않는다.',
  'link': '최근 500거래일 중 앞 70%에서 종목의 하루 수익률과 직전 미국 장의 SOX, WTI, 원/달러, 미 10년물 변화 중 상관이 가장 큰 지표를 고른다. 뒤 30%에서도 상관의 부호가 같고 |상관|이 0.25 이상일 때만 연결로 보여준다. 크기(%)는 보여주지 않고 방향만 쓴다.',
}

def dl(tickers, period='2y', auto_adjust=True):
    d = yf.download(tickers, period=period, interval='1d', auto_adjust=auto_adjust, progress=False,
                    group_by='ticker', threads=True)
    return d

def col(d, t, f):
    """yfinance 열 구조(티커, 항목)·(항목, 티커) 둘 다 처리"""
    if d is None or len(d) == 0: return pd.Series(dtype=float)
    if isinstance(d.columns, pd.MultiIndex):
        if (t, f) in d.columns: s = d[(t, f)]
        elif (f, t) in d.columns: s = d[(f, t)]
        else: return pd.Series(dtype=float)
    else:
        s = d[f] if f in d.columns else pd.Series(dtype=float)
    s = pd.to_numeric(s, errors='coerce').dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep='last')]

def rnd(x, n=4):
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(float(x), n)

# ---------------------------------------------------------------- 1. 시장 지표
raw = dl([t for _, t, *_ in MK], period='2y')
C = {k: col(raw, TICK[k], 'Close') for k in TICK}
O = {k: col(raw, TICK[k], 'Open') for k in ('kospi', 'kosdaq', 'k200')}
if len(C['us10']) and C['us10'].median() > 20: C['us10'] = C['us10'] / 10    # 옛 표기(×10) 보정
ET = NOW.astimezone(dt.timezone(dt.timedelta(hours=-5)))                       # 미국 동부(겨울 기준, 1시간 오차는 무시)
US_OPEN = ET.weekday() < 5 and (9 * 60 + 30) <= ET.hour * 60 + ET.minute < 16 * 60 + 15
# 마지막으로 끝난 미국 장 날짜: 미국 시간대 자산(지수·금리·달러·원자재·선물·EWY·유럽)은 이 날짜까지만 써서 날짜를 맞춘다
_d = ET.date() if ET.hour * 60 + ET.minute >= 16 * 60 + 15 else ET.date() - dt.timedelta(days=1)
while _d.weekday() >= 5: _d -= dt.timedelta(days=1)
US_LAST = pd.Timestamp(_d)
for k, t, name, grp, kind in MK:
    if grp in ('us', 'usstk', 'krus', 'rate', 'fx', 'cmd', 'fut') or k == 'sx5e':
        C[k] = C[k][C[k].index <= US_LAST]
# 한국: 코스피 마지막 날짜에 지수·ETF·종목을 맞춘다
KDATE = C['kospi'].index[-1] if len(C['kospi']) else None
if KDATE is not None:
    for k in ('kosdaq', 'k200'): C[k] = C[k][C[k].index <= KDATE]
_e = NOW.date() if NOW.hour * 60 + NOW.minute >= 15 * 60 + 40 else NOW.date() - dt.timedelta(days=1)
while _e.weekday() >= 5: _e -= dt.timedelta(days=1)
KR_EXPECT = pd.Timestamp(_e)                                                    # 휴장일은 고려하지 않음
KR_OPEN = NOW.weekday() < 5 and 9 * 60 <= NOW.hour * 60 + NOW.minute < 15 * 60 + 40

def chg(s, n, kind):
    if len(s) <= n: return None
    a, b = s.iloc[-1], s.iloc[-1 - n]
    return (a - b) * 100 if kind == 'rate' else a / b - 1          # 금리는 bp, 나머지는 비율

series, missing = {}, []
for k, t, name, grp, kind in MK:
    s = C[k]
    if len(s) < 30: missing.append(name); continue
    sp = s.iloc[-60:]
    series[k] = dict(name=name, group=grp, kind=kind, ticker=t, date=str(s.index[-1].date()),
                     last=rnd(s.iloc[-1], 4), d1=rnd(chg(s, 1, kind), 5), w1=rnd(chg(s, 5, kind), 5),
                     m1=rnd(chg(s, 21, kind), 5), spark=[rnd(v, 4) for v in sp.values])

if 'us10' in series and 'us3m' in series:
    sp = (C['us10'] - C['us3m']).dropna()
    if len(sp) > 30:
        series['spr'] = dict(name='장단기 금리차(10Y−3M)', group='rate', kind='rate', ticker='^TNX−^IRX', date=str(sp.index[-1].date()),
                             last=rnd(sp.iloc[-1], 4), d1=rnd((sp.iloc[-1] - sp.iloc[-2]) * 100, 5), w1=rnd((sp.iloc[-1] - sp.iloc[-6]) * 100, 5),
                             m1=rnd((sp.iloc[-1] - sp.iloc[-22]) * 100, 5), spark=[rnd(v, 4) for v in sp.iloc[-60:].values])

# ---------------------------------------------------------------- 2. 위험 선호 신호등
sig = []
for k in ('vix', 'us10', 'dxy', 'wti'):
    s = C[k]
    if len(s) < 260: sig.append(dict(k=k, name=series.get(k, {}).get('name', k), bad=None)); continue
    d = (s.diff() * 100) if k == 'us10' else s.pct_change()
    d = d.dropna(); sd = d.iloc[-251:-1].std(); x = d.iloc[-1]
    sig.append(dict(k=k, name=series[k]['name'], move=rnd(x, 5), sd=rnd(sd, 5), z=rnd(x / sd if sd else None, 2), bad=bool(x > sd)))
nb = sum(1 for s in sig if s['bad']); known = sum(1 for s in sig if s['bad'] is not None)
level = None if known < 4 else ('calm' if nb <= 1 else 'caution' if nb == 2 else 'risk_off')
signal = dict(items=sig, n_bad=nb, n_known=known, level=level)

# ---------------------------------------------------------------- 3. 개장 갭 범위
def us_before(kdates, udates):
    """각 한국 거래일 t에 대해, t보다 앞선 마지막 미국 거래일"""
    u = pd.Series(udates, index=udates)
    return [u[u < d].index.max() if (u < d).any() else pd.NaT for d in kdates]

gap = dict(show=False)
try:
    kc, ko, ec, fx = C['kospi'], O['kospi'], C['ewy'], C['usdkrw']
    ek = (ec * fx.reindex(ec.index).ffill()).dropna()                          # EWY 원화 환산
    kd, ud = kc.index, ek.index
    def k_le(d):                                                                # d 이하 마지막 한국 거래일
        x = kd[kd <= d]; return x.max() if len(x) else pd.NaT
    def newpart(u):
        """미국 장 u의 EWY(원화) 하루 변화 − 같은 날짜까지 한국 장 변화. 한국 장 D는 미국 장 D보다 먼저 열린다"""
        up = ud[ud < u]
        if not len(up): return None
        up = up.max(); k1, k0 = k_le(u), k_le(up)
        if pd.isna(k1) or pd.isna(k0): return None
        return (ek[u] / ek[up]) / (kc[k1] / kc[k0]) - 1, k1
    rows = []
    for t in kd[-560:]:
        u = ud[ud < t]
        if not len(u) or t not in ko.index: continue
        u = u.max(); r = newpart(u)
        if r is None: continue
        x, k1 = r
        if k1 >= t: continue
        g = ko[t] / kc[k1] - 1
        if abs(g) < 0.3 and abs(x) < 0.3 and abs(g) > 1e-7: rows.append((t, x, g))   # 시가가 종가와 똑같은 날(자료 결함)은 뺌
    R = pd.DataFrame(rows, columns=['t', 'x', 'y']).set_index('t').iloc[-500:]
    n = len(R); cut = int(n * 0.7)
    if n >= 200:
        tr, te = R.iloc[:cut], R.iloc[cut:]
        b, a0 = np.polyfit(tr.x, tr.y, 1)
        pe = a0 + b * te.x; res = te.y - pe
        r2 = 1 - (res ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum()
        hit = float((np.sign(pe) == np.sign(te.y)).mean()); sd = float(res.std())
        ul = ud[-1]; kl = kd[-1]
        intraday = (kl.date() == NOW.date()) and KR_OPEN
        uu = ud[ud < kl].max() if intraday else ul                               # 장중이면 오늘 장 직전 미국 장
        r = newpart(uu); x_now, kb = r if r else (None, None)
        # 그날 한국 장 자료가 아직 없으면(미국 장 날짜가 평일인데 한국 마지막 날짜가 더 이르면) 숨김
        kr_lag = (not intraday) and kb is not None and kb.date() < uu.date() and uu.weekday() < 5
        est = None if x_now is None else a0 + b * x_now
        # 범위가 가리키는 날 = 기준 한국 거래일 다음 평일. 이미 장이 열렸으면 숨김
        tgt = None
        if kb is not None and not intraday:
            tgt = kb + pd.Timedelta(days=1)
            while tgt.weekday() >= 5: tgt += pd.Timedelta(days=1)
        past = tgt is not None and NOW.replace(tzinfo=None) >= tgt + pd.Timedelta(hours=9)
        gap = dict(show=bool(r2 >= 0.30 and est is not None and not kr_lag and not past), target=str(tgt.date()) if tgt is not None else None, past=bool(past), r2=rnd(r2, 3), hit=rnd(hit, 3), n_train=len(tr), n_test=len(te),
                   beta=rnd(b, 4), alpha=rnd(a0, 5), sd=rnd(sd, 5), x=rnd(x_now, 5), est=rnd(est, 5),
                   lo=rnd(est - sd, 5) if est is not None else None, hi=rnd(est + sd, 5) if est is not None else None,
                   us_date=str(uu.date()), kr_base=str(kb.date()) if kb is not None else None, intraday=bool(intraday), kr_lag=bool(kr_lag))
        if intraday and kl in ko.index:
            gap['actual'] = rnd(ko[kl] / kc[kd[kd < kl].max()] - 1, 5)
except Exception as e:                                                          # 갭은 없어도 화면은 돌아가요
    gap = dict(show=False, error=str(e)[:200])

# ---------------------------------------------------------------- 4. 한국 300종목
U300 = json.load(open(os.path.join(HERE, 'universe.json'), encoding='utf-8'))['stocks']
tk = {s['code']: s['code'] + ('.KS' if s['market'] == 'KOSPI' else '.KQ') for s in U300}
px = dl(list(tk.values()), period='26mo')
P = pd.DataFrame({c: col(px, t, 'Close') for c, t in tk.items()}).sort_index()
P = P[P.index <= (KDATE if KDATE is not None else pd.Timestamp(NOW.date()))]
kr = {}
if len(P) > 30:
    last = P.index[-1]
    r1 = P.iloc[-1] / P.iloc[-2] - 1
    hi = P.iloc[-252:].max(); lo = P.iloc[-252:].min()
    ok = r1.dropna()
    stocks = {}
    for s in U300:
        c = s['code']
        if c not in P.columns or pd.isna(r1.get(c)): continue
        stocks[c] = dict(r=rnd(r1[c], 5), hi=bool(P[c].iloc[-1] >= hi[c] * 0.9999), lo=bool(P[c].iloc[-1] <= lo[c] * 1.0001))
    sec = {}
    for s in U300:
        c = s['code']
        if c not in stocks: continue
        g = sec.setdefault(s['sector'], dict(n=0, w=0.0, rw=0.0, r=[]))
        g['n'] += 1; g['w'] += s['mcap']; g['rw'] += s['mcap'] * stocks[c]['r']; g['r'].append(stocks[c]['r'])
    sectors = [dict(name=k, n=v['n'], mcap=round(v['w']), r=rnd(v['rw'] / v['w'], 5), r_eq=rnd(float(np.mean(v['r'])), 5))
               for k, v in sec.items() if v['w'] > 0]
    sectors.sort(key=lambda x: -x['mcap'])
    kr = dict(date=str(last.date()), n=len(ok), up=int((ok > 0.0005).sum()), down=int((ok < -0.0005).sum()),
              flat=int(((ok >= -0.0005) & (ok <= 0.0005)).sum()), new_hi=sum(v['hi'] for v in stocks.values()),
              new_lo=sum(v['lo'] for v in stocks.values()), sectors=sectors, stocks=stocks)

# ---------------------------------------------------------------- 5. 종목별 연결 지표
links = {}
try:
    drv = {'sox': C['sox'].pct_change(), 'wti': C['wti'].pct_change(), 'usdkrw': C['usdkrw'].pct_change(),
           'us10': C['us10'].diff() * 100}
    R1 = P.pct_change()
    kdates = R1.index[-500:]
    Ub = us_before(kdates, C['sox'].index)
    X = pd.DataFrame({k: [v.get(u, np.nan) if not pd.isna(u) else np.nan for u in Ub] for k, v in drv.items()}, index=kdates)
    cut = int(len(kdates) * 0.7)
    for c in P.columns:
        y = R1[c].reindex(kdates)
        best = None
        for k in X.columns:
            m = pd.concat([y, X[k]], axis=1).dropna(); tr = m[m.index < kdates[cut]]
            if len(tr) < 150: continue
            r = tr.iloc[:, 0].corr(tr.iloc[:, 1])
            if best is None or abs(r) > abs(best[1]): best = (k, r)
        if not best: continue
        k = best[0]; m = pd.concat([y, X[k]], axis=1).dropna(); te = m[m.index >= kdates[cut]]
        if len(te) < 60: continue
        rt = te.iloc[:, 0].corr(te.iloc[:, 1])
        if np.sign(rt) == np.sign(best[1]) and abs(rt) >= 0.25:
            links[c] = dict(k=k, sign=int(np.sign(rt)), corr_train=rnd(best[1], 3), corr_test=rnd(rt, 3), n_test=len(te))
except Exception as e:
    links = {'_error': str(e)[:200]}

# ---------------------------------------------------------------- 6. 일간 추정용 가격 요인 z 변화 (월말 공식 점수에 더할 몫)
daily = {}
try:
    REF = pd.Timestamp(json.load(open(os.path.join(HERE, 'universe.json'), encoding='utf-8')).get('asof'))
    SEC = {s['code']: s['sector'] for s in U300}
    MC = {s['code']: s.get('mcap') for s in U300}
    def zs(x, by_sec):
        x = x.dropna()
        if len(x) < 30: return pd.Series(dtype=float)
        za = ((x - x.mean()) / x.std()).clip(-3, 3)
        if not by_sec: return za
        sec = pd.Series({c: SEC.get(c) for c in x.index})
        out = {}
        for g, idx in sec.groupby(sec).groups.items():
            n = len(idx); w = n / (n + 15)
            v = x[idx]; zg = ((v - v.mean()) / v.std()).clip(-3, 3) if n >= 3 and v.std() > 0 else v * 0
            for c in idx: out[c] = w * zg[c] + (1 - w) * za[c]
        return pd.Series(out)
    def raw(d):
        Q = P[P.index <= d]
        if len(Q) < 260: return None
        mom = Q.iloc[-22] / Q.iloc[-253] - 1
        r6 = Q.iloc[-1] / Q.iloc[-127] - 1
        # 노트북 규칙 13과 같게: 시가총액 가중(기준일 시총 × 기준일 이후 주가 변화), 자기 자신 제외, 업종이 작으면 시장 쪽으로 축소
        P0 = P[P.index <= REF].iloc[-1]
        w = pd.Series({c: MC.get(c, np.nan) for c in r6.index}) * (Q.iloc[-1] / P0)
        w = w.where(r6.notna() & w.notna() & (w > 0)); wr = w * r6
        sec = pd.Series({c: SEC.get(c) for c in r6.index}); mkt6 = wr.sum() / w.sum()
        ind = {}
        for c in r6.index:
            m = (sec == sec[c]) & (r6.index != c) & w.notna(); nn = int(m.sum())
            loo = wr[m].sum() / w[m].sum() if nn and w[m].sum() > 0 else mkt6
            ind[c] = mkt6 + (loo - mkt6) * (nn / (nn + 10))
        wk = Q.resample('W-FRI').last().pct_change(fill_method=None).iloc[-52:]
        v52 = (wk.std() * np.sqrt(52)).where(wk.count() >= 40)
        return {'m': zs(mom, True), 'i': zs(pd.Series(ind), False), 'v': zs(-v52, False)}, Q.index[-1]
    r0, r1 = raw(REF), raw(P.index[-1])
    if r0 and r1:
        (z0, d0), (z1, d1) = r0, r1
        dz, zref = {}, {}
        for c in P.columns:
            a0 = [z0[k].get(c) for k in 'miv']; a1 = [z1[k].get(c) for k in 'miv']
            if all(v is not None and not pd.isna(v) for v in a0): zref[c] = [round(float(v), 3) for v in a0]
            dz[c] = [round(float(b - a), 3) if (a is not None and b is not None and not pd.isna(a) and not pd.isna(b)) else 0.0 for a, b in zip(a0, a1)]
        daily = dict(ref=str(d0.date()), date=str(d1.date()), keys=['momentum', 'indmom', 'lowvol'], dz=dz, zref=zref)
except Exception as e:
    daily = {'_error': str(e)[:200]}

# ---------------------------------------------------------------- 7. 최근 공시 (OpenDART, 키가 있을 때만)
disc = {}
DKEY = os.environ.get('DART_API_KEY', '').strip()
def dcat(t):
    s = t.replace(' ', '')
    for cat, ks in [('실적', ['영업(잠정)실적', '매출액또는손익구조', '분기보고서', '반기보고서', '사업보고서']),
                    ('주주환원', ['자기주식', '주식소각', '배당']),
                    ('지분 변동', ['소유상황보고서', '대량보유상황보고서', '최대주주']),
                    ('자금 조달', ['유상증자', '전환사채', '신주인수권부사채', '교환사채']),
                    ('IR', ['기업설명회'])]:
        if any(k in s for k in ks): return cat
    return '기타'
if DKEY:
    try:
        import requests, zipfile, io, xml.etree.ElementTree as ET
        z = requests.get('https://opendart.fss.or.kr/api/corpCode.xml', params={'crtfc_key': DKEY}, timeout=60)
        root = ET.fromstring(zipfile.ZipFile(io.BytesIO(z.content)).read('CORPCODE.xml'))
        cmap = {e.findtext('stock_code').strip(): e.findtext('corp_code') for e in root.iter('list') if (e.findtext('stock_code') or '').strip()}
        bgn = (NOW.date() - dt.timedelta(days=30)).strftime('%Y%m%d'); end = NOW.date().strftime('%Y%m%d')
        items, nerr = {}, 0
        for s in U300:
            cc = cmap.get(s['code'])
            if not cc: continue
            try:
                j = requests.get('https://opendart.fss.or.kr/api/list.json', params={'crtfc_key': DKEY, 'corp_code': cc, 'bgn_de': bgn, 'end_de': end, 'page_count': 100}, timeout=20).json()
            except Exception:
                nerr += 1; continue
            if j.get('status') == '000':
                L = [dict(d=x['rcept_dt'], t=x['report_nm'].strip(), r=x['rcept_no'], c=dcat(x['report_nm'])) for x in j.get('list', [])]
                if L: items[s['code']] = L[:8]
            elif j.get('status') not in ('013',): nerr += 1
        disc = dict(bgn=bgn, end=end, n=len(items), err=nerr, items=items)
    except Exception as e:
        disc = {'_error': str(e)[:200]}

# ---------------------------------------------------------------- 저장
kr['intraday'] = bool(kr.get('date') == str(NOW.date()) and KR_OPEN) if kr else False
if kr:
    kr['expected'] = str(KR_EXPECT.date()); kr['lag'] = bool(pd.Timestamp(kr['date']) < KR_EXPECT and not kr['intraday'])
out = dict(v=1, generated=NOW.isoformat(timespec='minutes'), source='yfinance(무료 공개 시세, 15~20분 지연)',
           rule_ver=RULE_VER, rule_log=RULE_LOG, us_open=bool(US_OPEN), us_last=str(US_LAST.date()),
           rule=RULE, series=series, missing=missing, signal=signal, gap=gap, kr=kr, links=links, daily=daily, disc=disc)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
print('저장', OUT, '·', round(os.path.getsize(OUT) / 1024), 'KB · 지표', len(series), '· 빠짐', missing,
      '· 신호', signal['level'], f"{nb}/{known}", '· 갭 표시', gap.get('show'), 'R²', gap.get('r2'),
      '· 한국', kr.get('date'), kr.get('up'), '/', kr.get('down'), '· 연결', len(links),
      '· 일간', daily.get('ref'), '→', daily.get('date'), daily.get('_error', ''), '· 공시', disc.get('n', disc.get('_error', '키 없음')))
