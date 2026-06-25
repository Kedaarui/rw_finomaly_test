"""
Finomaly Pattern Miner 
无监督机器学习挖掘引擎
训练: 字段值 one-hot → MiniBatchKMeans 聚类 → 从聚类提取共享字段作为规则
评分: 对每科目每条 ML 规则做: 过滤 → 零和配对 → 评分
"""

import sys; sys.path.insert(0, '/tmp/finomaly')
import pandas as pd; import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from warnings import filterwarnings; filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import DBSCAN, MiniBatchKMeans
import joblib
import os
import json
from datetime import datetime


AMOUNT_TOL = 0.01
MASTER_RULES_FILE = 'master_rules.xlsx'


@dataclass
class MinedRule:
    account: str
    group_keys: str
    total_score: float
    match_rate: float
    amount_rate: float
    avg_compactness: float
    zero_sum_groups: int
    total_groups: int
    matched_items: int
    total_items: int
    source: str = 'ml'  # 'master' or 'ml'

@dataclass
class MatchGroup:
    group_id: str
    rule: str
    confidence: float
    item_ids: list
    amount_sum: float
    account: str


class PatternMiner:

    FIELD_MAP = {
        'profit_center':     'Profit Center',
        'assignment':        'Assignment',
        'trading_partner':   'Trading partner',
        'reference':         'Reference',
        'document_type':     'Document Type',
    }

    WEIGHTS = {'match_rate': 0.40, 'amount_rate': 0.25,
               'compactness': 0.15, 'zero_sum_rate': 0.20}

    MIN_SCORE = 0.12

    def __init__(self, n_patterns=50):
        self.n_patterns = n_patterns
        self._mg_counter = 0
        # ML artifacts
        self.vec = None
        self.nmf_model = None
        self.feature_names_ = None
        self.ml_rules_ = []

    def _next_group_id(self):
        self._mg_counter += 1
        return f'G{self._mg_counter:06d}'

    # ===============================================================
    # 预处理: 文本聚类
    # ===============================================================

    def _add_text_clusters(self, df):
        if 'Text' not in df.columns or '__tc' in df.columns:
            return df
        df = df.copy()
        tv = TfidfVectorizer(max_features=200, analyzer='char_wb', ngram_range=(2, 4))
        texts = df['Text'].fillna('').astype(str).tolist()
        tdm = tv.fit_transform(texts)
        n = len(df)
        if n > 5000:
            n_clusters = min(50, int(np.sqrt(n / 2)))
            clusters = MiniBatchKMeans(n_clusters=n_clusters, random_state=0, batch_size=1024).fit_predict(tdm)
        else:
            clusters = DBSCAN(eps=0.35, min_samples=1, metric='cosine').fit_predict(tdm)
        df['__tc'] = clusters.astype(str)
        return df

    # ===============================================================
    # ML: 特征工程 → NMF 训练 → 模式提取
    # ===============================================================

    def _build_feature_matrix(self, df):
        """One-hot 编码字段值 → 稀疏特征矩阵。"""
        records = []
        for _, row in df.iterrows():
            rec = {}
            for short, col in self.FIELD_MAP.items():
                if col not in df.columns:
                    continue
                val = row[col]
                if pd.notna(val):
                    s = str(val).strip()
                    if s and s != 'nan':
                        rec[f'{short}={s}'] = 1
            if '__tc' in df.columns:
                tc = row['__tc']
                if pd.notna(tc):
                    s = str(tc).strip()
                    if s and s != '-1':
                        rec[f'text_cluster={s}'] = 1
            records.append(rec)

        if self.vec is None:
            self.vec = DictVectorizer(sparse=True)
            X = self.vec.fit_transform(records)
            self.feature_names_ = self.vec.get_feature_names_out()
        else:
            X = self.vec.transform(records)
        return X

    # ---------------------------------------------------------------
    # 从聚类数据提取规则 (train / partial_fit 共用)
    # ---------------------------------------------------------------

    def _extract_rules_from_labels(self, df, labels):
        """从带标签的数据中提取每条规则: 每字段取聚类内最常出现的值。"""
        n_clusters = labels.max() + 1
        rules = {}
        for cid in range(n_clusters):
            mask = labels == cid
            if mask.sum() < 2:
                continue
            sub = df[mask]
            parts = []
            for short, col in self.FIELD_MAP.items():
                if col not in sub.columns:
                    continue
                vals = sub[col].dropna()
                if len(vals) == 0:
                    continue
                vc = vals.astype(str).value_counts()
                top_val = vc.index[0]
                top_pct = vc.iloc[0] / len(vals)
                if top_pct >= 0.4:
                    parts.append(f'{short}={top_val}')
            if '__tc' in sub.columns:
                tc_vals = sub['__tc'].dropna()
                if len(tc_vals) > 0:
                    vc = tc_vals.astype(str).value_counts()
                    top_tc = vc.index[0]
                    if vc.iloc[0] / len(tc_vals) >= 0.4:
                        parts.append(f'text_cluster={top_tc}')
            if parts:
                rules[cid] = '|'.join(parts[:6])
        return rules

    # ---------------------------------------------------------------
    # 训练
    # ---------------------------------------------------------------

    def train(self, df):
        """从头训练: 构建特征 → 聚类 → 从聚类成员提取规则。"""
        print("  [ML训练] 构建字段特征矩阵...", file=sys.stderr)
        X = self._build_feature_matrix(df)
        n_feat = X.shape[1]
        n_clusters = min(self.n_patterns, int(np.sqrt(len(df) / 2)), 80)
        print(f"  [ML训练] 特征数={n_feat}, 聚类数={n_clusters}", file=sys.stderr)

        X = X.tocsr()
        X.indices = X.indices.astype(np.int32)
        X.indptr = X.indptr.astype(np.int32)
        X.data = X.data.astype(np.float32)

        self.km_model = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=42, batch_size=4096)
        labels = self.km_model.fit_predict(X)

        df_tmp = df.reset_index(drop=True)
        rules_dict = self._extract_rules_from_labels(df_tmp, labels)
        self.ml_rules_ = list(set(rules_dict.values()))
        print(f"  [ML训练] 发现 {len(self.ml_rules_)} 个候选模式", file=sys.stderr)

    # ---------------------------------------------------------------
    # 增量训练
    # ---------------------------------------------------------------

    def partial_fit(self, df):
        """增量训练: 更新质心 → 预测新数据 → 提取新规则 → 合并。"""
        if self.km_model is None:
            print("  [ML增量] 无已有模型, 执行完整训练", file=sys.stderr)
            self.train(df)
            return

        X = self._build_feature_matrix(df)
        X = X.tocsr()
        X.indices = X.indices.astype(np.int32)
        X.indptr = X.indptr.astype(np.int32)
        X.data = X.data.astype(np.float32)

        self.km_model.partial_fit(X)
        labels = self.km_model.predict(X)

        df_tmp = df.reset_index(drop=True)
        new_rules = self._extract_rules_from_labels(df_tmp, labels)
        existing = set(self.ml_rules_)
        for rule_str in new_rules.values():
            if rule_str not in existing:
                self.ml_rules_.append(rule_str)
                existing.add(rule_str)
        print(f"  [ML增量] 更新后 {len(self.ml_rules_)} 个候选模式 "
              f"(新增 {len(new_rules)} 条)", file=sys.stderr)

    # ---------------------------------------------------------------
    # 模型持久化
    # ---------------------------------------------------------------

    def save_model(self, path):
        """保存完整模型: vec + 聚类质心 + 规则。"""
        joblib.dump({
            'vec': self.vec,
            'km_model': self.km_model,
            'feature_names_': self.feature_names_,
            'ml_rules_': self.ml_rules_,
            'n_patterns': self.n_patterns,
        }, path)
        print(f"  [ML] 模型已保存: {path} ({len(self.ml_rules_)} 个模式)", file=sys.stderr)

    def load_model(self, path):
        """加载完整模型。"""
        state = joblib.load(path)
        self.vec = state['vec']
        self.km_model = state['km_model']
        self.feature_names_ = state['feature_names_']
        self.ml_rules_ = state['ml_rules_']
        self.n_patterns = state['n_patterns']
        if hasattr(self.km_model, 'n_clusters'):
            print(f"  [ML] 模型已加载: {path} ({len(self.ml_rules_)} 个模式, "
                  f"{self.km_model.n_clusters} 个聚类)", file=sys.stderr)

    # ===============================================================
    # 零和配对 
    # ===============================================================

    def _global_matches(self, df, max_pair_cut=3000):
        amts = df['Amount in local currency'].values
        idxs = list(df.index)

        pos = [(i, round(a, 2)) for i, a in enumerate(amts) if a > AMOUNT_TOL]
        neg = [(i, round(a, 2)) for i, a in enumerate(amts) if a < -AMOUNT_TOL]
        if not pos or not neg:
            return []

        matched = []
        used_i = set()

        pmap = defaultdict(list)
        for i, a in pos:
            pmap[a].append(i)
        for i, a in neg:
            if i in used_i: continue
            js = [j for j in pmap.get(-a, []) if j not in used_i]
            if js:
                j = js[0]
                used_i.update([i, j])
                matched.append([idxs[i], idxs[j]])

        p_avail = [(i, a) for i, a in pos if i not in used_i]
        if len(p_avail) > max_pair_cut:
            p_avail = sorted(p_avail, key=lambda x: abs(x[1]), reverse=True)[:max_pair_cut]
        pair_map = defaultdict(list)
        for ai in range(len(p_avail)):
            ia, aa = p_avail[ai]
            for bi in range(ai + 1, len(p_avail)):
                ib, ab = p_avail[bi]
                pair_map[round(aa + ab, 2)].append((ia, ib))
        for ni, na in neg:
            if ni in used_i: continue
            pairs = [p for p in pair_map.get(-na, [])
                     if p[0] not in used_i and p[1] not in used_i]
            if pairs:
                ia, ib = pairs[0]
                used_i.update([ni, ia, ib])
                matched.append([idxs[ia], idxs[ib], idxs[ni]])

        n_avail = [(i, a) for i, a in neg if i not in used_i]
        if len(n_avail) > max_pair_cut:
            n_avail = sorted(n_avail, key=lambda x: abs(x[1]), reverse=True)[:max_pair_cut]
        neg_pair_map = defaultdict(list)
        for ai in range(len(n_avail)):
            ia, aa = n_avail[ai]
            for bi in range(ai + 1, len(n_avail)):
                ib, ab = n_avail[bi]
                neg_pair_map[round(aa + ab, 2)].append((ia, ib))
        for pi, pa in pos:
            if pi in used_i: continue
            pairs = [p for p in neg_pair_map.get(-pa, [])
                     if p[0] not in used_i and p[1] not in used_i]
            if pairs:
                ia, ib = pairs[0]
                used_i.update([pi, ia, ib])
                matched.append([idxs[pi], idxs[ia], idxs[ib]])

        return matched

    # ===============================================================
    # 规则过滤器 (解析 rule_str → 布尔掩码)
    # ===============================================================

    def _rule_mask(self, grp, rule_str):
        """对 DataFrame 应用规则条件, 返回布尔掩码。"""
        mask = pd.Series(True, index=grp.index)
        if not rule_str:
            return mask
        field_map = {**self.FIELD_MAP, 'text_cluster': '__tc'}
        for part in rule_str.split('|'):
            if '=' not in part:
                continue
            k, v = part.split('=', 1)
            col = field_map.get(k)
            if col is None or col not in grp.columns:
                continue
            fill = '-1' if col == '__tc' else '__NULL__'
            mask &= (grp[col].fillna(fill).astype(str) == v)
        return mask

    # ===============================================================
    # 规则评分
    # ===============================================================

    def _score_rule(self, rule_str, grp, account):
        """对单科目应用 ML 规则 → 零和配对 → 评分。"""
        mask = self._rule_mask(grp, rule_str)
        if mask.sum() < 2:
            return None, []

        sub = grp[mask].copy()
        matches = self._global_matches(sub)
        if not matches:
            return None, []

        n_matched = sum(len(m) for m in matches)
        n_groups = len(matches)
        total_amt = sum(sub.loc[m, 'Amount in local currency'].abs().sum() for m in matches)

        subset_size = mask.sum()
        subset_abs = grp.loc[mask, 'Amount in local currency'].abs().sum()
        match_rate = n_matched / subset_size if subset_size else 0
        amount_rate = total_amt / subset_abs if subset_abs else 0
        avg_cpt = n_matched / max(n_groups, 1)

        total_acct = len(grp)
        max_possible_groups = min(
            (grp['Amount in local currency'] > AMOUNT_TOL).sum(),
            (grp['Amount in local currency'] < -AMOUNT_TOL).sum()
        ) or 1
        zsr = n_groups / max_possible_groups

        score = (self.WEIGHTS['match_rate'] * match_rate +
                 self.WEIGHTS['amount_rate'] * amount_rate +
                 self.WEIGHTS['compactness'] * min(avg_cpt / 4, 1) +
                 self.WEIGHTS['zero_sum_rate'] * zsr)

        if score < self.MIN_SCORE:
            return None, []

        rule = MinedRule(
            account=account, group_keys=rule_str,
            total_score=round(score, 4),
            match_rate=round(match_rate, 4),
            amount_rate=round(amount_rate, 4),
            avg_compactness=round(avg_cpt, 2),
            zero_sum_groups=n_groups,
            total_groups=len(matches),
            matched_items=n_matched,
            total_items=subset_size,
        )

        groups = []
        for g in matches:
            groups.append(MatchGroup(
                group_id=self._next_group_id(),
                rule=rule_str,
                confidence=round(score, 4),
                item_ids=list(g),
                amount_sum=round(sub.loc[g, 'Amount in local currency'].sum(), 2),
                account=account,
            ))

        return rule, groups

    def _match_field_group(self, grp, rule_str):
        """Field-group matching: group by specified fields, zero-sum match within each group.
        Rule format: field_group:Field1|Field2|..."""
        prefix = 'field_group:'
        if not rule_str.startswith(prefix):
            return None
        field_list = [f.strip() for f in rule_str[len(prefix):].split('|')
                      if f.strip() in grp.columns]
        if not field_list:
            return None

        all_matches = []
        for _, sub in grp.groupby(field_list):
            if len(sub) < 2:
                continue
            if not (sub['Amount in local currency'].gt(AMOUNT_TOL).any()
                    and sub['Amount in local currency'].lt(-AMOUNT_TOL).any()):
                continue
            matches = self._global_matches(sub)
            if matches:
                all_matches.extend(matches)

        return all_matches if all_matches else None

    # ===============================================================
    # 主挖掘入口 
    # ===============================================================

    def mine(self, df, model_path=None, partial=False, master_rules_path=None):
        """ML + Master Rules 挖掘: 先应用已确认规则, 剩余数据再进 ML。

        Parameters
        ----------
        df : DataFrame
        model_path : str or None
        partial : bool
        master_rules_path : str or None
            已确认规则库路径, 挖掘前先应用这些规则。
        """
        # ── Phase 0: 应用 Master Rules (已人工确认的规则) ──
        master_match_groups = []
        master_used = set()
        applied_masters = []

        if master_rules_path and os.path.exists(master_rules_path):
            master_list = load_master_rules(master_rules_path)
            for acct, grp in df.groupby('G/L Account'):
                for mr in master_list:
                    if mr['account'] != acct or mr['status'] != 'active':
                        continue

                    if mr.get('rule_type', 'value') == 'field_group':
                        matches = self._match_field_group(grp, mr['rule_str'])
                        if matches is None:
                            continue
                        matched_ids = set()
                        for m in matches:
                            matched_ids.update(m)
                    else:
                        mask = self._rule_mask(grp, mr['rule_str'])
                        if mask.sum() < 2:
                            continue
                        sub = grp[mask].copy()
                        matches = self._global_matches(sub)
                        if not matches:
                            continue
                        matched_ids = set()
                        for m in matches:
                            matched_ids.update(m)

                    master_used.update(matched_ids)
                    gid = self._next_group_id()
                    master_match_groups.append(MatchGroup(
                        group_id=gid, rule=mr['rule_str'],
                        confidence=mr['score'], item_ids=list(matched_ids),
                        amount_sum=round(
                            grp.loc[list(matched_ids), 'Amount in local currency'].sum(), 2),
                        account=acct,
                    ))
                    applied_masters.append(mr)
                    print(f"  [Master] {acct}: {mr['rule_str']:<48s} "
                          f"score={mr['score']:.3f} 匹配={len(matched_ids)}",
                          file=sys.stderr)

            if applied_masters:
                update_master_usage(
                    master_rules_path, {m['rule_id'] for m in applied_masters})
            if master_used:
                df = df.drop(index=list(master_used), errors='ignore')
                print(f"  [Master] 预匹配 {len(master_used)} 条, "
                      f"剩余 {len(df)} 条进入 ML", file=sys.stderr)

        # ── Phase 1: 文本聚类 ──
        df = self._add_text_clusters(df)

        # ── Phase 2: ML 训练/增量 ──
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            if partial:
                self.partial_fit(df)
                self.save_model(model_path)
        else:
            self.train(df)
            if model_path:
                os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
                self.save_model(model_path)

        # ── Phase 3: 对所有 ML 规则评分 ──
        ml_rules = []
        ml_match_groups = []
        seen_pairs = set()

        for acct, grp in df.groupby('G/L Account'):
            if not (grp['Amount in local currency'].gt(AMOUNT_TOL).any()
                    and grp['Amount in local currency'].lt(-AMOUNT_TOL).any()):
                continue

            for rule_str in self.ml_rules_:
                rule, groups = self._score_rule(rule_str, grp, acct)
                if rule is None or not groups:
                    continue
                deduped = []
                for g in groups:
                    key = tuple(sorted(g.item_ids))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        deduped.append(g)
                if deduped:
                    ml_rules.append(rule)
                    ml_match_groups.extend(deduped)
                    print(f"  {acct}: {rule_str:<48s} "
                          f"score={rule.total_score:.3f} 组={len(deduped)}",
                          file=sys.stderr)

        # ── Phase 4: 合并 Master + ML 结果 ──
        master_mined = []
        for mr in applied_masters:
            gs = [g for g in master_match_groups if g.rule == mr['rule_str']]
            master_mined.append(MinedRule(
                account=mr['account'], group_keys=mr['rule_str'],
                total_score=mr['score'],
                match_rate=0, amount_rate=0, avg_compactness=0,
                zero_sum_groups=len(gs), total_groups=len(gs),
                matched_items=sum(len(g.item_ids) for g in gs), total_items=0,
                source='master',
            ))

        all_rules = master_mined + ml_rules
        all_match_groups = master_match_groups + ml_match_groups

        all_rules.sort(key=lambda r: r.total_score, reverse=True)
        n_m = sum(1 for r in all_rules if r.source == 'master')
        print(f"\n  [完成] {len(all_rules)} 条规则 "
              f"(Master={n_m}, ML={len(all_rules)-n_m}), "
              f"{len(all_match_groups)} 个匹配组", file=sys.stderr)
        return all_rules, all_match_groups


# ===============================================================
# Master Rules 持久化管理
# ===============================================================

def load_master_rules(path=MASTER_RULES_FILE):
    """从 Excel 加载已确认的规则列表。"""
    if not os.path.exists(path):
        return []
    df = pd.read_excel(path, sheet_name='master_rules')
    rules = []
    for _, row in df.iterrows():
        rules.append({
            'rule_id': str(row.get('Rule ID', '')),
            'account': str(row.get('Account', '')),
            'fields': json.loads(row.get('Fields', '{}')) if pd.notna(row.get('Fields')) else {},
            'rule_str': str(row.get('Rule String', '')),
            'rule_type': str(row.get('Rule Type', 'value')),  # 'value' or 'field_group'
            'score': float(row.get('Score', 0)),
            'status': str(row.get('Status', 'active')),
            'created_date': str(row.get('Created Date', '')),
            'last_match_date': str(row.get('Last Match Date', '')),
            'times_used': int(row.get('Times Used', 0)),
        })
    return rules


def save_master_rules(rules, path=MASTER_RULES_FILE):
    """保存规则列表到 Excel。"""
    rows = []
    for r in rules:
        rows.append({
            'Rule ID': r['rule_id'],
            'Account': r['account'],
            'Fields': json.dumps(r['fields'], ensure_ascii=False),
            'Rule String': r['rule_str'],
            'Rule Type': r.get('rule_type', 'value'),
            'Score': r['score'],
            'Status': r['status'],
            'Created Date': r['created_date'],
            'Last Match Date': r['last_match_date'],
            'Times Used': r['times_used'],
        })
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(path, engine='openpyxl') as w:
        df.to_excel(w, sheet_name='master_rules', index=False)


def update_master_usage(path, applied_rule_ids):
    """更新匹配到的 master rules 的 last_match_date 和 times_used。"""
    rules = load_master_rules(path)
    for r in rules:
        if r['rule_id'] in applied_rule_ids:
            r['times_used'] += 1
            r['last_match_date'] = datetime.now().strftime('%Y-%m-%d')
    save_master_rules(rules, path)


# ===============================================================
# Pipeline
# ===============================================================

def run(df, top_n=10, auto_select=None, model_path='nmf_model.joblib', partial=False, master_rules_path=None):
    print("=" * 60)
    print("Finomaly Pattern Miner v4 (聚类 无监督学习)")
    print("训练: MiniBatchKMeans 字段值聚类 → 提取共享字段为规则")
    print("=" * 60)

    miner = PatternMiner(n_patterns=50)
    rules, all_matched = miner.mine(df, model_path=model_path, partial=partial,
                                     master_rules_path=master_rules_path)

    print(f"\n{'='*60}")
    print(f"发现 {len(rules)} 条规则, {len(all_matched)} 个匹配组  ")
    if not rules:
        print("  无可用规则")
        return [], df, []

    by_acct = defaultdict(list)
    for r in rules:
        by_acct[r.account].append(r)
    print(f"  涉及科目: {dict((k, len(v)) for k, v in by_acct.items())}")
    print(f"\nTop {min(top_n, len(rules))} 规则")
    print(f"{'='*60}")
    print(f"{'#':>3} {'科目':<12} {'规则条件':<48} {'Score':>6} {'Match%':>6} {'Amt%':>6} {'组数':>4} {'Cpt':>5}")
    print("-" * 88)

    for i, r in enumerate(rules[:top_n]):
        print(f"{i+1:>3} {r.account:<12} {r.group_keys:<48} {r.total_score:>6.3f} "
              f"{r.match_rate:>6.3f} {r.amount_rate:>6.3f} {r.zero_sum_groups:>4} "
              f"{r.avg_compactness:>5.1f}")

    if auto_select is None:
        try:
            inp = input("\n应用规则编号 (逗号分隔, q=退出): ")
        except (EOFError, KeyboardInterrupt):
            inp = 'q'
        if inp.strip().lower() == 'q':
            return rules, df, all_matched
        selected = [int(x.strip()) - 1 for x in inp.split(',') if x.strip().isdigit()]
        for idx in selected:
            if 0 <= idx < len(rules):
                r = rules[idx]
                grp_cnt = sum(1 for g in all_matched if g.rule == r.group_keys)
                print(f"  规则 {idx+1}: {r.group_keys:<48s} → {grp_cnt} 组")

    used = set()
    for g in all_matched:
        used.update(g.item_ids)
    remaining = df.drop(index=list(used), errors='ignore')

    items = sum(len(g.item_ids) for g in all_matched)
    print(f"\n本轮:")
    print(f"  匹配组数: {len(all_matched)}")
    print(f"  已匹配:   {items} 条")
    print(f"  未匹配:   {len(remaining)} 条")
    if len(df) > 0:
        print(f"  覆盖率:   {items / len(df) * 100:.2f}%")

    return rules, remaining, all_matched


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('-s', '--sheet', default='未清账条目')
    ap.add_argument('-o', '--output', default='mining_result.xlsx')
    ap.add_argument('-n', '--top-n', type=int, default=15)
    ap.add_argument('--auto', type=int, nargs='+', help='非交互模式')
    ap.add_argument('--model', default='nmf_model.joblib', help='模型文件路径')
    ap.add_argument('--partial', action='store_true', help='增量训练 (保留已有模型)')
    ap.add_argument('--master', default=None, help='Master rules 文件路径 (已人工确认的规则库)')
    args = ap.parse_args()

    print(f"读取: {args.input} [{args.sheet}]", flush=True)
    df = pd.read_excel(args.input, sheet_name=args.sheet)
    df['G/L Account'] = df['G/L Account'].astype(str)
    df = df[df['Amount in local currency'].notna()]
    df_orig = df.copy()
    print(f"  条目数: {len(df)}", flush=True)

    rules, remaining, all_matched = run(df, top_n=args.top_n,
                                         auto_select=args.auto,
                                         model_path=args.model,
                                         partial=args.partial,
                                         master_rules_path=args.master)

    rule_rows = []
    ml_rule_rows = []
    for r in rules:
        row = {
            'Account': r.account, 'Rule': r.group_keys,
            'Total Score': r.total_score, 'Match Rate': r.match_rate,
            'Amount Rate': r.amount_rate, 'Compactness': r.avg_compactness,
            'Matched Groups': r.zero_sum_groups,
            'Matched Items': r.matched_items, 'Total Items': r.total_items,
            'Source': r.source,
        }
        rule_rows.append(row)
        if r.source == 'ml':
            ml_rule_rows.append(row)

    detail_rows = []
    for g in all_matched:
        for item_id in g.item_ids:
            if item_id in df_orig.index:
                row = df_orig.loc[item_id].to_dict()
                detail_rows.append({
                    'Group ID': g.group_id, 'Rule': g.rule,
                    'Score': g.confidence, 'Amount Sum': g.amount_sum,
                    **row,
                })
            else:
                detail_rows.append({
                    'Group ID': g.group_id, 'Rule': g.rule,
                    'Score': g.confidence, 'Amount Sum': g.amount_sum,
                })

    detail_df = pd.DataFrame(detail_rows) if detail_rows else pd.DataFrame()
    if not detail_df.empty:
        detail_df = detail_df.sort_values('Group ID').reset_index(drop=True)

    group_summary_rows = []
    for g in all_matched:
        group_summary_rows.append({
            'Group ID': g.group_id, 'Rule': g.rule,
            'Score': g.confidence, 'Amount Sum': g.amount_sum,
            'Account': g.account, 'Items': len(g.item_ids),
        })
    group_df = pd.DataFrame(group_summary_rows) if group_summary_rows else pd.DataFrame()

    total_cleared = len(df) - len(remaining)
    total_all = len(df)
    summary = pd.DataFrame([
        ('总条目数', total_all),
        ('已清账条目', total_cleared),
        ('未清账条目', len(remaining)),
        ('挖掘规则数', len(rules)),
        ('ML模型模式数', len(rules)),
        ('覆盖率(%)', round(total_cleared / max(total_all, 1) * 100, 2)),
    ], columns=['指标', '数值'])

    # ── 待审核规则 (仅 ML 发现的新规则, 按字段拆行) ──
    review_rows = []
    for i, r in enumerate(rules):
        if r.source != 'ml':
            continue
        rule_id = f'ML-{i+1:03d}'
        for part in r.group_keys.split('|'):
            if '=' in part:
                field, value = part.split('=', 1)
            else:
                field, value = part, ''
            review_rows.append({
                '规则ID': rule_id,
                '科目': r.account,
                '规则字符串': r.group_keys,
                '字段': field,
                '字段值': value,
                '字段说明': '(空)' if not value else '',
                'Score': r.total_score,
                '审核状态': 'pending',
                '审核备注': '',
            })
    review_df = pd.DataFrame(review_rows) if review_rows else pd.DataFrame()

    with pd.ExcelWriter(args.output, engine='openpyxl') as w:
        pd.DataFrame(rule_rows).to_excel(w, sheet_name='规则报告', index=False)
        if not group_df.empty:
            group_df.to_excel(w, sheet_name='匹配组汇总', index=False)
        if not detail_df.empty:
            detail_df.to_excel(w, sheet_name='匹配明细', index=False)
        if not review_df.empty:
            review_df.to_excel(w, sheet_name='待审核规则', index=False)
        remaining.to_excel(w, sheet_name='未清账条目', index=False)
        summary.to_excel(w, sheet_name='统计摘要', index=False)

    print(f"\n输出: {args.output}")
    if not review_df.empty:
        print(f"待审核规则: {len(review_rows)//max(1, review_df['字段'].nunique())} 条 "
              f"(详见 '{args.output}' 中的 '待审核规则' sheet)")
