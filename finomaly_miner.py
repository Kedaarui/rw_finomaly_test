"""
Finomaly Pattern Miner v3
无监督学习挖掘引擎 — 先全局匹配 → 对每个匹配组提取共享字段值(规则) → 聚合评分 → 推荐
流程: 全局匹配 → 提取组内共性 → 聚合共性模式 → 评分排序 → 推荐确认 → 迭代

"学习"体现在: 算法从匹配结果中自动学习"哪些字段值组合能形成有效配对"，
不需要人工指定分组键，也不需要预定义字段组合。
"""

import sys; sys.path.insert(0, '/tmp/finomaly')
import pandas as pd; import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass
from warnings import filterwarnings; filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN, MiniBatchKMeans


AMOUNT_TOL = 0.01


@dataclass
class MinedRule:
    account: str
    group_keys: str       # "profit_center=PC01|document_type=ZU" 等
    total_score: float
    match_rate: float
    amount_rate: float
    avg_compactness: float
    zero_sum_groups: int
    total_groups: int
    matched_items: int
    total_items: int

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

    def __init__(self):
        self._group_counter = 0

    def _next_id(self):
        self._group_counter += 1
        return f'G{self._group_counter:06d}'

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

    # ------------------------------------------------------------------
    # Step 1: Global matching
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Step 2: Extract shared fields within each match group
    #   "学习"环节 — 从已匹配的组中学习"哪些字段值是这个组的共同特征"
    # ------------------------------------------------------------------

    @staticmethod
    def _shared_fields(grp, idxs):
        """提取一组条目中所有字段的共同值。"""
        shared = {}
        field_cols = {
            'profit_center': 'Profit Center', 'assignment': 'Assignment',
            'trading_partner': 'Trading partner', 'reference': 'Reference',
            'document_type': 'Document Type',
        }
        for short_name, col_name in field_cols.items():
            if col_name not in grp.columns:
                continue
            vals = grp.loc[idxs, col_name]
            vals_filled = vals.fillna('__NULL__').astype(str)
            unique_vals = vals_filled.unique()
            if len(unique_vals) == 1 and unique_vals[0] != '__NULL__':
                shared[short_name] = unique_vals[0]

        if '__tc' in grp.columns:
            tc_vals = grp.loc[idxs, '__tc'].fillna('-1').astype(str)
            unique_tc = tc_vals.unique()
            if len(unique_tc) == 1 and unique_tc[0] != '-1':
                shared['text_cluster'] = unique_tc[0]

        return shared

    # ------------------------------------------------------------------
    # Step 3: Aggregate rules from match groups
    #   多个匹配组共享同一组共性字段值 → 聚合为一条规则
    # ------------------------------------------------------------------

    def _aggregate_rules(self, shared_list, match_groups, grp, account='',
                          out_match_groups=None):
        """Aggregate shared-field signatures into scored rules.
        match_rate and amount_rate are relative to the subset matching the rule.
        If out_match_groups is given, assign confidence scores to each."""
        sig_groups = defaultdict(list)
        sig_indices = defaultdict(list)
        for i, (s_dict, size, amt_sum) in enumerate(shared_list):
            sig = tuple(sorted(s_dict.items()))
            sig_groups[sig].append((size, amt_sum))
            sig_indices[sig].append(i)

        total_items_acct = len(grp)
        total_abs_acct = grp['Amount in local currency'].abs().sum()

        rules = []
        for sig, entries in sig_groups.items():
            if not sig:
                continue

            rule_parts = [f'{k}={v}' for k, v in sig]
            rule_str = '|'.join(rule_parts)

            n_matched = sum(e[0] for e in entries)
            total_amt = sum(e[1] for e in entries)
            n_groups = len(entries)

            # Compute subset size: items matching this rule's conditions
            mask = pd.Series(True, index=grp.index)
            field_cols = {
                'profit_center': 'Profit Center', 'assignment': 'Assignment',
                'trading_partner': 'Trading partner', 'reference': 'Reference',
                'document_type': 'Document Type',
            }
            for k, v in sig:
                if k == 'text_cluster':
                    if '__tc' in grp.columns:
                        mask &= (grp['__tc'].fillna('-1').astype(str) == v)
                elif k in field_cols:
                    col = field_cols[k]
                    if col in grp.columns:
                        mask &= (grp[col].fillna('__NULL__').astype(str) == v)
            subset_size = mask.sum()

            match_rate = n_matched / subset_size if subset_size > 0 else 0
            subset_abs = grp.loc[mask, 'Amount in local currency'].abs().sum() if subset_size > 0 else 1
            amount_rate = total_amt / subset_abs if subset_abs > 0 else 0

            avg_cpt = n_matched / max(n_groups, 1) if n_groups > 0 else 3.0
            zsr = n_groups / max(len(match_groups), 1)

            score = (self.WEIGHTS['match_rate'] * match_rate +
                     self.WEIGHTS['amount_rate'] * amount_rate +
                     self.WEIGHTS['compactness'] * min(avg_cpt / 4, 1) +
                     self.WEIGHTS['zero_sum_rate'] * zsr)

            if score < self.MIN_SCORE:
                continue

            rules.append(MinedRule(
                account=account, group_keys=rule_str,
                total_score=round(score, 4),
                match_rate=round(match_rate, 4),
                amount_rate=round(amount_rate, 4),
                avg_compactness=round(avg_cpt, 2),
                zero_sum_groups=n_groups,
                total_groups=len(match_groups),
                matched_items=n_matched,
                total_items=subset_size,
            ))

        return rules

    # ------------------------------------------------------------------
    # Main mine
    # ------------------------------------------------------------------

    def mine(self, df):
        df = self._add_text_clusters(df)
        all_rules = []
        all_match_groups = []
        mg_counter = 0

        for acct, grp in df.groupby('G/L Account'):
            if not (grp['Amount in local currency'].gt(AMOUNT_TOL).any()
                    and grp['Amount in local currency'].lt(-AMOUNT_TOL).any()):
                continue

            global_matches = self._global_matches(grp)
            if not global_matches or sum(len(m) for m in global_matches) < 2:
                continue

            n_items = sum(len(m) for m in global_matches)
            print(f"  {acct}: 全局匹配发现 {len(global_matches)} 组, "
                  f"{n_items} 条配对", file=sys.stderr)

            # For each match group, extract shared field values
            match_data = []
            for g in global_matches:
                idxs = g
                shared = self._shared_fields(grp, idxs)
                if not shared:
                    continue
                amt_sum = abs(grp.loc[idxs, 'Amount in local currency']).sum()
                match_data.append((idxs, shared, len(idxs), amt_sum))

            if not match_data:
                continue

            shared_list = [(s, n, a) for _, s, n, a in match_data]
            rules = self._aggregate_rules(shared_list, global_matches,
                                           grp=grp, account=acct)
            all_rules.extend(rules)

            rule_score_map = {r.group_keys: r.total_score for r in rules}
            for idxs, shared, _, _ in match_data:
                rule_parts = [f'{k}={v}' for k, v in sorted(shared.items())]
                rule_str = '|'.join(rule_parts)
                if rule_str not in rule_score_map:
                    continue
                mg_counter += 1
                mg = MatchGroup(
                    group_id=f'G{mg_counter:06d}',
                    rule=rule_str,
                    confidence=rule_score_map[rule_str],
                    item_ids=list(idxs),
                    amount_sum=round(grp.loc[idxs, 'Amount in local currency'].sum(), 2),
                    account=acct,
                )
                all_match_groups.append(mg)

        all_rules.sort(key=lambda r: r.total_score, reverse=True)
        return all_rules, all_match_groups


# ---------------------------------------------------------------------------
# Applicator
# ---------------------------------------------------------------------------

class RuleApplicator:
    def __init__(self, df):
        self.df = df.copy()
        self._group_counter = 0

    def _next_id(self):
        self._group_counter += 1
        return f'G{self._group_counter:06d}'

    def apply(self, rule: MinedRule, miner: PatternMiner):
        df = self.df.copy()
        miner._add_text_clusters(df)

        field_map = {
            'profit_center': 'Profit Center', 'assignment': 'Assignment',
            'trading_partner': 'Trading partner', 'reference': 'Reference',
            'document_type': 'Document Type', 'text_cluster': '__tc',
        }

        conditions = {}
        if rule.group_keys:
            for part in rule.group_keys.split('|'):
                if '=' in part:
                    k, v = part.split('=', 1)
                    if k in field_map:
                        col = field_map[k]
                        conditions[col] = v

        if not conditions:
            return [], self.df

        mask = pd.Series(True, index=df.index)
        for col, val in conditions.items():
            fill = '-1' if col == '__tc' else '__NULL__'
            if col in df.columns:
                mask &= (df[col].fillna(fill).astype(str) == val)
        df_sub = df[mask].copy()

        if len(df_sub) < 2:
            return [], self.df

        matched = []
        used = set()

        for _, grp in df_sub.groupby('G/L Account'):
            grp_matched = miner._global_matches(grp)
            if not grp_matched:
                continue
            for g in grp_matched:
                idxs = g
                result = MatchGroup(
                    group_id=self._next_id(),
                    rule=rule.group_keys,
                    confidence=rule.total_score,
                    item_ids=grp.loc[idxs, 'Item ID'].tolist() if 'Item ID' in grp.columns else idxs,
                    amount_sum=round(grp.loc[idxs, 'Amount in local currency'].sum(), 2),
                    account=rule.account,
                )
                matched.append(result)
                used.update(idxs)

        remaining = df.drop(index=list(used), errors='ignore')
        self.df = remaining
        return matched, remaining


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(df, top_n=10, auto_select=None):
    print("=" * 60)
    print("Finomaly Pattern Miner v3")
    print("无监督学习: 全局匹配 → 学习组内字段共性 → 聚合规则 → 推荐")
    print("=" * 60)

    miner = PatternMiner()
    df_clustered = miner._add_text_clusters(df)
    rules, all_matched = miner.mine(df_clustered)

    print(f"\n{'='*60}")
    print(f"发现 {len(rules)} 条规则, {len(all_matched)} 个匹配组  ")
    if not rules:
        print("  无可用规则")
        return [], df, []

    by_acct = defaultdict(list)
    for r in rules:
        by_acct[r.account].append(r)
    print(f"  涉及科目: {dict((k, len(v)) for k, v in by_acct.items())}")
    print(f"\n📊 Top {min(top_n, len(rules))} 规则")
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
    remaining = df_clustered.drop(index=list(used), errors='ignore')

    items = sum(len(g.item_ids) for g in all_matched)
    print(f"\n📊 本轮:")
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
    args = ap.parse_args()

    print(f"读取: {args.input} [{args.sheet}]", flush=True)
    df = pd.read_excel(args.input, sheet_name=args.sheet)
    df['G/L Account'] = df['G/L Account'].astype(str)
    df = df[df['Amount in local currency'].notna()]
    df_orig = df.copy()
    print(f"  条目数: {len(df)}", flush=True)

    rules, remaining, all_matched = run(df, top_n=args.top_n, auto_select=args.auto)

    # 规则报告
    rule_rows = []
    for r in rules:
        rule_rows.append({
            'Account': r.account, 'Rule': r.group_keys,
            'Total Score': r.total_score, 'Match Rate': r.match_rate,
            'Amount Rate': r.amount_rate, 'Compactness': r.avg_compactness,
            'Matched Groups': r.zero_sum_groups,
            'Matched Items': r.matched_items, 'Total Items': r.total_items,
        })

    # 详细匹配组 — 每组条目展开为行, 同组相邻排列
    detail_rows = []
    for g in all_matched:
        for item_id in g.item_ids:
            # item_ids 是原表的 pandas index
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
        # 按 Group ID 排序，同组排在一起
        detail_df = detail_df.sort_values('Group ID').reset_index(drop=True)

    # 组级汇总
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
        ('覆盖率(%)', round(total_cleared / max(total_all, 1) * 100, 2)),
    ], columns=['指标', '数值'])

    with pd.ExcelWriter(args.output, engine='openpyxl') as w:
        pd.DataFrame(rule_rows).to_excel(w, sheet_name='规则报告', index=False)
        if not group_df.empty:
            group_df.to_excel(w, sheet_name='匹配组汇总', index=False)
        if not detail_df.empty:
            detail_df.to_excel(w, sheet_name='匹配明细', index=False)
        remaining.to_excel(w, sheet_name='未清账条目', index=False)
        summary.to_excel(w, sheet_name='统计摘要', index=False)

    print(f"\n输出: {args.output}")
