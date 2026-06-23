"""
Finomaly Pattern Miner v2
无监督模式挖掘引擎 — 用 Group Key 约束子集和匹配，自动发现规则。
流程: 枚举字段组合 → 分组约束 → 组内匹配 → 评分 → 推荐确认 → 迭代
"""

import sys; sys.path.insert(0, '/tmp/finomaly')
import pandas as pd; import numpy as np
from collections import defaultdict
from itertools import combinations
from dataclasses import dataclass, field
from warnings import filterwarnings; filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN


AMOUNT_TOL = 0.01


@dataclass
class MinedRule:
    account: str
    group_keys: str
    total_score: float
    match_rate: float        # 匹配条目占比
    amount_rate: float       # 匹配金额占比
    avg_compactness: float   # 平均每组匹配条目数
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

    WEIGHTS = {'match_rate': 0.35, 'amount_rate': 0.25,
               'compactness': 0.20, 'zero_sum_rate': 0.20}

    MIN_SCORE = 0.2

    def __init__(self):
        self._group_counter = 0

    def _next_id(self):
        self._group_counter += 1
        return f'G{self._group_counter:06d}'

    # ------------------------------------------------------------------
    # Text clustering
    # ------------------------------------------------------------------

    def _add_text_clusters(self, df):
        if 'Text' not in df.columns or '__tc' in df.columns:
            return df
        df = df.copy()
        tv = TfidfVectorizer(max_features=200, analyzer='char_wb', ngram_range=(2, 4))
        texts = df['Text'].fillna('').astype(str).tolist()
        clusters = DBSCAN(eps=0.35, min_samples=1, metric='cosine').fit_predict(tv.fit_transform(texts))
        df['__tc'] = clusters.astype(str)
        return df

    # ------------------------------------------------------------------
    # Group key candidates
    # ------------------------------------------------------------------

    def _candidates(self, df):
        keys = []
        has_tc = '__tc' in df.columns
        for disp, col in self.FIELD_MAP.items():
            if col in df.columns:
                keys.append((disp, [col]))
        if has_tc:
            keys.append(('text', ['__tc']))
        items = list(self.FIELD_MAP.items())
        if has_tc:
            items.append(('text', '__tc'))
        for (d1, c1), (d2, c2) in combinations(items, 2):
            keys.append((f'{d1}+{d2}', [c1, c2]))
        if has_tc:
            for disp, col in self.FIELD_MAP.items():
                if col in df.columns:
                    keys.append((f'text+{disp}', ['__tc', col]))
        return keys

    def _evaluate(self, df, key_name, key_cols, global_matches, account=''):
        """Check how many global_matches stay within groups defined by key_cols."""
        for c in key_cols:
            if c in df.columns:
                df[c] = df[c].fillna('__NULL__').astype(str)

        grp_assign = df.groupby(key_cols, sort=False).groups
        idx_to_group = {}
        for g_val, members in grp_assign.items():
            for m in members:
                idx_to_group[m] = g_val

        total_matched = 0
        total_amount = 0.0
        groups_with_matches = set()
        total_groups = 0
        group_sizes = []

        for _, members in grp_assign.items():
            if len(members) >= 2:
                total_groups += 1

        for match in global_matches:
            g_set = {idx_to_group.get(i) for i in match if i in idx_to_group}
            if len(g_set) == 1 and None not in g_set:
                total_matched += len(match)
                amt = df.loc[list(match), 'Amount in local currency'].abs().sum()
                total_amount += amt
                groups_with_matches.add(list(g_set)[0])
                group_sizes.append(len(match))

        if total_matched < 2 or total_groups == 0:
            return None

        match_rate = total_matched / len(df)
        total_abs = df['Amount in local currency'].abs().sum()
        amount_rate = total_amount / total_abs if total_abs > 0 else 0
        avg_cpt = np.mean(group_sizes) if group_sizes else 0
        zsr = len(groups_with_matches) / total_groups

        score = (self.WEIGHTS['match_rate'] * match_rate +
                 self.WEIGHTS['amount_rate'] * amount_rate +
                 self.WEIGHTS['compactness'] * min(avg_cpt / 4, 1) +
                 self.WEIGHTS['zero_sum_rate'] * zsr)

        if score < self.MIN_SCORE:
            return None

        return MinedRule(
            account=account, group_keys=key_name, total_score=round(score, 4),
            match_rate=round(match_rate, 4), amount_rate=round(amount_rate, 4),
            avg_compactness=round(avg_cpt, 2),
            zero_sum_groups=len(groups_with_matches), total_groups=total_groups,
            matched_items=total_matched, total_items=len(df),
        )

    def _match_within(self, grp):
        """Find zero-sum subsets within a group using hash maps for speed."""
        matched = []
        amts = grp['Amount in local currency'].values
        idxs = list(grp.index)
        used = set()

        pos = [(i, round(a, 2)) for i, a in enumerate(amts) if a > AMOUNT_TOL]
        neg = [(i, round(a, 2)) for i, a in enumerate(amts) if a < -AMOUNT_TOL]

        if len(pos) == 0 or len(neg) == 0:
            return matched

        used_i = set()

        # === 1-to-1 ===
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

        # === 2-to-1 (2 pos = 1 neg) via pair-sum hash ===
        p_avail = [(i, a) for i, a in pos if i not in used_i]
        n_used_2to1 = {i for i, _ in neg if i in used_i}

        pair_map = defaultdict(list)
        for ai in range(len(p_avail)):
            ia, aa = p_avail[ai]
            for bi in range(ai + 1, len(p_avail)):
                ib, ab = p_avail[bi]
                pair_map[round(aa + ab, 2)].append((ia, ib))

        for ni, na in neg:
            if ni in used_i or ni in n_used_2to1: continue
            target = -na
            pairs = [p for p in pair_map.get(target, [])
                     if p[0] not in used_i and p[1] not in used_i]
            if pairs:
                ia, ib = pairs[0]
                used_i.update([ni, ia, ib])
                n_used_2to1.add(ni)
                matched.append([idxs[ia], idxs[ib], idxs[ni]])

        # === 1-to-2 (1 pos = 2 neg) via neg-pair-sum hash ===
        n_avail = [(i, a) for i, a in neg if i not in used_i]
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
    # Main mine
    # ------------------------------------------------------------------

    def _global_matches(self, df):
        """Run matching on all items (single big group) to find natural pairings."""
        amts = df['Amount in local currency'].values
        idxs = list(df.index)
        used = set()

        pos = [(i, round(a, 2)) for i, a in enumerate(amts) if a > AMOUNT_TOL]
        neg = [(i, round(a, 2)) for i, a in enumerate(amts) if a < -AMOUNT_TOL]
        if not pos or not neg:
            return []

        matched = []
        used_i = set()

        # 1-to-1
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

        # 2-to-1
        p_avail = [(i, a) for i, a in pos if i not in used_i]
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

        # 1-to-2
        n_avail = [(i, a) for i, a in neg if i not in used_i]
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

    def mine(self, df):
        df = self._add_text_clusters(df)
        all_rules = []

        for acct, grp in df.groupby('G/L Account'):
            if not (grp['Amount in local currency'].gt(AMOUNT_TOL).any()
                    and grp['Amount in local currency'].lt(-AMOUNT_TOL).any()):
                continue

            global_matches = self._global_matches(grp)
            if len(global_matches) < 2:
                continue

            for key_name, key_cols in self._candidates(grp):
                rule = self._evaluate(grp, key_name, key_cols, global_matches, account=acct)
                if rule:
                    all_rules.append(rule)

        all_rules.sort(key=lambda r: r.total_score, reverse=True)
        return all_rules


# ---------------------------------------------------------------------------
# Applicator — apply confirmed rules
# ---------------------------------------------------------------------------

class RuleApplicator:
    def __init__(self, df):
        self.df = df.copy()
        self._group_counter = 0

    def _next_id(self):
        self._group_counter += 1
        return f'G{self._group_counter:06d}'

    def _key_to_cols(self, key_str):
        m = {'profit_center':'Profit Center','assignment':'Assignment',
             'trading_partner':'Trading partner','reference':'Reference',
             'document_type':'Document Type','text':'__tc'}
        parts = key_str.split('+')
        cols = [m[p] for p in parts if p in m]
        return cols

    def apply(self, rule: MinedRule, miner: PatternMiner):
        df = self.df.copy()
        cols = self._key_to_cols(rule.group_keys)
        if not cols:
            return [], self.df

        # Add text cluster if needed
        if '__tc' in cols and '__tc' not in df.columns:
            if 'Text' in df.columns:
                df = miner._add_text_clusters(df)
            else:
                return [], self.df

        for c in cols:
            if c in df.columns:
                df[c] = df[c].fillna('__NULL__').astype(str)

        matched = []
        used = set()

        group_cols = ['G/L Account'] + cols
        for _, grp in df.groupby(group_cols):
            grp_matched = miner._match_within(grp)
            for g in grp_matched:
                idxs = g
                grp_result = MatchGroup(
                    group_id=self._next_id(),
                    rule=rule.group_keys,
                    confidence=rule.total_score,
                    item_ids=grp.loc[idxs, 'Item ID'].tolist() if 'Item ID' in grp.columns else idxs,
                    amount_sum=round(grp.loc[idxs, 'Amount in local currency'].sum(), 2),
                    account=rule.account,
                )
                matched.append(grp_result)
                used.update(idxs)

        remaining = df.drop(index=list(used), errors='ignore')
        self.df = remaining
        return matched, remaining


# ---------------------------------------------------------------------------
# Interactive pipeline
# ---------------------------------------------------------------------------

def run(df, top_n=10, auto_select=None):
    print("=" * 60)
    print("🔍 Finomaly Pattern Miner v2")
    print("  无监督 Group Key 挖掘 + 组内匹配")
    print("=" * 60)

    miner = PatternMiner()
    rules = miner.mine(df)

    print(f"\n📋 发现 {len(rules)} 条规则")
    if not rules:
        print("无可用规则")
        return [], df

    by_acct = defaultdict(list)
    for r in rules:
        by_acct[r.account].append(r)

    print(f"  涉及科目: {dict((k, len(v)) for k, v in by_acct.items())}")
    print(f"\n{'='*60}")
    print(f"📊 Top {min(top_n, len(rules))} 规则")
    print(f"{'='*60}")
    print(f"{'#':>3} {'科目':<12} {'Group Keys':<32} {'Score':>6} {'Match%':>6} {'Amt%':>6} {'ZSR':>6} {'Cpt':>5}")
    print("-" * 75)

    for i, r in enumerate(rules[:top_n]):
        print(f"{i+1:>3} {r.account:<12} {r.group_keys:<32} {r.total_score:>6.3f} "
              f"{r.match_rate:>6.3f} {r.amount_rate:>6.3f} {r.zero_sum_groups/max(r.total_groups,1):>6.3f} "
              f"{r.avg_compactness:>5.1f}")

    if auto_select is None:
        try:
            inp = input("\n📝 应用规则编号 (逗号分隔, q=退出): ")
        except (EOFError, KeyboardInterrupt):
            inp = 'q'
        if inp.strip().lower() == 'q':
            return rules, df
        selected = [int(x.strip()) - 1 for x in inp.split(',') if x.strip().isdigit()]
    else:
        selected = auto_select

    print(f"\n{'='*60}")
    print("🔄 应用规则...")
    print(f"{'='*60}")

    applicator = RuleApplicator(df)
    all_matched = []

    for idx in selected:
        if idx < 0 or idx >= len(rules):
            continue
        rule = rules[idx]
        matched, remaining = applicator.apply(rule, miner)
        all_matched.extend(matched)
        items = sum(len(g.item_ids) for g in matched)
        print(f"  ✅ {rule.group_keys:30s} → {len(matched):>4d} 组, {items:>4d} 条, "
              f"剩余 {len(remaining):>4d} 条")

    total = sum(len(g.item_ids) for g in all_matched)
    print(f"\n📊 本轮:")
    print(f"  清账组数: {len(all_matched)}")
    print(f"  已清账:   {total} 条")
    print(f"  未清账:   {len(remaining)} 条")
    if len(df) > 0:
        print(f"  覆盖率:   {total / len(df) * 100:.2f}%")

    return rules, remaining


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('-s', '--sheet', default='未清账条目')
    ap.add_argument('-o', '--output', default='mining_result.xlsx')
    ap.add_argument('-n', '--top-n', type=int, default=15)
    ap.add_argument('--auto', type=int, nargs='+', help='非交互模式')
    args = ap.parse_args()

    print(f"📂 读取: {args.input} [{args.sheet}]")
    df = pd.read_excel(args.input, sheet_name=args.sheet)
    df['G/L Account'] = df['G/L Account'].astype(str)
    df = df[df['Amount in local currency'].notna()]
    print(f"   条目数: {len(df)}")

    rules, remaining = run(df, top_n=args.top_n, auto_select=args.auto)

    # Output
    rule_rows = []
    for r in rules:
        rule_rows.append({
            'Account': r.account, 'Group Keys': r.group_keys,
            'Total Score': r.total_score, 'Match Rate': r.match_rate,
            'Amount Rate': r.amount_rate, 'Compactness': r.avg_compactness,
            'Zero Sum Groups': r.zero_sum_groups, 'Total Groups': r.total_groups,
            'Matched Items': r.matched_items, 'Total Items': r.total_items,
        })

    # Save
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
        remaining.to_excel(w, sheet_name='未清账条目', index=False)
        summary.to_excel(w, sheet_name='统计摘要', index=False)

    print(f"\n✅ 输出: {args.output}")
