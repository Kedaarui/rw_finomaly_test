"""
Import Review — 读取人工审核后的 Excel，将 approved 规则导入 master_rules.xlsx

一条规则一行，直接审核「规则字符串」列：
  规则ID    科目      规则字符串                                          Score  审核状态
  ML-001  25320000  profit_center=PDF-CB228|trading_partner=00488D      0.436  approved

运行: python import_review.py mining_result.xlsx
"""

import sys
import os
import json
import argparse
from datetime import datetime

import pandas as pd

MASTER_RULES_FILE = 'master_rules.xlsx'


def load_master_rules(path=MASTER_RULES_FILE):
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
            'rule_type': str(row.get('Rule Type', 'value')),
            'score': float(row.get('Score', 0)),
            'status': str(row.get('Status', 'active')),
            'created_date': str(row.get('Created Date', '')),
            'last_match_date': str(row.get('Last Match Date', '')),
            'times_used': int(row.get('Times Used', 0)),
        })
    return rules


def save_master_rules(rules, path=MASTER_RULES_FILE):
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


def next_rule_id(existing_rules):
    ids = [r['rule_id'] for r in existing_rules if r['rule_id'].startswith('MR-')]
    nums = [int(i.split('-')[1]) for i in ids if i.count('-') == 1]
    return f"MR-{max(nums) + 1:03d}" if nums else "MR-001"


def parse_rule_str(rule_str):
    """把 'profit_center=PDF-CB228|trading_partner=00488D' 解析成 fields dict。"""
    fields = {}
    for part in rule_str.split('|'):
        if '=' in part:
            k, v = part.split('=', 1)
            fields[k.strip()] = v.strip()
    return fields


def main():
    ap = argparse.ArgumentParser(
        description='导入人工审核结果到 master_rules.xlsx')
    ap.add_argument('review_file', help='挖掘结果 Excel 文件路径 (含 "待审核规则" sheet)')
    ap.add_argument('--master', default=MASTER_RULES_FILE,
                    help='Master rules 输出路径')
    ap.add_argument('--sheet', default='待审核规则',
                    help='审核 sheet 名称')
    args = ap.parse_args()

    # 1. 读取审核数据
    review_df = pd.read_excel(args.review_file, sheet_name=args.sheet)
    if review_df.empty:
        print("审核 sheet 为空, 无需导入")
        return

    required = {'规则ID', '科目', '规则字符串', '审核状态'}
    missing = required - set(review_df.columns)
    if missing:
        print(f"错误: 审核 sheet 缺少列: {missing}")
        sys.exit(1)

    status_col = '审核状态'
    score_col = 'Score'

    # 2. 筛选 approved 的规则
    approved = review_df[review_df[status_col].str.lower().isin(['approved', '是', 'yes', 'true', '1'])]
    if approved.empty:
        print("没有 approved 的规则")
        return

    new_rules = []
    for _, row in approved.iterrows():
        rule_str = str(row['规则字符串']).strip()
        new_rules.append({
            'account': str(row['科目']).strip(),
            'rule_str': rule_str,
            'fields': parse_rule_str(rule_str),
            'score': float(row[score_col]) if score_col in row and pd.notna(row[score_col]) else 0,
        })
        print(f"  {row['规则ID']}: {row['科目']} → {rule_str}")

    # 3. 合并到 master_rules
    existing = load_master_rules(args.master)
    existing_set = {(r['account'], r['rule_str']) for r in existing}

    added = 0
    skipped = 0
    today = datetime.now().strftime('%Y-%m-%d')
    for nr in new_rules:
        key = (nr['account'], nr['rule_str'])
        if key in existing_set:
            print(f"  跳过 (已存在): {nr['account']} → {nr['rule_str']}")
            skipped += 1
            continue
        existing.append({
            'rule_id': next_rule_id(existing),
            'account': nr['account'],
            'fields': nr['fields'],
            'rule_str': nr['rule_str'],
            'score': nr['score'],
            'status': 'active',
            'created_date': today,
            'last_match_date': '',
            'times_used': 0,
        })
        existing_set.add(key)
        added += 1

    save_master_rules(existing, args.master)

    print(f"\n完成: 新增 {added} 条, 跳过 {skipped} 条, "
          f"累计 {len(existing)} 条")
    print(f"Master rules 已保存: {os.path.abspath(args.master)}")


if __name__ == '__main__':
    main()
