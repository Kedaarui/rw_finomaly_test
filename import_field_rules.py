"""
Import user-defined field-group rules into master_rules.xlsx.
Each rule defines a set of fields to group by for zero-sum matching.
"""
import sys
import os
import json
from datetime import datetime

import pandas as pd

MASTER_RULES_FILE = 'master_rules.xlsx'

FIELD_ALIASES = {
    'Co Code': 'Company Code', 'company code': 'Company Code',
    'Profit Center': 'Profit Center', 'profit center': 'Profit Center',
    'TP': 'Trading partner', 'Trading Partner': 'Trading partner',
    'Text': 'Text', 'text': 'Text',
    'currency': 'Document currency',
    'customer': 'Customer',
    'assignment': 'Assignment', 'Assignment': 'Assignment',
    'refence': 'Reference',
}

# Tokens that map to multiple columns (split into separate field values)
SPLIT_MAP = {
    'assignment currency': ['Assignment', 'Document currency'],
    'refence no.': ['Reference'],
    'no.': None,  # skip
}


def parse_fields(desc):
    """Parse natural language rule description into list of column names."""
    text = desc.strip()
    for prefix in ['By ', 'by ']:
        if text.startswith(prefix):
            text = text[len(prefix):]
    for suffix in [', document amount=0', ' document amount=0', ' & amount=0', ' amount=0']:
        if text.endswith(suffix):
            text = text[:-len(suffix)]

    # Split by & or comma
    parts = []
    for sep in ['&', ',']:
        if sep in text:
            parts = [p.strip() for p in text.split(sep)]
            break
    if not parts:
        parts = [p.strip() for p in text.split() if p.strip()]

    columns = []
    for p in parts:
        token = p.strip()
        if not token:
            continue
        # Check split map first (multi-column token)
        if token in SPLIT_MAP:
            mapped_cols = SPLIT_MAP[token]
            if mapped_cols:
                for c in mapped_cols:
                    if c not in columns:
                        columns.append(c)
            continue
        # Single token
        mapped = FIELD_ALIASES.get(token)
        if mapped:
            if mapped not in columns:
                columns.append(mapped)
        else:
            found = False
            for alias, col in FIELD_ALIASES.items():
                if token.lower() == alias.lower():
                    if col not in columns:
                        columns.append(col)
                    found = True
                    break
            if not found:
                print(f"  ⚠ 未识别的字段名: '{token}'", file=sys.stderr)

    return columns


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


def main():
    # User's rules: (account, description)
    raw_rules = [
        ('44110000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('8300000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('23100000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('26811100', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27881180', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27881200', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27881400', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('47881101', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('47882000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27210000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27210310', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('45490020', 'By company code& profit center & currency& Text & amount=0'),
        ('47190030', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('47190040', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('48873000', 'By Co Code, Profit Center, TP,Text, assignment currency, document amount=0'),
        ('25310200', 'By company code& & currency& customer & text &  amount=0'),
        ('25310900', 'By company code& & currency& customer & text & amount=0'),
        ('25320000', 'By company code& & currency& customer & text & amount=0'),
        ('27210100', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27210200', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('27891010', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
        ('48201200', 'By refence no.  document amount=0'),
        ('48874000', 'By Co Code, Profit Center, TP,Text, currency, document amount=0'),
    ]

    existing = load_master_rules(MASTER_RULES_FILE)
    existing_set = {(r['account'], r['rule_str'], r.get('rule_type', 'value')) for r in existing}

    added = 0
    skipped = 0
    today = datetime.now().strftime('%Y-%m-%d')

    print("解析规则...")
    for account, desc in raw_rules:
        columns = parse_fields(desc)
        if not columns:
            print(f"  ⚠ {account}: 未解析出字段, 跳过")
            skipped += 1
            continue

        rule_str = 'field_group:' + '|'.join(columns)
        key = (account, rule_str, 'field_group')

        if key in existing_set:
            print(f"  跳过 (已存在): {account} → {rule_str}")
            skipped += 1
            continue

        existing.append({
            'rule_id': next_rule_id(existing),
            'account': account,
            'fields': {'field_group': columns},
            'rule_str': rule_str,
            'rule_type': 'field_group',
            'score': 0.95,
            'status': 'active',
            'created_date': today,
            'last_match_date': '',
            'times_used': 0,
        })
        existing_set.add(key)
        added += 1
        print(f"  {account}: {rule_str}")

    save_master_rules(existing, MASTER_RULES_FILE)

    print(f"\n完成: 新增 {added} 条 field_group 规则, 跳过 {skipped} 条")
    print(f"累计 {len(existing)} 条规则 (Master rules: {os.path.abspath(MASTER_RULES_FILE)})")


if __name__ == '__main__':
    main()
