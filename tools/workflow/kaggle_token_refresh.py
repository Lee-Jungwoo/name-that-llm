#!/usr/bin/env python3
"""Kaggle OAuth access token을 만료 전에 미리 갱신합니다 (12-08 v18-H8 워커가 찾은 30분 구멍 막기).

kagglesdk 2.2.5는 "만료 시각 < 지금 − 30분"일 때만 갱신해서, 12시간짜리 access token이 만료된 뒤
30분 동안 모든 kaggle 명령이 "Authentication required"로 실패합니다. 이 스크립트를 오케스트레이터
30분 점검에서 돌리면 만료 1시간 안일 때 미리 갱신합니다.

- ~/.kaggle/credentials.json을 같은 폴더 credentials.json.bak(권한 600)으로 백업한 뒤 갱신.
- 토큰 값은 출력하지 않습니다. "만료 시각 before → after" 한 줄만.
- 갱신이 필요 없으면 그 사실만 한 줄. 실패하면 종료 코드 1(백업에서 되돌림).

사용: .venv/bin/python -I tools/workflow/kaggle_token_refresh.py [--within-min 60] [--check]
  --check : 갱신하지 않고 남은 시간만 출력
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone

CRED = os.path.expanduser("~/.kaggle/credentials.json")
BAK = CRED + ".bak"


def expiry():
    with open(CRED, encoding="utf-8") as f:
        v = json.load(f).get("access_token_expiration") or ""
    return datetime.fromisoformat(v) if v else None


def fmt(t):
    if t is None:
        return "(없음)"
    return t.astimezone(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--within-min", type=float, default=60.0, help="만료까지 이 분 수 안이면 갱신 (기본 60)")
    ap.add_argument("--check", action="store_true", help="갱신하지 않고 상태만 출력")
    a = ap.parse_args()

    if not os.path.exists(CRED):
        print(f"[kaggle_token_refresh] 실패: {CRED} 없음")
        return 1
    try:
        before = expiry()
    except Exception as e:  # noqa
        print(f"[kaggle_token_refresh] 실패: credentials.json을 읽지 못함 ({type(e).__name__})")
        return 1
    now = datetime.now(timezone.utc)
    left_min = (before - now).total_seconds() / 60 if before else -1e9
    if a.check or left_min > a.within_min:
        print(f"[kaggle_token_refresh] 갱신 안 함: 만료 {fmt(before)} (남은 {left_min:.0f}분, 기준 {a.within_min:.0f}분)")
        return 0

    shutil.copy2(CRED, BAK)
    os.chmod(BAK, 0o600)
    try:
        from kagglesdk.kaggle_client import KaggleClient
        from kagglesdk.kaggle_creds import KaggleCredentials
        creds = KaggleCredentials.load(KaggleClient())
        if creds is None:
            raise RuntimeError("refresh token 없음")
        creds.refresh_access_token()  # 기본 경로(~/.kaggle/credentials.json)에 저장, 권한 600
        after = expiry()
        if after is None or after <= now:
            raise RuntimeError("갱신 뒤 만료 시각이 지금보다 이름")
    except Exception as e:  # noqa
        shutil.copy2(BAK, CRED)
        os.chmod(CRED, 0o600)
        print(f"[kaggle_token_refresh] 실패: {type(e).__name__} — 백업에서 되돌림 (만료 {fmt(before)})")
        return 1
    print(f"[kaggle_token_refresh] 갱신함: 만료 {fmt(before)} → {fmt(after)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
