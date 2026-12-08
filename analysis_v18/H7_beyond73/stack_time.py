"""v18-H7 (가)(나): 공개 0.730 스택(V22) 셀별 시간 모형과 C′ 시간 규칙(design 4.2) 셈. 추정만(채점 실행 로그는 볼 수 없음).

재료
- 판독기 패스 수: V22 셀 25 MODELS + infer.py l24_predict (어댑터마다 test 전체 한 번, gauss > 0이면 마지막 어댑터로 train 2,699행 한 번 더).
  q14v5 어댑터 6(fold 5 + 전체), q8v5 6, ll8v5 6, n14b_clean 2(OQ4·N14B), q25_14 1, deb 1.
- 속도(행당 초): 14B 앞 27층 = 우리 H11 fp16 두 장 실측 0.3152(h6_h11.py h2_s_per_row). 공개 경로(bs 8, 두 GPU pipelined)는 이보다
  빠를 수 있어 0.5배(가정 b)도 함께 셈. Qwen2.5-14B 앞 32층은 층당 매개변수가 작아(추정 317M vs 372M) 14B-27층 한 패스와 같다고 봄.
  8B 앞 24층 dp 두 벌: H9 8B 18층 0.121 s/행·장 × 24/18 / 2장 = 0.081. DeBERTa-v3-large fp32 bs 32: 0.01(추정).
- 모델 읽기: 14B fp16 약 28GB·8B 16GB를 /kaggle/input에서 → 판독기 하나에 0.05 ~ 0.1h(추정).
- GSQ-27B: 시작 마감 = 시작 + 4.5h, 상한 5400초. native Q8: 마감 7.0h. V1: 마감 8.8h, coverage.py 셈.
- 제약(실측): H39 사본 채점 실행(같은 계열 v34) 제출 → 완료 확인 ≤ 7시간 31분(10분 간격 확인, 대기 포함).
"""
N_TRAIN = 2699
S14 = 0.3152
S8 = 0.121 * 24 / 18 / 2
SDEB = 0.01
LOAD = 0.08 * 3600

PASSES = {  # 이름: (종류, test 패스 수, train 패스 수)
    "q14v5": ("14", 6, 1), "q8v5": ("8", 6, 1), "ll8v5": ("8", 6, 0), "n14b_clean": ("14", 2, 0), "q25_14": ("14", 1, 0), "deb": ("deb", 1, 0)}


def member_s(kind, nt, ntr, n, speed):
    s = {"14": S14 * speed, "8": S8 * speed, "deb": SDEB}[kind]
    return LOAD + s * (nt * n + ntr * N_TRAIN)


def main():
    print("### v18-H7 공개 스택 시간 모형 (추정)")
    for n in (4000, 6000):
        for tag, speed in (("a: 우리 실측 속도", 1.0), ("b: 공개 경로 2배 빠름", 0.5)):
            t = {k: member_s(*v, n=n, speed=speed) for k, v in PASSES.items()}
            tot = sum(t.values()) + 0.15 * 3600   # setup(셀 7: prefit 풀기, Llama 16GB 복사, DeBERTa 복사, Open Pool) 추정
            print(f"\nN {n} | {tag}")
            for k, v in t.items():
                print(f"   {k:11s} {v / 3600:5.2f} h")
            print(f"   setup+판독기 합 {tot / 3600:5.2f} h → GSQ 시작 마감 4.5h {'안' if tot / 3600 <= 4.5 else '넘음(GSQ 건너뜀)'}")
            freed = t["q25_14"] + t["deb"]
            h11_1 = LOAD + 540 * S14 + n * S14 + 40     # h6_h11.py: 모델 빌드 + fold 0 검증 540행 + test 1 fold
            for k in (1, 2, 3):
                h11 = h11_1 + (k - 1) * (n * S14 + 40)
                d = (h11 - freed) / 3600
                print(f"   C′ H11 fold {k}: {h11 / 3600:4.2f} h − 뺀 q25_14·deb {freed / 3600:4.2f} h = Stage 1 끝 {d:+.2f} h → 규칙(≤ +0.25h) {'통과' if d <= 0.25 else '넘음'}")
    print("### stack_time 끝")


if __name__ == "__main__":
    main()
