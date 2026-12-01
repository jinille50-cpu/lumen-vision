"""Savitzky-Golay 1차/2차 미분을 큐브 전체 픽셀의 스펙트럼 축에 한 번에 적용 (B-099).

SG 필터는 선형이라 스펙트럼 y (밴드 B개)에 대해 결과 = A @ y 로 쓸 수 있다(A: B×B 행렬).
A 는 scipy savgol_filter 를 단위 행렬에 적용해 만든다 → 가장자리 처리(mode="interp")까지
scipy 와 똑같다. 그다음은 (B, B) @ (B, 픽셀) 행렬 곱 한 번이라 CPU/GPU 모두 빠르다.
x 간격은 밴드 1칸 = 1 (파장 단위가 아니라 밴드 번호 기준).
"""
from __future__ import annotations

import numpy as np

from .baseline import run_blocks


def check_params(n_bands: int, order: int, window: int, poly: int) -> str:
    """설정이 맞으면 "", 틀리면 이유 글자."""
    if order not in (1, 2):
        return "미분 차수는 1 또는 2"
    if window % 2 == 0 or window < 3:
        return "윈도우는 3 이상 홀수"
    if window > n_bands:
        return f"윈도우({window})가 밴드 수({n_bands})보다 큽니다"
    if poly < order:
        return f"다항 차수는 미분 차수({order}) 이상이어야 합니다"
    if poly >= window:
        return "다항 차수는 윈도우보다 작아야 합니다"
    return ""


def sg_matrix(n_bands: int, order: int, window: int, poly: int) -> np.ndarray:
    """(B, B) 행렬 A: A @ y == savgol_filter(y, window, poly, deriv=order)."""
    from scipy.signal import savgol_filter

    # 단위 행렬의 j번째 열(밴드 j만 1)에 필터를 적용한 결과가 A의 j번째 열
    return savgol_filter(np.eye(n_bands), window, poly, deriv=order, axis=0)


# 스펙트럼 그래프용 필터 (B-107). 번호가 ViewPanel 선택 상자 순서와 같다
FILTERS = ["필터 없음", "Savitzky-Golay", "Moving Average"]


def fit_window(window: int, n_bands: int) -> int:
    """윈도우를 홀수로 맞추고(짝수면 +1) 밴드 수 이하의 가장 큰 홀수로 제한한다."""
    w = int(window) | 1                      # | 1: 마지막 비트를 1로 → 짝수면 +1, 홀수는 그대로
    top = n_bands if n_bands % 2 else n_bands - 1
    return max(1, min(w, top))


def smooth_spectrum(y: np.ndarray, kind: int, window: int, poly: int = 2) -> np.ndarray:
    """1차원 스펙트럼 y에 필터를 적용한다. kind: 0 없음 / 1 SG / 2 Moving Average.

    윈도우는 fit_window로 보정, SG 다항 차수는 윈도우보다 작게 제한. 윈도우가 1이면 그대로.
    """
    if kind == 0:
        return y
    y = np.asarray(y, dtype=np.float64)
    w = fit_window(window, y.shape[0])
    if w < 2:
        return y
    if kind == 1:
        from scipy.signal import savgol_filter

        # sg_matrix와 같은 scipy 함수를 deriv=0(평활화)으로 직접 부름 → 가장자리(mode="interp")도 미분과 같음.
        # 스펙트럼 하나라 B×B 행렬을 만들 필요가 없어 마우스 이동마다 불러도 가볍다
        p = min(max(int(poly), 0), w - 1)
        return savgol_filter(y, w, p)
    from scipy.ndimage import uniform_filter1d

    # 가장자리는 끝 값을 반복해 채운 뒤 평균 (MATLAB movmean과 달리 창 크기가 줄지 않음)
    return uniform_filter1d(y, w, mode="nearest")


def invert_spectrum(y: np.ndarray) -> np.ndarray:
    """강도 반전 (B-108): 스펙트럼마다 y' = max + min − y. 봉우리 ↔ 골이 뒤집히고 값 범위는 그대로.

    y가 (B,)면 스펙트럼 하나, (N, B)면 행마다 따로 그 행의 max/min을 쓴다 (axis=-1: 마지막 축 = 밴드).
    NaN은 무시하고 max/min을 구한다.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return y
    # keepdims=True: (N, 1) 모양으로 남겨 (N, B)와 바로 계산되게 함 (MATLAB의 max(y,[],2)와 같은 모양)
    hi = np.nanmax(y, axis=-1, keepdims=True)
    lo = np.nanmin(y, axis=-1, keepdims=True)
    return hi + lo - y


def derivative_cube(data: np.ndarray, order: int = 1, window: int = 11, poly: int = 3,
                    device: str = "auto", progress=None) -> tuple[np.ndarray, str]:
    """(H, W, B) 큐브의 모든 픽셀 스펙트럼에 SG 미분을 적용해 (H, W, B) float32 로 돌려준다.

    반환: (결과, 실제 쓴 장치 이름)
    """
    err = check_params(data.shape[2], order, window, poly)
    if err:
        raise ValueError(err)
    A = sg_matrix(data.shape[2], order, window, poly)

    def make_fn(xp, dev):
        if xp is np:
            return lambda Y: A @ Y
        At = xp.tensor(A, dtype=xp.float64, device=dev)
        return lambda Y: At @ Y

    return run_blocks(data, make_fn, device, progress)
