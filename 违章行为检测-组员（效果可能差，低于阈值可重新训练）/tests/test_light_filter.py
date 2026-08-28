"""信号灯外形/位置过滤单元测试。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.violation.engine import _is_light_like  # noqa: E402


def test_reject_large_billboard():
    # 大面积红色广告牌（面积占比 > 2%）应被排除
    assert not _is_light_like((0, 0, 400, 300), 1000 * 1000, 0.02, 0.3, 4.0, 1000, 0.6)


def test_reject_low_red_sign():
    # 画面底部（中心 y > 0.6H）的红色牌子应被排除
    assert not _is_light_like((500, 800, 520, 830), 1000 * 1000, 0.02, 0.3, 4.0, 1000, 0.6)


def test_accept_plausible_light():
    # 画面中上部的小型灯框应通过
    assert _is_light_like((480, 50, 520, 100), 1000 * 1000, 0.02, 0.3, 4.0, 1000, 0.6)


if __name__ == "__main__":
    test_reject_large_billboard()
    test_reject_low_red_sign()
    test_accept_plausible_light()
    print("test_light_filter OK")
