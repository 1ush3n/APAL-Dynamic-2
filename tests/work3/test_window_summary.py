"""派工窗口摘要的物理定义及公开事件边界。"""

from types import SimpleNamespace

from apal.envs.work3.event_queue import EventType
from apal.envs.work3.window_summary import public_next_events, window_values


def test_slack_and_wait_crossing() -> None:
    values = window_values(now=23.092809845918104, next_time=24.385317853166402,
                           floor=31.63229103451186, end=31.271082398893334,
                           duration=8.178272552975228, h0=292.5726004548256)
    assert abs(values[0] * 292.5726004548256 - 0.3612086356) < 1e-9
    assert values[2:] == (1.0, 0.0)


def test_private_disturbance_never_defines_the_next_visible_event() -> None:
    class PrivateEvent:
        event_type = EventType.DISTURBANCE

        @property
        def timestamp(self) -> float:
            raise AssertionError("未来扰动时刻不可读取")

    finish = SimpleNamespace(event_type=EventType.TASK_FINISH, timestamp=7.0)
    queue = SimpleNamespace(_heap=[PrivateEvent(), finish], _is_event_valid=lambda _: True)
    assert public_next_events(queue, 5.0, 1e-5) == (finish,)
