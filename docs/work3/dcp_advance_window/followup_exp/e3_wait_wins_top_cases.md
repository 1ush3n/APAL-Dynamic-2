# 开放母工艺等待收益反例

双续策确认等待占优 0 个根。

## 单续策等待收益 · 680/nominal/75

公开触发证据 `{'event_types': ['TASK_FINISH', 'TASK_START'], 'W1': {'candidate': '0_511', 'release': '0_445'}, 'W2': None, 'W3': None}`。该根在两套续策下方向不同。

- C43 的等待 ΔJ=0.000000000，优劣由该续策下的对照决定。
  - WAIT 首步 `{'branch': 2}`，J=1.306218950，离线 310.134422 小时，后移 8 次。
  - DISPATCH-Policy 首步 `{'task_key': '0_500', 'branch': 0, 'team': [10, 22], 'align': 0}`，J=1.306218950，离线 310.134422 小时，后移 8 次。
  - DISPATCH-Tight 首步 `{'task_key': '0_703', 'branch': 0, 'team': [12, 82], 'align': 0}`，J=1.306218950，离线 310.134422 小时，后移 8 次。
- C43 首个不同的转站周期及放行约束 `{'cycle': None, 'wait_action_clock': 44.464631105394474, 'dispatch_action_clock': 42.72885189157859}`。
- C42 的等待 ΔJ=-0.090822523，优劣由该续策下的对照决定。
  - WAIT 首步 `{'branch': 2}`，J=2.392656400，离线 362.099954 小时，后移 14 次。
  - DISPATCH-Policy 首步 `{'task_key': '0_500', 'branch': 0, 'team': [10, 22], 'align': 0}`，J=2.483485608，离线 356.265810 小时，后移 15 次。
  - DISPATCH-Tight 首步 `{'task_key': '0_703', 'branch': 0, 'team': [12, 82], 'align': 0}`，J=2.483478923，离线 356.265810 小时，后移 15 次。
- C42 首个不同的转站周期及放行约束 `{'cycle': 2, 'wait_action_clock': 44.464631105394474, 'dispatch_action_clock': 42.72885189157859, 'WAIT': {'transfer': 87.29016159737404, 'ready': {'0': 85.45770378315721, '1': 87.29016159737404}, 'controlling_tasks': ['0_449']}, 'DISPATCH': {'transfer': 85.45770378315721, 'ready': {'1': 83.62573881265162, '0': 85.45770378315721}, 'controlling_tasks': ['1_583']}}`。

## 筛选漏斗

- 680/nominal · {'dispatch_and_wait': 240, 'D': 7, 'W': 171}
- 680/release_cap1 · {'dispatch_and_wait': 240, 'W': 168, 'D': 3}
- 3182/nominal · {'dispatch_and_wait': 282, 'D': 11, 'W': 159}
- 3182/release_cap1 · {'dispatch_and_wait': 282, 'W': 152, 'D': 7}

共享同一母场景的不同根和容量条件按同一母工艺解读。
