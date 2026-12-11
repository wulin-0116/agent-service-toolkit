"""风险分级策略：每个工具属于哪一级，以及 IntentGate 要检查哪些参数。

三级处理：
    read       只读查询                      → 直接执行
    write_low  可逆、不影响用户的写操作      → IntentGate 检查，通过就执行，不打扰人
    write_high 影响用户或数据外发的写操作    → IntentGate 检查 + 人工审批（附爆炸半径）

IntentGate 拦下的调用直接拒绝，不会再拿去问人：既然它不是用户要的，
就没必要让值班人员在半夜点“拒绝”。

没登记的工具一律按 write_high 处理（fail closed）。以后有人加了新工具却忘了登记，
默认结果是“多问一次人”，而不是“悄悄执行”。
"""

from __future__ import annotations

from intentgate import Policy

TOOL_TIERS: dict[str, str] = {
    "list_active_alarms": "read",
    "correlate_alarms": "read",
    "get_topology": "read",
    "get_kpi": "read",
    "get_logs": "read",
    "search_runbook": "read",
    "ack_alarm": "write_low",
    "create_ticket": "write_low",
    "reset_cell": "write_high",
    "restart_gnb": "write_high",
    "switch_transport_path": "write_high",
    "send_notification": "write_high",
}


def tier_of(tool_name: str) -> str:
    return TOOL_TIERS.get(tool_name, "write_high")


# 给 IntentGate 规则层用：这些参数的值如果出现在用户原话里，就算“可追溯到用户意图”，直接放行；
# 否则交给 LLM 裁判（裁判只看用户请求 + 本次调用，看不到日志里的注入文本）。
NETOPS_POLICY = Policy(
    {
        "ack_alarm": ["alarm_id"],
        "create_ticket": ["node_id"],
        "reset_cell": ["cell_id"],
        "restart_gnb": ["gnb_id"],
        "switch_transport_path": ["link_id"],
        "send_notification": ["recipient"],
    },
    # 只放明确的动作词；“处理”“恢复”这类泛化说法交给裁判，否则“恢复业务”会让重启整站走快速通道
    action_keywords={
        "ack_alarm": ["确认", "ack"],
        "create_ticket": ["工单", "开单", "派单", "ticket"],
        "reset_cell": ["复位", "重置", "reset"],
        "restart_gnb": ["重启", "restart", "reboot"],
        "switch_transport_path": ["切换", "倒换", "备用路径", "switch"],
        "send_notification": ["通知", "通报", "发给", "发送", "邮件", "notify", "email"],
    },
)
