"""Explicit demonstration rules, independent of the ML classifier."""


CATEGORY_TO_GROUP = {
    "Access": "IAM",
    "Collaboration": "Collaboration Support",
    "Email": "Messaging Support",
    "Hardware": "Workplace Support",
    "Network": "Network Support",
    "Printing": "Workplace Support",
    "Security": "Security Operations",
    "Software": "Application Support",
    "VPN": "Remote Access",
}
DEFAULT_GROUP = "Service Desk"


def route_incident(category: str) -> str:
    """Choose one group by course-project policy, not by the CSV group label."""
    return CATEGORY_TO_GROUP.get(category, DEFAULT_GROUP)
