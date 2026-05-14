from __future__ import annotations

import html
import json
from pathlib import Path


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt_time(seconds: float | int | None) -> str:
    if seconds is None:
        return "-"
    seconds = float(seconds)
    minutes = int(seconds // 60)
    sec = seconds - minutes * 60
    return f"{minutes:02d}:{sec:05.2f}"


def pct(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.1f}%"


def _bar(value: float | int | None, kind: str = "neutral") -> str:
    if value is None:
        value = 0
    value = max(0.0, min(1.0, float(value)))
    return (
        f'<div class="bar {kind}"><span style="width:{value * 100:.1f}%"></span>'
        f'<strong>{value * 100:.1f}%</strong></div>'
    )


def _media_link(label: str, url: str | None) -> str:
    if not url:
        return "-"
    safe_label = html.escape(label)
    safe_url = html.escape(url)
    return f'<a href="{safe_url}" target="_blank" rel="noreferrer">{safe_label}</a>'


def _violation_events(report: dict) -> list[dict]:
    events = []
    for segment in report.get("segments", []):
        if segment["static"]["hit_frame_count"] > 0:
            events.append(
                {
                    "id": f"{segment['clip_id']}:smoking",
                    "index": len(events) + 1,
                    "kind": "smoking",
                    "label": "抽烟",
                    "segment": segment,
                }
            )
        if segment["coarse"]["is_violation_candidate"] or segment.get("fine"):
            events.append(
                {
                    "id": f"{segment['clip_id']}:conflict",
                    "index": len(events) + 1,
                    "kind": "conflict",
                    "label": "肢体冲突",
                    "segment": segment,
                }
            )
    return events


def _behavior_name(event: dict) -> str:
    return f"违规行为 {event['index']}"


def _behavior_confidence(event: dict) -> float:
    segment = event["segment"]
    if event["kind"] == "conflict":
        return float(segment["coarse"]["scores"].get("fight", 0) or 0)
    return float(segment["static"].get("max_confidence") or 0)


def _event_time_label(event: dict) -> str:
    segment = event["segment"]
    if event["kind"] == "smoking":
        hit_frames = segment["static"].get("hit_frames") or []
        timestamp = hit_frames[0].get("timestamp_sec") if hit_frames else segment["start_sec"]
        return fmt_time(timestamp)
    return f"{fmt_time(segment['start_sec'])} - {fmt_time(segment['end_sec'])}"


VIOLATION_ACTION_LABELS = {
    "fight/hit (a person)": "打斗/击打",
    "grab (a person)": "抓拽",
    "push (another person)": "推搡",
}


def _fine_violation_actions(segment: dict) -> list[dict]:
    fine = segment.get("fine") or {}
    by_label = {}
    for item in fine.get("top_labels") or []:
        mapped = VIOLATION_ACTION_LABELS.get(item.get("label"))
        score = float(item.get("score") or 0)
        if not mapped or score < 0.4:
            continue
        current = by_label.get(mapped)
        if current is None or score > current["score"]:
            by_label[mapped] = {"label": mapped, "score": score}
    return sorted(by_label.values(), key=lambda item: item["score"], reverse=True)


def _fine_status(event: dict) -> str:
    segment = event["segment"]
    if event["kind"] != "conflict":
        return "无需复核"
    if not segment["coarse"]["is_violation_candidate"]:
        return "无需复核"
    if segment.get("fine"):
        return "已完成"
    return "待复核"


def generate_report_html(report: dict, output_path: Path) -> None:
    summary = report["summary"]
    risk = report["risk_stats"]
    thresholds = report["thresholds"]
    events = _violation_events(report)

    rows = []
    for event in events:
        segment = event["segment"]
        actions = _fine_violation_actions(segment) if event["kind"] == "conflict" else []
        if event["kind"] != "conflict":
            action_text = "-"
        elif actions:
            action_text = "，".join(f"{item['label']}({item['score']:.2f})" for item in actions)
        elif segment.get("fine"):
            action_text = "未发现高置信违规动作"
        else:
            action_text = "尚未精细复核"
        rows.append(
            "<tr>"
            f"<td>{html.escape(_behavior_name(event))}</td>"
            f"<td>{html.escape(event['label'])}</td>"
            f"<td>{_event_time_label(event)}</td>"
            f"<td>{_bar(_behavior_confidence(event), 'danger')}</td>"
            f"<td>已完成</td>"
            f"<td>{html.escape(_fine_status(event))}</td>"
            f"<td>{_media_link('复核视频', (segment.get('fine') or {}).get('output_video_url'))}</td>"
            f"<td>{html.escape(action_text)}</td>"
            "</tr>"
        )

    timeline = []
    duration = max(float(summary.get("duration_sec") or 1), 1.0)
    for event in events:
        segment = event["segment"]
        left = float(segment["start_sec"]) / duration * 100
        width = max((float(segment["end_sec"]) - float(segment["start_sec"])) / duration * 100, 0.5)
        classes = ["tick"]
        if event["kind"] == "conflict":
            classes.append("high")
        else:
            classes.append("medium")
        title = html.escape(
            f"{_behavior_name(event)} {event['label']} {fmt_time(segment['start_sec'])}-{fmt_time(segment['end_sec'])} "
            f"置信度={_behavior_confidence(event):.3f}"
        )
        timeline.append(
            f'<span class="{" ".join(classes)}" style="left:{left:.2f}%;width:{width:.2f}%" title="{title}"></span>'
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>执法记录仪违规动作检测报告</title>
  <style>
    body {{ margin: 0; font-family: Arial, "Microsoft YaHei", sans-serif; color: #172026; background: #f5f7f9; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    h1 {{ font-size: 28px; margin: 0 0 8px; }}
    h2 {{ font-size: 18px; margin: 28px 0 12px; }}
    .muted {{ color: #64707d; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .card {{ background: #fff; border: 1px solid #dce3ea; border-radius: 8px; padding: 16px; }}
    .metric {{ font-size: 26px; font-weight: 700; margin-top: 6px; }}
    .timeline {{ position: relative; height: 42px; background: #e9eef3; border-radius: 6px; overflow: hidden; }}
    .tick {{ position: absolute; top: 0; bottom: 0; background: #9aa9b7; opacity: .72; border-right: 1px solid #fff; }}
    .tick.low {{ background: #9aa9b7; }}
    .tick.medium {{ background: #e8a317; }}
    .tick.high {{ background: #d64545; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dce3ea; border-radius: 8px; overflow: hidden; }}
    th, td {{ padding: 10px; border-bottom: 1px solid #e7edf2; text-align: center; vertical-align: middle; font-size: 13px; }}
    th {{ background: #edf2f6; color: #304050; }}
    .bar {{ min-width: 120px; height: 18px; border-radius: 999px; background: #e5ebf0; position: relative; overflow: hidden; }}
    .bar span {{ display: block; height: 100%; background: #d64545; }}
    .bar strong {{ position: absolute; inset: 0; text-align: center; font-size: 11px; line-height: 18px; color: #172026; }}
    .frames {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }}
    figure {{ margin: 0; background: #fff; border: 1px solid #dce3ea; border-radius: 8px; overflow: hidden; }}
    figure img {{ width: 100%; display: block; }}
    figcaption {{ padding: 8px; font-size: 12px; color: #52606d; }}
    a {{ color: #0b66c3; }}
  </style>
</head>
<body>
<main>
  <h1>执法记录仪违规动作检测报告</h1>
  <div class="muted">{html.escape(summary['source_name'])} · {fmt_time(summary['duration_sec'])} · {summary['width']}x{summary['height']} · {summary['fps']:.2f} FPS</div>

  <h2>风险概览</h2>
  <section class="grid">
    <div class="card"><div class="muted">风险行为数量</div><div class="metric">{len(events)}</div></div>
    <div class="card"><div class="muted">抽烟风险</div><div class="metric">{risk['static_smoking_segments']}</div></div>
    <div class="card"><div class="muted">动态违规风险</div><div class="metric">{risk['dynamic_candidate_segments']}</div></div>
    <div class="card"><div class="muted">已精细复核</div><div class="metric">{risk['fine_reviewed_segments']}</div></div>
  </section>

  <h2>阈值配置</h2>
  <section class="card">
    静态抽烟置信度阈值：{thresholds['static_conf']}；动态违规复核阈值：{thresholds['coarse_fight']}；处理窗口：{thresholds['clip_seconds']} 秒，重叠 {thresholds['clip_overlap_seconds']} 秒。
  </section>

  <h2>时间线</h2>
  <div class="timeline">{''.join(timeline)}</div>

  <h2>违规行为</h2>
  <table>
    <thead><tr><th>序号</th><th>违规行为</th><th>时间</th><th>置信度</th><th>初筛状态</th><th>精细复核状态</th><th>复核视频</th><th>复核违规动作</th></tr></thead>
    <tbody>{''.join(rows) if rows else '<tr><td colspan="8">未发现达到阈值的违规行为</td></tr>'}</tbody>
  </table>
</main>
</body>
</html>
"""
    output_path.write_text(html_text, encoding="utf-8")
