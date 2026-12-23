import React, { useState } from "react";
import { Download, Printer, X, FileText, Check, Clock3 } from "lucide-react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import math from "remark-math";
import katex from "rehype-katex";
import "./research.css";

export type Citation = {
  evidence_id: string;
  doc_id: string;
  doc_title: string;
  spans: { page: number; text: string }[];
};
type Value = {
  metric: string;
  period: string;
  company: string;
  scope: string;
  value: string;
  unit: string;
};
type Fact = Value & { formula: string; refs: string[]; operands: Value[] };
export type EventData = {
  type: string;
  node?: string;
  tool?: string;
  title?: string;
  status?: string;
  tasks?: string[];
  route?: string;
  task?: string;
  elapsed?: number;
};
export type Run = {
  id: string;
  query: string;
  status: string;
  result?: {
    answer: string;
    status: string;
    resolved_query?: string;
    trace?: { route: string; steps: { node: string; elapsed_ms: number }[] };
    memory?: { trace: { levels: string[] } };
    citations?: Citation[];
    report?: {
      evidence: Record<string, Fact>;
      coverage: { metric: string; status: string }[];
    };
    tasks?: {
      task_id: string;
      title: string;
      status: string;
      latency_ms: number;
      events: string[];
      recovery?: { attempted: boolean };
      limitations: string[];
    }[];
  };
};
const states: Record<string, string> = {
  completed: "已完成",
  partial: "部分完成",
  cancelled: "已取消",
  failed: "失败",
  blocked: "前置条件不足",
  pending: "待执行",
  working: "进行中",
};
const tools: Record<string, string> = {
  search_documents: "搜索文档",
  retrieve: "检索证据",
  calculate_financial: "财务计算",
  chat: "生成分析",
  "finish:stop": "生成结束",
};
const seconds = (ms: number) => (ms / 1000).toFixed(1) + " 秒";
export function Timeline({
  row,
  events = [],
}: {
  row: Run;
  events?: EventData[];
}) {
  const tasks = row.result?.tasks;
  const starts = events.filter((e) => e.type === "task_started");
  const plan = events.find((e) => e.tasks)?.tasks || [];
  const entries =
    tasks?.map((t) => ({
      title: t.title,
      status: t.status,
      ms: t.latency_ms,
      logs: t.events,
      notes: t.limitations,
      extra: t.recovery?.attempted,
    })) ??
    plan.map((title) => {
      const start = starts.find((e) => e.title === title);
      const end =
        start &&
        events.find(
          (e) => e.type === "task_completed" && e.task === start.task,
        );
      return {
        title,
        status: end?.status || (start ? "working" : "pending"),
        ms: end?.elapsed,
        logs: [] as string[],
        notes: [] as string[],
        extra: false,
      };
    });
  if (!entries.length) return null;
  return (
    <section className="timeline">
      <b>研究进度</b>
      <small>
        {
          entries.filter((t) => !["pending", "working"].includes(t.status))
            .length
        }{" "}
        / {entries.length}
      </small>
      {entries.map((t, i) => (
        <details key={i}>
          <summary>
            <span>
              {t.status === "completed" ? <Check /> : <Clock3 />}
              {t.title}
            </span>
            <small>
              {states[t.status] || t.status} {t.ms != null && seconds(t.ms)}
            </small>
          </summary>
          {t.extra && <p>已触发补充检索</p>}
          {t.logs.length
            ? t.logs.map((x, k) => <div key={k}>{tools[x] || x}</div>)
            : "等待任务记录"}
          {t.notes.map((n) => (
            <p key={n}>{n}</p>
          ))}
        </details>
      ))}
    </section>
  );
}

export function Article({
  text,
  refs,
  onRef,
}: {
  text: string;
  refs: Citation[];
  onRef: (c: Citation) => void;
}) {
  const linked = text.replace(/\[([EG]\d+)\](?!\()/g, (m, id) =>
    refs.some((c) => c.evidence_id === id)
      ? "[" + id + "](#ref-" + id + ")"
      : m,
  );
  return (
    <Markdown
      remarkPlugins={[gfm, math]}
      rehypePlugins={[katex]}
      components={{
        img: () => null,
        a: ({ href, children }) => {
          const c = refs.find((c) => "#ref-" + c.evidence_id === href);
          return c ? (
            <button className="ref" onClick={() => onRef(c)}>
              {children}
            </button>
          ) : (
            <span>{children}</span>
          );
        },
      }}
    >
      {linked}
    </Markdown>
  );
}

export function Research({
  row,
  events,
  close,
  onRef,
}: {
  row: Run;
  events: EventData[];
  close: () => void;
  onRef: (c: Citation) => void;
}) {
  const d = row.result,
    report = d?.report;
  const [chart, show] = useState(true);
  const [width, resize] = useState(50);
  function drag(e: React.PointerEvent<HTMLDivElement>) {
    if (e.currentTarget.hasPointerCapture(e.pointerId))
      resize(Math.min(62, Math.max(39, 100 - (100 * e.clientX) / innerWidth)));
  }
  const refs = d?.citations || [];
  const facts = Object.values(report?.evidence || {}).filter(
    (f) =>
      f.value &&
      f.refs?.length &&
      f.refs.every((id) => refs.some((c) => c.evidence_id === id)) &&
      Number.isFinite(Number(f.value.replaceAll(",", ""))),
  );
  const groups = new Map<string, Fact[]>();
  for (const f of facts) {
    const key = [f.company, f.period, f.scope, f.unit].join(" · ");
    const list = groups.get(key) || [];
    if (!list.some((x) => x.metric === f.metric)) list.push(f);
    groups.set(key, list);
  }
  const series = [...groups]
    .filter(([, v]) => v.length >= 2 && v[0].unit.endsWith("元"))
    .sort((a, b) => b[1].length - a[1].length)[0];
  const gaps =
    report?.coverage.filter(
      (c) => !["verified", "recovered"].includes(c.status),
    ) || [];
  function download() {
    const url = URL.createObjectURL(
      new Blob([d!.answer], { type: "text/markdown;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "FinResearch-" + row.id.slice(0, 8) + ".md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  }
  return (
    <div
      className="research"
      style={{ "--split": width + "%" } as React.CSSProperties}
    >
      <div
        className="divider"
        title="拖动调整宽度，双击复位"
        onDoubleClick={() => resize(50)}
        onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
        onPointerMove={drag}
      />
      <div className="rbar line">
        <FileText />
        研究报告
        <div style={{ flex: 1 }} />
        {report && (
          <>
            <button title="导出 Markdown" onClick={download}>
              <Download />
              导出
            </button>
            <button title="打印或另存 PDF" onClick={() => window.print()}>
              <Printer />
            </button>
          </>
        )}
        <button title="关闭报告" onClick={close}>
          <X />
        </button>
      </div>
      <div className="paper answer">
        {!report ? (
          <>
            <h2>研究大纲</h2>
            <p>{row.query}</p>
            {events
              .find((e) => e.tasks)
              ?.tasks?.map((t, i) => (
                <p key={i}>
                  {i + 1}. {t}
                </p>
              ))}
            <Timeline events={events} row={row} />
            <small>各项研究完成并校验后，报告将在这里显示。</small>
          </>
        ) : (
          <>
            <div className="meta">
              {refs.length} 条证据　·　
              {d?.status === "partial" ? "部分完成" : "已生成"}
            </div>
            {gaps.length > 0 && (
              <p className="gap">
                证据不足　{gaps.map((g) => g.metric).join("、")}
              </p>
            )}
            {series && (
              <section className="chart">
                <button onClick={() => show(!chart)}>
                  {series[0]}　·　条长按绝对值　{chart ? "−" : "+"}
                </button>
                {chart &&
                  series[1].map((f) => {
                    const val = (a: Fact) =>
                      Number(a.value.replaceAll(",", ""));
                    const max = Math.max(
                      ...series[1].map((a) => Math.abs(val(a))),
                      1,
                    );
                    return (
                      <button
                        key={f.metric}
                        title="查看来源"
                        onClick={() =>
                          onRef(refs.find((c) => c.evidence_id === f.refs[0])!)
                        }
                      >
                        <span>{f.metric}</span>
                        <i>
                          <em
                            style={{
                              width: (Math.abs(val(f)) / max) * 100 + "%",
                              background: val(f) < 0 ? "#aaa" : "#333",
                            }}
                          />
                        </i>
                        <b>{f.value}</b>
                      </button>
                    );
                  })}
              </section>
            )}
            {facts
              .filter((f) => f.formula)
              .map((f, i) => (
                <details key={i}>
                  <summary>
                    {f.metric}　{f.value}
                    {f.unit}　·　计算依据
                  </summary>
                  {f.formula}
                  {f.operands.map((o, j) => (
                    <div key={j}>
                      {o.period} {o.metric}　{o.value}
                      {o.unit}
                    </div>
                  ))}
                  {f.refs.map((id) => (
                    <button
                      className="ref"
                      key={id}
                      onClick={() =>
                        onRef(refs.find((c) => c.evidence_id === id)!)
                      }
                    >
                      {id}
                    </button>
                  ))}
                </details>
              ))}
            <Article text={d!.answer} refs={refs} onRef={onRef} />
          </>
        )}
      </div>
    </div>
  );
}
