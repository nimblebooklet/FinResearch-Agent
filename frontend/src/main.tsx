import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  PanelLeft,
  SquarePen,
  Database,
  Brain,
  FileText,
  ArrowUp,
  ArrowUpRight,
  ChevronDown,
  ChartNoAxesCombined,
  Layers3,
  Square,
  Check,
  Copy,
  BookOpen,
  Ellipsis,
  LayoutList,
  Search,
  LoaderCircle,
  X,
  Sparkles,
  Zap,
  Telescope,
  History,
  RefreshCw,
} from "lucide-react";
import {
  Research,
  Timeline,
  Article,
  type Run,
  type Citation,
  type EventData,
} from "./Research";
import "katex/dist/katex.min.css";
import "./style.css";
import "./library.css";
import { LibraryPanel, Source, api } from "./Library";

type Session = { id: string; title: string };
const modes = { auto: "自动模式", fast: "快速问答", deep: "深度研究" };
const icons = { auto: Sparkles, fast: Zap, deep: Telescope };
const labels: Record<string, string> = {
  supervisor: "识别研究意图",
  research_plan: "制定研究计划",
  executor: "执行研究任务",
  verify: "校验证据",
  rag: "检索财报",
  write_report: "撰写研究报告",
  verify_report: "核对研究报告",
  chat: "组织回答",
  plan: "规划工具调用",
  tools: "调用工具",
};
const ideas = [
  {
    title: "财务指标查询",
    Icon: Search,
    text: "贵州茅台 2024 年的营业收入是多少？",
    mode: "fast",
  },
  {
    title: "同比变化分析",
    Icon: ChartNoAxesCombined,
    text: "中芯国际 2019 年营业收入同比增长了多少？",
    mode: "auto",
  },
  {
    title: "深度研究报告",
    Icon: BookOpen,
    text: "综合分析贵州茅台 2024 年的盈利能力与现金流，生成研究报告。",
    mode: "deep",
  },
] as const;
function Logo() {
  return (
    <svg width="33" height="33" viewBox="0 0 36 36" fill="currentColor">
      <path d="M2 13L18 3l16 7-16 10z" />
      <path d="M2 18l16 7 16-10v6L18 31 2 24z" opacity=".75" />
      <path d="M2 13v17l6 3V16z" />
    </svg>
  );
}
function Answer({
  row,
  retry,
  show,
  onRef,
}: {
  row: Run;
  retry: () => void;
  show: () => void;
  onRef: (c: Citation) => void;
}) {
  const [copied, set] = useState(false);
  const d = row.result;
  if (row.status === "running") return null;
  if (!d || row.status === "failed")
    return (
      <div className="line">
        {row.status === "cancelled"
          ? "已停止生成"
          : "本次请求未完成，请检查服务后重试。"}
        <button onClick={retry}>
          <RefreshCw />
          重新提问
        </button>
      </div>
    );
  return (
    <div className="answer">
      <div className="line agent">
        <Logo />
        FinResearch
        {d.trace?.route === "deep_research" && <small>深度研究</small>}
        <button
          title="复制回答"
          onClick={async () => {
            await navigator.clipboard.writeText(d.answer);
            set(true);
            setTimeout(() => set(false), 1800);
          }}
        >
          {copied ? <Check /> : <Copy />}
        </button>
      </div>
      {!!d.memory?.trace?.levels?.length && (
        <details>
          <summary>记忆调用</summary>
          {d.memory.trace.levels
            .map(
              (k) =>
                ({
                  theme: "研究主题",
                  episode: "历史事件",
                  semantic: "语义记忆",
                  session: "会话上下文",
                  message: "历史消息",
                  preference: "偏好",
                  memory_command: "记忆管理",
                })[k] || k,
            )
            .join(" → ")}
        </details>
      )}
      {d.resolved_query && d.resolved_query !== row.query && (
        <details>
          <summary>已补全研究上下文</summary>
          {d.resolved_query}
        </details>
      )}
      {d.report ? (
        <>
          <details>
            <summary>执行记录</summary>
            {d.trace?.steps?.map((s, i) => (
              <div key={i}>
                {labels[s.node] || s.node} · {(s.elapsed_ms / 1000).toFixed(2)}{" "}
                秒
              </div>
            ))}
          </details>
          <Timeline row={row} />
          <button className="control" onClick={show}>
            <FileText />
            打开研究报告
            <ArrowUpRight />
          </button>
        </>
      ) : (
        <Article text={d.answer} refs={d.citations || []} onRef={onRef} />
      )}
      {!!d.citations?.length && (
        <details>
          <summary>查看 {d.citations.length} 条证据来源</summary>
          {d.citations.map((c) => (
            <section key={c.evidence_id}>
              <button onClick={() => onRef(c)}>
                <FileText />[{c.evidence_id}] {c.doc_title} ↗
              </button>
              {c.spans.map((s, i) => (
                <p key={i}>
                  第 {s.page} 页 · {s.text}
                </p>
              ))}
            </section>
          ))}
        </details>
      )}
    </div>
  );
}
function App() {
  const [events, record] = useState<EventData[]>([]),
    [panel, display] = useState(""),
    [ref, inspect] = useState<Citation>();
  const [sessions, setSessions] = useState<Session[]>([]),
    [docs, setDocs] = useState<Record<string, string>>({});
  const [sid, setSid] = useState(""),
    [rows, setRows] = useState<Run[]>([]),
    [input, setInput] = useState("");
  const [small, collapse] = useState(innerWidth < 760),
    [memory, toggle] = useState(true),
    [mode, choose] = useState<keyof typeof modes>("auto");
  const [doc, pick] = useState(""),
    [menu, open] = useState(""),
    [error, warn] = useState(""),
    [busy, lock] = useState(false);
  const [online, connect] = useState(false),
    [stage, progress] = useState("正在连接");
  const field = useRef<HTMLTextAreaElement>(null),
    scroll = useRef<HTMLDivElement>(null),
    request = useRef(0);
  const current = sessions.find((x) => x.id === sid),
    running = rows.find((x) => x.status === "running"),
    Mode = icons[mode];
  const reportRow = rows.find(
    (x) => x.id === panel && (x.result?.report || x.status === "running"),
  );
  const home = !rows.length;
  useEffect(() => {
    function dismiss(e: KeyboardEvent) {
      if (e.key !== "Escape") return;
      if (ref) inspect(undefined);
      else if (menu) open("");
      else display("");
    }
    window.addEventListener("keydown", dismiss);
    return () => window.removeEventListener("keydown", dismiss);
  }, [menu, ref]);
  function fail(e: Error) {
    warn(
      e.message === "Failed to fetch" ? "服务连接失败，请刷新重试" : e.message,
    );
  }
  async function refresh() {
    setSessions(await api("sessions"));
  }
  useEffect(() => {
    Promise.all([refresh(), api("documents")])
      .then(([, d]) => {
        setDocs(d);
        connect(true);
      })
      .catch(fail);
  }, []);
  useEffect(() => {
    const el = scroll.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [rows]);
  useEffect(() => {
    const el = field.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = Math.min(156, el.scrollHeight) + "px";
    }
  }, [input, home]);
  useEffect(() => {
    record([]);
    if (!running) return;
    const es = new EventSource("/api/runs/" + running.id + "/events");
    es.onmessage = ({ data }) => {
      const e: EventData = JSON.parse(data);
      record((prev) => [...prev, e]);
      if (e.route === "deep_research" || e.type === "plan_created") {
        display(running.id);
        collapse(true);
      }
      if (e.type === "node_started") progress(labels[e.node!] || "正在执行");
      if (e.type === "tool_started" && e.tool)
        progress(
          (
            {
              retrieve: "检索证据",
              calculate_financial: "计算财务指标",
              search_documents: "搜索财报",
            } as Record<string, string>
          )[e.tool] || "执行研究任务",
        );
      if (e.type === "task_started") progress(e.title || "执行研究任务");
      if (e.type === "memory_recalled") progress("读取研究记忆");
      if (e.type === "end") {
        es.close();
        api("runs/" + running.id)
          .then((r) =>
            setRows((old) => old.map((x) => (x.id === r.id ? r : x))),
          )
          .catch(fail);
      }
    };
    es.onerror = () => progress("正在重连");
    return () => es.close();
  }, [running?.id]);
  async function select(id = "") {
    if (busy) return;
    const ticket = ++request.current;
    open("");
    warn("");
    if (innerWidth < 760) collapse(true);
    try {
      const data = id ? await api("sessions/" + id) : [];
      if (ticket !== request.current) return;
      display(data.findLast?.((x: Run) => x.result?.report)?.id || "");
      setSid(id);
      setRows(data);
      setInput("");
      pick("");
      choose("auto");
      setTimeout(() => field.current?.focus(), 50);
    } catch (e) {
      fail(e as Error);
    }
  }
  async function submit() {
    const query = input.trim();
    if (!query || busy || running) return;
    lock(true);
    warn("");
    open("");
    request.current++;
    try {
      const r = await api("runs", "POST", {
        query,
        mode,
        memory,
        session: sid || null,
        doc_id: doc || null,
      });
      setSid(r.session);
      setRows((old) => [...old, { id: r.id, query, status: "running" }]);
      progress("正在启动");
      setInput("");
      await refresh();
    } catch (e) {
      fail(e as Error);
    } finally {
      lock(false);
    }
  }
  async function edit(s: Session, remove = false) {
    try {
      if (remove) {
        if (!confirm("删除该会话及关联研究历史？")) return;
        await api("sessions/" + s.id, "DELETE");
        if (s.id === sid) await select();
      } else {
        const title = prompt("重命名会话", s.title)?.trim();
        if (!title) return;
        await api("sessions/" + s.id, "PATCH", { title });
      }
      await refresh();
    } catch (e) {
      fail(e as Error);
    }
  }
  function pop(name: string) {
    open(menu === name ? "" : name);
  }
  const composer = (
    <div className="composer">
      <textarea
        ref={field}
        aria-label="研究问题"
        rows={home ? 2 : 1}
        maxLength={4000}
        placeholder={home ? "输入财报问题，或描述你的研究需求…" : "继续提问…"}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <div className="bar line">
        <div className="relative">
          <button className="control" onClick={() => pop("mode")}>
            <Mode />
            {modes[mode]}
            <ChevronDown />
          </button>
          {menu === "mode" && (
            <div className="popup">
              {(Object.keys(modes) as (keyof typeof modes)[]).map((m) => {
                const I = icons[m];
                return (
                  <button
                    key={m}
                    onClick={() => {
                      choose(m);
                      open("");
                    }}
                  >
                    <I />
                    {modes[m]}
                    {m === mode && <Check />}
                  </button>
                );
              })}
            </div>
          )}
        </div>
        <div className="relative">
          <button
            className="control"
            title={docs[doc] || "全部文档"}
            onClick={() => pop("docs")}
          >
            <Layers3 />
            <span>{docs[doc] || "全部文档"}</span>
            <ChevronDown />
          </button>
          {menu === "docs" && (
            <div className="popup docs">
              {Object.entries({ "": "全部文档", ...docs }).map(([k, v]) => (
                <button
                  key={k}
                  onClick={() => {
                    pick(k);
                    open("");
                  }}
                >
                  <FileText />
                  {v}
                  {k === doc && <Check />}
                </button>
              ))}
            </div>
          )}
        </div>
        <button
          className="send"
          title={running ? "停止生成" : "发送"}
          disabled={!running && (!input.trim() || busy)}
          onClick={() =>
            running
              ? api("runs/" + running.id + "/cancel", "POST").catch(fail)
              : submit()
          }
        >
          {running ? <Square /> : <ArrowUp />}
        </button>
      </div>
    </div>
  );
  return (
    <div
      className={"shell " + (small ? "compact" : "")}
      onClick={(e) => {
        if (!(e.target as Element).closest(".relative,nav")) open("");
      }}

    >
      {!small && <div className="shade" onClick={() => collapse(true)} />}
      <aside>
        <div className="brand line">
          <Logo />
          <b>FinResearch</b>
          <button
            className="icon"
            title="折叠侧栏"
            onClick={() => collapse(true)}
          >
            <PanelLeft />
          </button>
        </div>
        <button className="new" onClick={() => select()}>
          <SquarePen />
          新建对话
        </button>
        <nav>
          <button onClick={() => open("library")}>
            <Database />
            财报知识库<span>{Object.keys(docs).length}</span>
          </button>
          <button onClick={() => open("reports")}>
            <LayoutList />
            研究报告
          </button>
          <button onClick={() => open("memory")}>
            <Brain />
            记忆中心
          </button>
        </nav>
        <div className="hist line">
          <History />
          最近对话
        </div>
        <div className="list">
          {!sessions.length && <small>暂无对话记录</small>}
          {sessions.map((s) => (
            <div
              className={"relative line " + (s.id === sid ? "selected" : "")}
              key={s.id}
            >
              <button className="title" onClick={() => select(s.id)}>
                {s.title}
              </button>
              <button
                className="icon"
                title="管理会话"
                onClick={() => pop(s.id)}
              >
                <Ellipsis />
              </button>
              {menu === s.id && (
                <div className="popup">
                  <button
                    onClick={() => {
                      open("");
                      edit(s);
                    }}
                  >
                    重命名
                  </button>
                  <button
                    onClick={() => {
                      open("");
                      edit(s, true);
                    }}
                  >
                    删除会话
                  </button>
                </div>
              )}
            </div>
          ))}
        </div>
        <div className="profile line">
          <strong>FR</strong>
          <div>
            本地工作区
            <small>
              <i className={online ? "on" : ""} />
              {online ? "服务已连接" : "服务未连接"}
            </small>
          </div>
        </div>
      </aside>
      <main>
        <header className="line">
          {small && (
            <button title="展开侧栏" onClick={() => collapse(false)}>
              <PanelLeft />
            </button>
          )}
          <b>{current?.title || "新建对话"}</b>
          <button
            className="memory"
            role="switch"
            aria-checked={memory}
            onClick={() => toggle(!memory)}
          >
            <Brain />
            记忆
            <i />
          </button>
        </header>
        <div className={"scroll " + (home ? "welcome" : "")} ref={scroll}>
          {home ? (
            <div className="hero wrap">
              <h1>今天想研究哪家公司？</h1>
              {composer}
              <div className="ideas">
                {ideas.map(({ title, Icon, text, mode: m }) => (
                  <button
                    key={title}
                    title={title}
                    onClick={() => {
                      choose(m);
                      setInput(text);
                      field.current?.focus();
                    }}
                  >
                    <Icon />
                    <span>{text}</span>
                    <ArrowUpRight />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="wrap feed">
              {rows.map((r) => (
                <article key={r.id}>
                  <div className="user">{r.query}</div>
                  <Answer
                    row={r}
                    onRef={inspect}
                    show={() => {
                      display(r.id);
                      collapse(true);
                    }}
                    retry={() => {
                      setInput(r.query);
                      field.current?.focus();
                    }}
                  />
                </article>
              ))}
              {running && <Timeline row={running} events={events} />}
              {running && (
                <div className="line">
                  <LoaderCircle className="spin" />
                  {stage}…
                </div>
              )}
            </div>
          )}
        </div>
        {!home && <div className="wrap">{composer}</div>}
        <footer>内容由 AI 生成，请结合财报原文核实</footer>
        {error && (
          <button className="error" onClick={() => warn("")}>
            {error}
            <X />
          </button>
        )}
      </main>
      {reportRow && (
        <Research
          key={reportRow.id}
          row={reportRow}
          events={events}
          close={() => display("")}
          onRef={inspect}
        />
      )}
      {ref && <Source item={ref} close={() => inspect(undefined)} />}
      {["library", "memory", "reports"].includes(menu) && (
        <LibraryPanel
          view={menu}
          close={() => open("")}
          refresh={() => api("documents").then(setDocs).catch(fail)}
          ask={(id) => {
            pick(id);
            open("");
            if (innerWidth < 760) collapse(true);
            field.current?.focus();
          }}
          report={async (id, rid) => {
            await select(id);
            display(rid);
            collapse(true);
          }}
        />
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
