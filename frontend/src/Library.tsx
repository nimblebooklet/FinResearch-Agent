import React, { useState, useEffect, useRef } from "react";
import {
  FileText,
  Upload,
  ArrowUpRight,
  X,
  Trash2,
  Copy,
  BookOpen,
  ChevronRight,
  Pencil,
  FolderOpen,
  Brain,
  Library,
} from "lucide-react";
import type { Citation } from "./Research";

type Doc = { doc_id: string; title: string; pages: number; chunks: number };
type State = {
  docs: Doc[];
  upload: { status: string; stage: string; name: string };
};
type Entry = {
  memory_id: string;
  key: string;
  value: string;
  category: string;
  updated_at: string;
  applicable_scope: { companies?: string[] };
  sources: string[];
  themes: { name: string }[];
};
type Report = { id: string; query: string; created: string; session: string };
type Props = {
  view: string;
  close: () => void;
  ask: (id: string) => void;
  report: (sid: string, id: string) => void;
  refresh: () => void;
};
const names: Record<string, string> = {
  library: "财报知识库",
  reports: "研究报告",
  memory: "记忆中心",
  research_history: "研究历史",
  research_interest: "关注维度",
  preference: "偏好",
  pending_context: "待补充",
  output_preference: "输出偏好",
  report_scope: "报表口径",
  table: "表格",
  keep: "保留引用",
  concise: "简洁",
  conclusion_first: "结论先行",
  no_long_report: "不用长报告",
};
const pdf = (id: string, page = 1) =>
  "/api/documents/" + id + "/pdf#page=" + page;

export async function api(path: string, method = "GET", body?: unknown) {
  const file = body instanceof File;
  const r = await fetch("/api/" + path, {
    method,
    headers: { "Content-Type": file ? "application/pdf" : "application/json" },
    body: file ? body : JSON.stringify(body),
  });
  if (!r.ok) {
    const error = await r.json().catch(() => null);
    throw Error(
      typeof error?.detail === "string"
        ? error.detail
        : "请求未完成，请检查服务或输入",
    );
  }
  return r.json();
}

function Page({ path, page }: { path: string; page: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hint, setHint] = useState("正在加载原文…");
  useEffect(() => {
    let closed = false,
      dispose = () => {};
    async function load() {
      const pdfjs = await import("pdfjs-dist");
      if (closed) return;
      pdfjs.GlobalWorkerOptions.workerSrc = new URL(
        "pdfjs-dist/build/pdf.worker.min.mjs",
        import.meta.url,
      ).href;
      const task = pdfjs.getDocument({ url: path, isEvalSupported: false });
      dispose = () => {
        void task.destroy();
      };
      const pdf = await task.promise;
      const sheet = await pdf.getPage(page);
      const el = canvas.current;
      if (!el || closed) return;
      const size = sheet.getViewport({ scale: 1 });
      const viewport = sheet.getViewport({
        scale: Math.min(1500 / size.width, 2400 / size.height),
      });
      el.width = viewport.width;
      el.height = viewport.height;
      await sheet.render({ canvas: el, viewport }).promise;
      if (!closed) setHint("");
    }
    load().catch(() => {
      if (!closed) setHint("无法预览，请点击原文链接查看");
    });
    return () => {
      closed = true;
      dispose();
    };
  }, [path, page]);
  return (
    <div className="pdfpage">
      {hint && <p>{hint}</p>}
      <canvas
        aria-label={"原文第" + page + "页"}
        ref={canvas}
        style={{ width: "100%", display: hint ? "none" : "block" }}
      />
    </div>
  );
}

export function Source({ item, close }: { item: Citation; close: () => void }) {
  const [idx, set] = useState(0);
  const span = item.spans[idx],
    url = pdf(item.doc_id, span.page);
  return (
    <div className="modal source" onClick={close}>
      <section onClick={(e) => e.stopPropagation()}>
        <div className="line">
          <FileText />
          <b>{item.doc_title}</b>
          <button title="关闭" onClick={close}>
            <X />
          </button>
        </div>
        <div className="sourcebody">
          <div>
            <h3>证据 {item.evidence_id}</h3>
            {item.spans.map((s, i) => (
              <button
                className={i === idx ? "highlight" : ""}
                key={i}
                onClick={() => set(i)}
              >
                <small>第 {s.page} 页</small>
                {s.text}
              </button>
            ))}
            <button onClick={() => navigator.clipboard.writeText(span.text)}>
              <Copy />
              复制选中原文
            </button>
            <a href={url} target="_blank" rel="noopener">
              在新标签页查看第 {span.page} 页 ↗
            </a>
          </div>
          <Page key={url} path={url.split("#")[0]} page={span.page} />
        </div>
      </section>
    </div>
  );
}

export function LibraryPanel({ view, close, ask, report, refresh }: Props) {
  const [state, setState] = useState<State>(),
    [mem, memos] = useState<Entry[]>([]),
    [reports, list] = useState<Report[]>([]);
  const [error, warn] = useState(""),
    [sending, send] = useState(false),
    [filter, search] = useState(""),
    [tree, group] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  function load() {
    if (view === "library") return api("library").then(setState);
    if (view === "memory") return api("memories").then(memos);
    return api("reports").then(list);
  }
  useEffect(() => {
    load().catch((e) => warn(e.message));
  }, [view]);
  const uploading = state?.upload.status === "running";
  useEffect(() => {
    if (!uploading) return;
    const t = setInterval(
      () =>
        api("library")
          .then((d) => {
            setState(d);
            if (d.upload.status === "done") refresh();
          })
          .catch((e) => warn(e.message)),
      900,
    );
    return () => clearInterval(t);
  }, [uploading]);
  async function upload(f?: File) {
    if (!f || sending || uploading) return;
    if (f.size > 50 * 1024 * 1024 || !f.name.toLowerCase().endsWith(".pdf"))
      return warn("请选择不超过 50 MB 的 PDF");
    if (
      !confirm(
        "将解析 " +
          f.name +
          " 并发送新增文本至已配置的向量服务，可能产生费用。继续导入？",
      )
    )
      return;
    send(true);
    warn("");
    try {
      await api("documents?name=" + encodeURIComponent(f.name), "POST", f);
      await load();
      refresh();
    } catch (e) {
      warn((e as Error).message);
    } finally {
      send(false);
    }
  }
  async function change(m: Entry, del: boolean) {
    warn("");
    try {
      const path = "memories/" + m.memory_id;
      if (del) {
        if (!confirm("删除这条记忆？研究历史对应的事件和来源消息也将删除。"))
          return;
        await api(path, "DELETE");
      } else {
        const title = prompt(
          "修改偏好" + (m.key === "report_scope" ? "（合并 / 母公司）" : ""),
          m.value,
        );
        if (!title) return;
        await api(path, "PATCH", { title });
      }
      await load();
    } catch (e) {
      warn((e as Error).message);
    }
  }
  function entry(m: Entry) {
    return (
      <div className="record" key={m.memory_id}>
        <div>
          <small>
            {names[m.key] || names[m.category]}　{m.updated_at.slice(0, 10)}
          </small>
          <p>{names[m.value] || m.value}</p>
          {m.applicable_scope.companies?.join("、")}
          {!!m.sources.length && (
            <details>
              <summary>查看来源</summary>
              {m.sources.join(" · ")}
            </details>
          )}
        </div>
        {["preference", "research_interest"].includes(m.category) && (
          <button title="编辑" onClick={() => change(m, false)}>
            <Pencil />
          </button>
        )}
        <button title="删除" onClick={() => change(m, true)}>
          <Trash2 />
        </button>
      </div>
    );
  }
  const groups = [...new Set(mem.flatMap((m) => m.themes.map((t) => t.name)))];
  return (
    <div className="modal manager" onClick={close}>
      <section onClick={(e) => e.stopPropagation()}>
        <div className="line">
          {view === "library" ? (
            <Library />
          ) : view === "reports" ? (
            <BookOpen />
          ) : (
            <Brain />
          )}
          <h3>{names[view]}</h3>
          <button onClick={close} title="关闭">
            <X />
          </button>
        </div>
        {error && <p role="alert">{error}</p>}
        {view === "library" && (
          <>
            <input
              hidden
              ref={file}
              type="file"
              accept=".pdf"
              onChange={(e) => {
                upload(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <button
              disabled={sending || uploading}
              className="drop"
              onClick={() => file.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                upload(e.dataTransfer.files[0]);
              }}
            >
              <Upload />
              {sending
                ? "正在上传"
                : uploading
                  ? "正在处理文档"
                  : "点击或拖放 PDF 到这里"}
              <small>文本型 PDF · 最大 50 MB · 仅对新增内容向量化</small>
            </button>
            {state && state.upload.status !== "idle" && (
              <p className="gap">
                {state.upload.name}　{state.upload.stage}
              </p>
            )}
            {state?.docs.map((d) => (
              <div key={d.doc_id} className="record">
                <FileText />
                <div>
                  <p>{d.title}</p>
                  <small>
                    {d.pages} 页　{d.chunks} 个分块 · 已索引
                  </small>
                </div>
                <a href={pdf(d.doc_id)} target="_blank" rel="noopener">
                  原文 ↗
                </a>
                <button onClick={() => ask(d.doc_id)}>
                  提问
                  <ChevronRight />
                </button>
              </div>
            ))}
          </>
        )}
        {view === "memory" && (
          <>
            <button onClick={() => group(!tree)}>
              <FolderOpen />
              {tree ? "按列表查看" : "按主题查看"}
            </button>
            {!mem.length && (
              <p>暂无记忆。在对话中说“以后默认使用合并报表”即可保存偏好。</p>
            )}
            {tree
              ? groups.map((g) => (
                  <details key={g}>
                    <summary>{g}</summary>
                    {mem
                      .filter((m) => m.themes.some((t) => t.name === g))
                      .map(entry)}
                  </details>
                ))
              : mem.map(entry)}
          </>
        )}
        {view === "reports" && (
          <>
            <input
              type="search"
              placeholder="搜索研究问题"
              value={filter}
              onChange={(e) => search(e.target.value)}
            />
            {!reports.length && <p>完成深度研究后，报告会保存在这里。</p>}
            {reports
              .filter((x) => x.query.includes(filter))
              .map((x) => (
                <button
                  className="record"
                  key={x.id}
                  onClick={() => report(x.session, x.id)}
                >
                  <FileText />
                  <div>
                    {x.query}
                    <br />
                    <small>
                      {new Date(
                        x.created.replace(" ", "T") + "Z",
                      ).toLocaleString()}
                    </small>
                  </div>
                  <ArrowUpRight />
                </button>
              ))}
          </>
        )}
      </section>
    </div>
  );
}
