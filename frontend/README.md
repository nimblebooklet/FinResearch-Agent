# FinResearch 前端工作台

React 19 + TypeScript + Vite 7 单页应用；`pnpm build` 后用 FastAPI 直接托管 `dist/`。
完整部署步骤见 [docs/deployment.md](../docs/deployment.md)。

```bash
cd frontend
corepack enable && corepack prepare pnpm@11.25.0 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

访问 http://127.0.0.1:8765 。Node 需 `^20.19.0 || >=22.12.0`（本机 22.14.0 验证）；pnpm 11.25.0。
`node_modules/`、`dist/` 不提交 Git，详见根目录 `.gitignore`。

## 功能

- **黑白极简研究工作台**：新建对话、财报知识库、研究报告、记忆中心、历史会话；自动/快速/深度模式与记忆开关。
- **研究分屏**：左侧任务进度与执行记录，右侧报告正文、财务图表、计算依据与覆盖缺口；支持 Markdown 导出/打印。
- **引用溯源**：引用编号对应文档、页码、分块和原文；PDF.js 打开原页并高亮文本。
- **知识库**：拖放文本型 PDF（≤50 MB、≤1000 页，未加密）；只增量编码新增分块并原子切换索引快照；重复文件拦截。
- **记忆中心**：按列表/主题查看偏好、研究兴趣、输出偏好与研究历史；可查看来源、编辑偏好、删除记忆。

截图见 [docs/images/](../docs/images)：[首页](../docs/images/home.png) · [对话](../docs/images/chat.png) ·
[深度研究](../docs/images/research.png) · [PDF 溯源](../docs/images/source.png) ·
[知识库](../docs/images/library.png) · [记忆中心](../docs/images/memory.png) ·
[记忆主题](../docs/images/memory-themes.png) · [移动端](../docs/images/mobile.png)。

## P7 联调记录（历史）

- 原始两份财报的隔离副本中，导入茅台年报第 63 页独立节选：向量 1997→2001 条，旧向量逐项一致；
  重复文件被拒绝；重启后新增文档可问答且引用仅来自新增文档。未验证陌生公司全套深度研究。
- [research-sample.json](research-sample.json) 是独立演示会话库中的真实深度研究样本：
  两个并行任务、六条可定位引用、三项计算复算通过，覆盖 9/10（净资产收益率缺证据，保留 partial）；
  用于页面回放验证分屏/原文/下载，未写入用户历史。
- 离线回归当时 630 项通过；P8 收尾后当前为 632 项（含新增空库/配置边界、未知公司记忆路由测试）。
  公开仓库无本地财报索引时为 619 passed + 13 skipped，详见根 README 的“测试与评测”。
