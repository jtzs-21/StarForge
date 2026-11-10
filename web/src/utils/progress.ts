import type { ResponseProgress, StreamFrame } from '../types'

export function createProgress(now = Date.now()): ResponseProgress {
  const status = '正在分析你的问题…'
  return {
    startedAt: now, lastEventAt: now, outcome: 'running', status,
    stages: [{ label: status, at: now }], tools: [], thinking: '', thinkingTruncated: false,
  }
}

function setStage(p: ResponseProgress, status: string, now: number): void {
  p.status = status
  if (p.stages.at(-1)?.label !== status) {
    p.stages.push({ label: status, at: now })
    if (p.stages.length > 40) p.stages.shift()
  }
}

/** 只用服务端事实推进阶段；时钟仅负责等待提示。 */
export function updateProgress(p: ResponseProgress, frame: StreamFrame, now = Date.now()): void {
  if (frame.status || frame.reset || frame.tool_start || frame.tool_result || frame.thinking || frame.delta || frame.done) {
    p.lastEventAt = now
  }
  if (frame.reset) {
    p.firstContentAt = undefined
    p.thinking = ''
    p.thinkingTruncated = false
    setStage(p, frame.reset, now)
  } else if (frame.status && !p.firstContentAt) {
    setStage(p, frame.status.replace(/^[^\p{L}\p{N}]+/u, ''), now)
  }
  if (frame.tool_start) {
    const t = frame.tool_start
    if (!t.id || !p.tools.some(tool => tool.id === t.id)) {
      p.tools.push({ id: t.id, name: t.name, label: t.label, activity: t.status, status: 'running', startedAt: now })
    }
    setStage(p, t.status, now)
  }
  if (frame.tool_result) {
    const t = frame.tool_result
    // 有调用 ID 时精确匹配，旧服务端则按同名工具最早的未完成调用匹配。
    const active = p.tools.find(tool => tool.status === 'running'
      && (t.id ? tool.id === t.id : tool.name === t.name))
    const result = { ...t, status: t.ok ? 'success' as const : 'failed' as const, endedAt: now }
    if (active) Object.assign(active, result)
    else p.tools.push({ ...result, startedAt: now })
    if (!p.tools.some(tool => tool.status === 'running')) setStage(p, '正在整理资料与回答…', now)
  }
  if (frame.thinking) {
    p.thinking += frame.thinking
    if (p.thinking.length > 24000) {
      p.thinking = p.thinking.slice(-24000)
      p.thinkingTruncated = true
    }
    if (!p.tools.some(tool => tool.status === 'running')) setStage(p, '正在分析与组织回答…', now)
  }
  if ((frame.delta || frame.done) && p.firstContentAt === undefined) p.firstContentAt = now
}

export function finishProgress(p: ResponseProgress, outcome: ResponseProgress['outcome'], now = Date.now()): void {
  p.outcome = outcome
  p.endedAt = now
  for (const tool of p.tools) {
    if (tool.status === 'running') {
      tool.status = 'interrupted'
      tool.summary = '未收到完成结果'
      tool.endedAt = now
    }
  }
}

export function progressTitle(p: ResponseProgress): string {
  if (p.outcome === 'complete') return '回答已完成'
  if (p.outcome === 'stopped') return '已停止生成'
  if (p.outcome === 'error') return '生成中断'
  if (p.firstContentAt !== undefined) return '正在生成回答'
  const active = p.tools.filter(t => t.status === 'running')
  if (active.length > 1) return `正在处理 ${active.length} 项任务`
  if (active.length === 1) return active[0].activity || `正在执行：${active[0].label}`
  return p.status
}

export function progressSummary(p: ResponseProgress): string {
  const success = p.tools.filter(t => t.status === 'success')
  const searches = success.filter(t => t.name === 'search_web').length
  const pages = success.filter(t => t.name === 'fetch_web_page').length
  const other = success.length - searches - pages
  const failed = p.tools.filter(t => t.status === 'failed').length
  const parts = [
    searches && `已完成 ${searches} 次搜索`, pages && `已读取 ${pages} 篇原文`,
    other && `已完成 ${other} 项查询`, failed && `${failed} 项未成功，详见处理详情`,
  ].filter(Boolean)
  return parts.join(' · ')
}

export function waitingHint(p: ResponseProgress, now: number): string {
  if (p.outcome !== 'running' || p.firstContentAt !== undefined || now - p.lastEventAt < 15000) return ''
  return p.tools.some(t => t.status === 'running')
    ? '仍在等待工具返回结果，你可以继续等待或停止生成。'
    : '暂未收到新的进展，正在等待服务端响应，你可以继续等待或停止生成。'
}

export function formatElapsed(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000))
  return sec < 60 ? `${sec} 秒` : `${Math.floor(sec / 60)} 分 ${sec % 60} 秒`
}
