<script setup lang="ts">
import { computed } from 'vue'
import { curSession } from '../store'

/**
 * 底部状态条：本次会话**真实花掉**的账，随对话实时累加。
 *
 * 每一个数都来自服务端推来的 `usage` 帧（见 `stream_answer`）或工具结果帧，
 * 没有估算、没有"约"。三类时间口径是**分开**报的 —— 首 token 等待、模型生成、
 * 工具执行加在一起并不等于会话时长（检索、路由、排队都在这之外），
 * 合成一个"总耗时"会很好看，但真出问题时定位不到是哪一段慢。
 */

const stats = computed(() => curSession().stats)

/** 一万人眼里的 "1m40s" 比 "100.4s" 好读，但一秒以内还是小数秒更准。 */
function fmtMs(ms: number): string {
  if (ms < 1000) return `${(ms / 1000).toFixed(1)}s`
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`
  const m = Math.floor(ms / 60_000)
  const s = Math.round((ms % 60_000) / 1000)
  return `${m}m${String(s).padStart(2, '0')}s`
}

function fmtTok(n: number): string {
  if (n < 1000) return String(n)
  if (n < 1_000_000) return `${(n / 1000).toFixed(1)}K`
  return `${(n / 1_000_000).toFixed(2)}M`
}

interface Chip { value: string; label: string; hint: string; key: string }

const chips = computed<Chip[]>(() => {
  const s = stats.value
  const out: Chip[] = [
    { key: 'turns', value: String(s.turns), label: '轮', hint: '你在这个会话里问过几轮' },
    { key: 'steps', value: String(s.steps), label: '步', hint: '模型调用次数 + 工具调用次数' },
  ]
  if (s.toolCalls) {
    out.push({
      key: 'tools', value: String(s.toolCalls), label: '次工具',
      hint: `工具执行累计 ${fmtMs(s.toolMs)}；一批同时跑的工具只算一次，不含模型生成`,
    })
  }
  if (s.ttftN) {
    out.push({
      key: 'ttft', value: fmtMs(s.ttftMs / s.ttftN), label: '首字平均',
      hint: '从发出问题到看见第一个字的平均等待 —— 含检索与路由，不是模型一个人的时间',
    })
  }
  if (s.genMs > 500) {
    out.push({
      key: 'speed', value: `${Math.round(s.outTok / (s.genMs / 1000))}`, label: 'tok/s',
      hint: `模型生成累计 ${fmtMs(s.genMs)}，只算生成那段，不含工具与检索`,
    })
  }
  if (s.inTok) {
    // 输入与输出分成两个 chip，不合写成 "807 / 60"：合写之后到底哪个是哪个，
    // 得靠位置去猜，而这两个数差着一个数量级、看错方向正好会误解成本
    out.push({
      key: 'in', value: fmtTok(s.inTok), label: '输入 tok',
      hint: '累计输入 token（含被丢弃的反思重跑等所有模型调用）',
    })
    out.push({
      key: 'out', value: fmtTok(s.outTok), label: '输出 tok',
      hint: '累计输出 token（输出比输入贵得多，这个数才是账单的大头）',
    })
  }
  return out
})
</script>

<template>
  <p class="stats-bar">
    <!-- 一题没问的时候不摆一排 0：那看起来像坏了。显示的是这个界面的既有约定 -->
    <template v-if="!stats.turns">
      <span class="stats-hint">每轮最多 6 次工具调用 · 会话上下文自动保留 · 回答均标注来源</span>
    </template>
    <template v-else>
      <!-- <b> 用 c.value 当 key：数值一变 Vue 就重建这个元素，CSS 动画随之重放 ——
           于是"这一帧有新数据"在余光里也看得见。流式过程中数字一直在跳，
           状态条看起来就是**活的**，而不只是一行静态读数。 -->
      <!-- 分栏靠 `.chip + .chip::before` 的发丝竖线，不再插 `·` 字符：
           点号是"一行文字里的分隔"，竖线才是"一组数据之间的分隔"——
           而下面这排已经是数据卡了（大号衬线数字 + 小标签）。 -->
      <span v-for="c in chips" :key="c.key" class="chip" :title="c.hint">
        <b :key="c.value" class="val">{{ c.value }}</b>
        <span class="unit">{{ c.label }}</span>
      </span>
    </template>
  </p>
</template>

<style scoped>
/* 数据卡：每个 chip 是"一个数 + 一行小标签"的竖排单元，之间用发丝竖线分栏。
   与原先"一行小字用点号串起来"的区别不是好看与否 ——
   数字大、标签小之后，扫一眼先看到的是**数**；原先数字和标签同一个字号，
   读起来是一句话，得逐个读才知道账目。 */
.stats-bar {
  margin-top: 10px;
  display: flex; flex-wrap: wrap; align-items: stretch; justify-content: center;
  gap: 8px 0;
  min-height: 34px;
  color: var(--color-text-dim);
}
.stats-hint { color: var(--color-text-muted); font-size: 11.5px; align-self: center; }

.chip {
  position: relative;
  display: flex; flex-direction: column; align-items: center; gap: 1px;
  padding: 1px 14px;
  border-radius: var(--radius-sm);
  transition: color 0.18s var(--ease-out);
  cursor: default;
}
/* 发丝竖线分栏。用 `+` 只画"两个之间"的那条，首尾不会多出线头。 */
.chip + .chip::before {
  content: ''; position: absolute; left: 0; top: 18%;
  width: 1px; height: 64%;
  background: var(--color-border);
}
.chip:hover::before, .chip:hover + .chip::before { background: var(--color-accent-glow); }

/* 数字用展示衬线（Prata）。它只有拉丁字形，而这里全是数字与 K/M —— 正好。
   等宽数字（tabular-nums）是必需的：流式过程中数字一直在跳，
   不等宽的话整排会跟着左右抖。 */
.chip b {
  font-family: var(--font-serif);
  font-size: 17px;
  font-weight: 400;
  line-height: 1.15;
  letter-spacing: -0.01em;
  color: var(--color-text);
  font-variant-numeric: tabular-nums;
}
/* 数值变了就闪一下（keyframes 见上面的 template 注释） */
.val { animation: valueTick 0.75s var(--ease-out); }
@keyframes valueTick {
  0%   { color: var(--color-nebula-2); text-shadow: 0 0 14px var(--color-nebula-2); }
  100% { color: var(--color-text); text-shadow: none; }
}
/* 单位/标签：HUD 小标，字距拉开，退到最暗一档 */
.unit {
  font-size: 9.5px;
  letter-spacing: 0.06em;
  color: var(--color-text-muted);
  white-space: nowrap;
}

/* 窄屏下这排会折行，折行之后竖线分栏就失去意义（一条线孤零零挂在行首），
   所以只在单行放得下时才画线。 */
@media (max-width: 768px) {
  .chip + .chip::before { display: none; }
  .chip { padding: 1px 9px; }
  .chip b { font-size: 15px; }
}
</style>
