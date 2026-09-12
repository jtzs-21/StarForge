<script setup lang="ts">
/**
 * 星空背景（纯 CSS，无 canvas、无第三方库、无 JS 逐帧计算）。
 *
 * 三层星 + 一层星云 + 偶尔一颗流星。做法是网上那套标准写法：
 * **把星点画成可平铺的 `radial-gradient` 小块**，然后让每一层平移
 * **正好一个平铺周期** —— 位移量等于块尺寸时循环是无缝的，看不出接缝，
 * 也就不用管视口多大（放大到 4K 也不会出现"右边没有星星"）。
 *
 * 三个周期都取得互质一些（210 / 287 / 397 px），三层叠加后的公共周期极大，
 * 肉眼看不到重复；速度也各不相同，于是有了视差。
 *
 * 用平铺而不是"几百个 box-shadow 星点"：后者要按视口尺寸生成、窗口一变大
 * 边缘就没星了，还得监听 resize 重算。这里一行 JS 都不需要。
 */
</script>

<template>
  <div class="sky" aria-hidden="true">
    <div class="nebula" />
    <div class="stars far" />
    <div class="stars mid" />
    <div class="stars near twinkle" />
    <div class="shooting s1" />
    <div class="shooting s2" />
    <div class="scrim" />
  </div>
</template>

<style scoped>
.sky {
  position: fixed;
  inset: 0;
  z-index: 0;                 /* 在 .app-layout（z-index:1）之下 */
  overflow: hidden;
  pointer-events: none;
  /* 深空底色不是纯黑：正上方偏蓝一点，模拟大气外那点散射 */
  background: radial-gradient(120% 90% at 50% -10%, #0E1730 0%, #070A14 55%, #05070E 100%);
}

/* ── 星云 ── */
.nebula {
  position: absolute;
  inset: -20%;
  background:
    radial-gradient(closest-side, rgba(108, 92, 231, 0.30), transparent) 12% 18% / 46% 52% no-repeat,
    radial-gradient(closest-side, rgba(34, 211, 238, 0.18), transparent) 82% 10% / 40% 44% no-repeat,
    radial-gradient(closest-side, rgba(91, 141, 239, 0.22), transparent) 68% 82% / 52% 48% no-repeat,
    radial-gradient(closest-side, rgba(196, 92, 231, 0.14), transparent) 6% 88% / 38% 40% no-repeat;
  filter: blur(24px);
  animation: nebulaDrift 96s ease-in-out infinite alternate;
}
/* 只动 transform：blur 只算一次，之后交给合成器，不逐帧重绘 */
@keyframes nebulaDrift {
  from { transform: translate3d(-1.5%, -1%, 0) scale(1); }
  to   { transform: translate3d(1.5%, 1.5%, 0) scale(1.08); }
}

/* ── 星层 ── */
.stars {
  position: absolute;
  inset: -420px;              /* 比最大平铺周期还大，位移时不会在边缘露空 */
  background-repeat: repeat;
  will-change: transform;
  animation: drift var(--dur) linear infinite;
}
@keyframes drift {
  /* 位移量 == 平铺尺寸 → 循环无缝 */
  to { transform: translate3d(var(--tx), var(--ty), 0); }
}

.stars.far {
  --dur: 320s; --tx: -210px; --ty: -170px;
  background-size: 210px 170px;
  background-image:
    radial-gradient(1px 1px at 23px 41px, rgba(255, 255, 255, 0.55), transparent 100%),
    radial-gradient(1px 1px at 148px 22px, rgba(174, 208, 255, 0.5), transparent 100%),
    radial-gradient(1px 1px at 89px 118px, rgba(255, 255, 255, 0.42), transparent 100%),
    radial-gradient(1px 1px at 187px 141px, rgba(255, 255, 255, 0.5), transparent 100%),
    radial-gradient(1px 1px at 56px 160px, rgba(255, 226, 200, 0.4), transparent 100%),
    radial-gradient(1px 1px at 12px 76px, rgba(255, 255, 255, 0.36), transparent 100%),
    radial-gradient(1px 1px at 121px 63px, rgba(255, 255, 255, 0.48), transparent 100%),
    radial-gradient(1px 1px at 198px 96px, rgba(174, 208, 255, 0.38), transparent 100%);
}

.stars.mid {
  --dur: 200s; --tx: -287px; --ty: -233px;
  background-size: 287px 233px;
  background-image:
    radial-gradient(1.3px 1.3px at 41px 88px, rgba(255, 255, 255, 0.7), transparent 100%),
    radial-gradient(1.3px 1.3px at 219px 34px, rgba(210, 228, 255, 0.62), transparent 100%),
    radial-gradient(1.3px 1.3px at 133px 176px, rgba(255, 255, 255, 0.55), transparent 100%),
    radial-gradient(1.3px 1.3px at 76px 209px, rgba(255, 236, 214, 0.48), transparent 100%),
    radial-gradient(1.3px 1.3px at 262px 148px, rgba(255, 255, 255, 0.6), transparent 100%),
    radial-gradient(1.3px 1.3px at 17px 20px, rgba(255, 255, 255, 0.5), transparent 100%),
    radial-gradient(1.3px 1.3px at 178px 106px, rgba(174, 208, 255, 0.52), transparent 100%);
}

.stars.near {
  --dur: 130s; --tx: -397px; --ty: -311px;
  background-size: 397px 311px;
  background-image:
    radial-gradient(1.8px 1.8px at 63px 122px, rgba(255, 255, 255, 0.95), transparent 100%),
    radial-gradient(1.8px 1.8px at 288px 47px, rgba(226, 238, 255, 0.9), transparent 100%),
    radial-gradient(1.6px 1.6px at 191px 254px, rgba(255, 255, 255, 0.82), transparent 100%),
    radial-gradient(1.6px 1.6px at 344px 189px, rgba(255, 240, 220, 0.76), transparent 100%),
    radial-gradient(1.4px 1.4px at 108px 33px, rgba(255, 255, 255, 0.7), transparent 100%),
    radial-gradient(1.4px 1.4px at 249px 132px, rgba(190, 220, 255, 0.68), transparent 100%);
}
/* 只让最亮的一层闪烁 —— 三层一起闪会像坏了，一层闪才像星星 */
.twinkle {
  animation: drift var(--dur) linear infinite, twinkle 7.3s ease-in-out infinite alternate;
}
@keyframes twinkle {
  from { opacity: 0.35; }
  to   { opacity: 1; }
}

/* ── 流星 ── */
.shooting {
  position: absolute;
  width: 150px;
  height: 2px;
  border-radius: 2px;
  background: linear-gradient(90deg, rgba(255, 255, 255, 0.9), rgba(255, 255, 255, 0));
  opacity: 0;
  filter: drop-shadow(0 0 4px rgba(190, 220, 255, 0.8));
}
.s1 { top: 6%;  left: 76%; transform: rotate(18deg);  animation: shoot 17s ease-in 4s infinite; }
.s2 { top: 32%; left: 92%; transform: rotate(26deg);  animation: shoot 23s ease-in 12s infinite; }

/* 一颗流星占周期里不到 2% 的时间，其余时间是空的 —— 想要的是"偶尔瞥见"，
   不是持续的关注点。 */
@keyframes shoot {
  0%   { opacity: 0; transform: translate3d(0, 0, 0) rotate(18deg); }
  1%   { opacity: 1; }
  7%   { opacity: 1; }
  9%   { opacity: 0; transform: translate3d(-560px, 200px, 0) rotate(18deg); }
  100% { opacity: 0; transform: translate3d(-560px, 200px, 0) rotate(18deg); }
}

/* ── 压暗 ──
   星星在正文背后，亮度不能和文字抢。加一层很淡的暗角 + 竖向渐变，
   中间（正文所在）压得最狠，四周留出星星。 */
.scrim {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(115% 80% at 62% 50%, rgba(5, 7, 14, 0.62) 0%, rgba(5, 7, 14, 0.28) 100%),
    linear-gradient(180deg, rgba(5, 7, 14, 0.45), rgba(5, 7, 14, 0.30));
}

/* 尊重系统的"减少动态效果"：星空还在，但不再漂移/闪烁/划流星。
   全局那条 !important 规则会把动画压成 0.001ms 停到末帧，
   对 alternate 闪烁来说是"停在最亮"，所以这里显式关掉更干净。 */
@media (prefers-reduced-motion: reduce) {
  .nebula, .stars, .twinkle, .shooting { animation: none !important; }
  .shooting { display: none; }
}
</style>
