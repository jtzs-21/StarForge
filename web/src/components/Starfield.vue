<script setup lang="ts">
/**
 * 星空背景（纯 CSS，无 canvas、无第三方库、无 JS 逐帧计算）。
 *
 * 四层星 + 一层星云 + 三颗流星。做法是网上那套标准写法：
 * **把星点画成可平铺的 `radial-gradient` 小块**，然后让每一层平移
 * **正好一个平铺周期** —— 位移量等于块尺寸时循环是无缝的，看不出接缝，
 * 也就不用管视口多大（放大到 4K 也不会出现"右边没有星星"）。
 *
 * ── 速度是**量出来**的，不是调出来的 ──
 * 第一版把周期定成 130s / 200s / 320s，理由是"背景别抢注意力"。真去量位移：
 * 最快的一层 3 秒钟挪 11.7 像素、星云 3 秒挪 0.1 像素。星点直径才 1.8px，
 * 叠加压暗层之后，肉眼登记不到任何运动 —— 用户的原话是"动效一个都没有"，
 * 而他说得对：**我把动效调到了"证明它写了"的幅度，不是"人看得见"的幅度。**
 *
 * 现在按可感知的下限重定（单位 px/s）：
 *
 *   层     平铺尺寸    周期    速度      星点直径
 *   far    210×170     96s     2.2       1.0px
 *   mid    287×233     58s     5.0       1.4px
 *   near   397×311     36s    11.0       2.0px   ← 闪烁层
 *   fore   521×409     26s    20.0       2.6px   ← 最亮最大，视差的最前一层
 *
 * 四层速度比约 9:4:2:1，视差深度一眼能看出来。前景层刻意做得**更大更软**
 * （radial-gradient 的透明收尾自然发散，不用 filter: blur —— 那要每帧重绘
 * 一张 2000px 级的位图）。前景层移动最快，也最容易让人"看见在动"，
 * 这正是上一版缺的那个锚点。
 */
</script>

<template>
  <div class="sky" aria-hidden="true">
    <div class="nebula" />
    <div class="stars far" />
    <div class="stars mid" />
    <div class="stars near twinkle" />
    <div class="stars fore" />
    <div class="shooting s1" />
    <div class="shooting s2" />
    <div class="shooting s3" />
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

/* ── 星云 ──
   上一版 96s 里只平移 ±1.5%，实测 3 秒 0.1 像素 —— 比星层还难看见。
   改成**缩放为主**：一个占屏 46% 宽的光斑从 1.0 长到 1.2，半个周期就能看出来，
   而且 transform 缩放只走合成器，不重绘。 */
.nebula {
  position: absolute;
  inset: -25%;
  background:
    radial-gradient(closest-side, rgba(108, 92, 231, 0.42), transparent) 12% 18% / 46% 52% no-repeat,
    radial-gradient(closest-side, rgba(34, 211, 238, 0.26), transparent) 82% 10% / 40% 44% no-repeat,
    radial-gradient(closest-side, rgba(91, 141, 239, 0.32), transparent) 68% 82% / 52% 48% no-repeat,
    radial-gradient(closest-side, rgba(196, 92, 231, 0.20), transparent) 6% 88% / 38% 40% no-repeat;
  filter: blur(26px);
  animation: nebulaDrift 34s ease-in-out infinite alternate;
}
/* 只动 transform：blur 只算一次，之后交给合成器，不逐帧重绘 */
@keyframes nebulaDrift {
  from { transform: translate3d(-2.5%, -2%, 0) scale(1); }
  to   { transform: translate3d(2.5%, 2.5%, 0) scale(1.2); }
}

/* ── 星层 ── */
.stars {
  position: absolute;
  /* -560px：必须 ≥ 最大平铺边长（fore 层 521px），否则平移时边缘会露空 */
  inset: -560px;
  background-repeat: repeat;
  will-change: transform;
  animation: drift var(--dur) linear infinite;
}
@keyframes drift {
  /* 位移量 == 平铺尺寸 → 循环无缝 */
  to { transform: translate3d(var(--tx), var(--ty), 0); }
}

.stars.far {
  --dur: 96s; --tx: -210px; --ty: -170px;
  background-size: 210px 170px;
  background-image:
    radial-gradient(1px 1px at 23px 41px, rgba(255, 255, 255, 0.62), transparent 100%),
    radial-gradient(1px 1px at 148px 22px, rgba(174, 208, 255, 0.56), transparent 100%),
    radial-gradient(1px 1px at 89px 118px, rgba(255, 255, 255, 0.48), transparent 100%),
    radial-gradient(1px 1px at 187px 141px, rgba(255, 255, 255, 0.56), transparent 100%),
    radial-gradient(1px 1px at 56px 160px, rgba(255, 226, 200, 0.46), transparent 100%),
    radial-gradient(1px 1px at 12px 76px, rgba(255, 255, 255, 0.42), transparent 100%),
    radial-gradient(1px 1px at 121px 63px, rgba(255, 255, 255, 0.54), transparent 100%),
    radial-gradient(1px 1px at 198px 96px, rgba(174, 208, 255, 0.44), transparent 100%),
    radial-gradient(1px 1px at 74px 14px, rgba(255, 255, 255, 0.40), transparent 100%),
    radial-gradient(1px 1px at 163px 78px, rgba(210, 228, 255, 0.44), transparent 100%);
}

.stars.mid {
  --dur: 58s; --tx: -287px; --ty: -233px;
  background-size: 287px 233px;
  background-image:
    radial-gradient(1.4px 1.4px at 41px 88px, rgba(255, 255, 255, 0.78), transparent 100%),
    radial-gradient(1.4px 1.4px at 219px 34px, rgba(210, 228, 255, 0.70), transparent 100%),
    radial-gradient(1.4px 1.4px at 133px 176px, rgba(255, 255, 255, 0.62), transparent 100%),
    radial-gradient(1.4px 1.4px at 76px 209px, rgba(255, 236, 214, 0.56), transparent 100%),
    radial-gradient(1.4px 1.4px at 262px 148px, rgba(255, 255, 255, 0.68), transparent 100%),
    radial-gradient(1.4px 1.4px at 17px 20px, rgba(255, 255, 255, 0.58), transparent 100%),
    radial-gradient(1.4px 1.4px at 178px 106px, rgba(174, 208, 255, 0.60), transparent 100%),
    radial-gradient(1.4px 1.4px at 236px 196px, rgba(255, 255, 255, 0.52), transparent 100%);
}

.stars.near {
  --dur: 36s; --tx: -397px; --ty: -311px;
  background-size: 397px 311px;
  background-image:
    radial-gradient(2px 2px at 63px 122px, rgba(255, 255, 255, 1), transparent 100%),
    radial-gradient(2px 2px at 288px 47px, rgba(226, 238, 255, 0.95), transparent 100%),
    radial-gradient(1.8px 1.8px at 191px 254px, rgba(255, 255, 255, 0.88), transparent 100%),
    radial-gradient(1.8px 1.8px at 344px 189px, rgba(255, 240, 220, 0.82), transparent 100%),
    radial-gradient(1.6px 1.6px at 108px 33px, rgba(255, 255, 255, 0.76), transparent 100%),
    radial-gradient(1.6px 1.6px at 249px 132px, rgba(190, 220, 255, 0.74), transparent 100%),
    radial-gradient(1.8px 1.8px at 22px 200px, rgba(255, 255, 255, 0.80), transparent 100%);
}
/* 只让一层闪烁 —— 四层一起闪会像坏了，一层闪才像星星 */
.twinkle {
  animation: drift var(--dur) linear infinite, twinkle 4.6s ease-in-out infinite alternate;
}
@keyframes twinkle {
  from { opacity: 0.4; }
  to   { opacity: 1; }
}

/* ── 最前一层 ──
   最大最亮、跑得最快。存在的理由不是好看：上一版全是 1–1.8px 的暗淡小点，
   又小又慢又暗，三个因素叠起来就"没有动效"。大一点的亮星在余光里就能被登记到，
   它是让人"看见在动"的锚点。
   软边来自 radial-gradient 自己的透明收尾，不用 filter: blur（那个要每帧重绘）。 */
.stars.fore {
  --dur: 26s; --tx: -521px; --ty: -409px;
  background-size: 521px 409px;
  background-image:
    radial-gradient(2.6px 2.6px at 118px 92px, rgba(255, 255, 255, 0.62), transparent 78%),
    radial-gradient(2.4px 2.4px at 402px 268px, rgba(210, 232, 255, 0.56), transparent 78%),
    radial-gradient(2.8px 2.8px at 297px 371px, rgba(255, 246, 232, 0.52), transparent 78%),
    radial-gradient(2.2px 2.2px at 63px 322px, rgba(255, 255, 255, 0.46), transparent 78%),
    radial-gradient(2.4px 2.4px at 465px 118px, rgba(226, 238, 255, 0.44), transparent 78%);
}

/* ── 流星 ──
   上一版 17s / 23s 各一颗，一颗不到 2% 的时间可见 —— 几分钟才瞥见一次，
   等于没有。现在 9s / 13s / 21s 三颗，每颗可见约 1 秒。 */
.shooting {
  position: absolute;
  width: 190px;
  height: 2px;
  border-radius: 2px;
  background: linear-gradient(90deg, rgba(255, 255, 255, 0.95), rgba(255, 255, 255, 0));
  opacity: 0;
  filter: drop-shadow(0 0 5px rgba(190, 220, 255, 0.9));
}
.s1 { top: 7%;  left: 78%; animation: shoot 9s ease-in 1.2s infinite; }
/* 第二颗用另一套斜度。不能给同一个元素挂 shoot + shoot2：两条动画都写 transform，
   后一条会把前一条整个盖掉，前一条等于白写。 */
.s2 { top: 33%; left: 94%; animation: shoot2 13s ease-in 5s infinite; }
.s3 { top: 62%; left: 84%; animation: shoot 21s ease-in 12s infinite; }
/* 角度交给 keyframes 里的 rotate —— 两条流星斜度不同才不像复制粘贴 */
@keyframes shoot {
  0%   { opacity: 0; transform: translate3d(0, 0, 0) rotate(17deg); }
  2%   { opacity: 1; }
  11%  { opacity: 1; }
  13%  { opacity: 0; transform: translate3d(-680px, 232px, 0) rotate(17deg); }
  100% { opacity: 0; transform: translate3d(-680px, 232px, 0) rotate(17deg); }
}
@keyframes shoot2 {
  0%   { opacity: 0; transform: translate3d(0, 0, 0) rotate(27deg); }
  2%   { opacity: 1; }
  10%  { opacity: 1; }
  12%  { opacity: 0; transform: translate3d(-620px, 300px, 0) rotate(27deg); }
  100% { opacity: 0; transform: translate3d(-620px, 300px, 0) rotate(27deg); }
}

/* ── 压暗 ──
   星星在正文背后，亮度不能和文字抢。但上一版压得太狠（中心 0.62 + 竖向 0.45，
   叠起来把星点乘掉一半），这本身就是"看不见动"的一部分原因。现在中心收到 0.44，
   并且把压暗范围**收窄**到正文所在的中间带 —— 四边留给星星。 */
.scrim {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(105% 72% at 62% 50%, rgba(5, 7, 14, 0.44) 0%, rgba(5, 7, 14, 0.14) 100%),
    linear-gradient(180deg, rgba(5, 7, 14, 0.30), rgba(5, 7, 14, 0.16));
}

/* 尊重系统的"减少动态效果"：星空还在，但不再漂移/闪烁/划流星。
   `html:not(.motion-forced)` 是用户显式覆盖的出口（见 motion.ts 与 main.css）：
   用户按了"仍然显示动效"之后，这一条不再命中。 */
@media (prefers-reduced-motion: reduce) {
  html:not(.motion-forced) .nebula,
  html:not(.motion-forced) .stars,
  html:not(.motion-forced) .twinkle,
  html:not(.motion-forced) .shooting { animation: none !important; }
  html:not(.motion-forced) .shooting { display: none; }
}
</style>
