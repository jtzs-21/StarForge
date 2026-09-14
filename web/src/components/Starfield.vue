<script setup lang="ts">
/**
 * 星空背景（纯 CSS，无 canvas、无第三方库、无 JS 逐帧计算）。
 *
 * 四层星 + 一层星云。做法是网上那套标准写法：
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
 *   far    210×170     96s     2.2       1.3px
 *   mid    287×233     58s     5.0       1.6px
 *   near   397×311     36s    11.0       2.0px   ← 闪烁层
 *   fore   521×409     26s    20.0       2.6px   ← 最亮最大，视差的最前一层
 *
 * 四层速度比约 9:4:2:1，视差深度一眼能看出来。前景层刻意做得**更大更软**
 * （radial-gradient 的透明收尾自然发散，不用 filter: blur —— 那要每帧重绘
 * 一张 2000px 级的位图）。前景层移动最快，也最容易让人"看见在动"，
 * 这正是上一版缺的那个锚点。
 *
 * ── 下面是**浅色化之后的第二版**（配色从深空改成 Giftia 的暖调）──
 * 深色版是"白色星点在夜空上"；浅色底上那**整个反过来了**：
 * 白点在米白底上等于没有，所以星点改成**暖灰的暗点**（像纸面上的微尘），
 * 星云从紫/青换成陶土/浅杏，压暗层（`.scrim`）改成**提亮层**。
 * 平铺尺寸、周期、速度表、无缝做法**一律没动** —— 那些和配色无关。
 *
 * 星点是**暖灰暗点**：浅色底上白点等于没有。渐隐收到 88%（近/前层 90%/76%），
 * 收得比默认的 100% 紧 —— 默认收尾只剩一圈虚化的雾，1~1.6px 的小点糊不出实心核。
 */
</script>

<template>
  <div class="sky" aria-hidden="true">
    <div class="nebula" />
    <div class="stars far" />
    <div class="stars mid" />
    <div class="stars near twinkle" />
    <div class="stars fore" />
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
  /* 浅色版：暖白纸面。正上方略亮一点（原来那里是"大气外散射"的偏蓝，现在反过来了） */
  background: radial-gradient(120% 90% at 50% -10%, #FFFFFF 0%, #F9F6F2 55%, #F1EAE0 100%);
}

/* ── 星云 ──
   上一版 96s 里只平移 ±1.5%，实测 3 秒 0.1 像素 —— 比星层还难看见。
   改成**缩放为主**：一个占屏 46% 宽的光斑从 1.0 长到 1.2，半个周期就能看出来，
   而且 transform 缩放只走合成器，不重绘。

   浅色版：紫/青那对在米白底上像水渍，换成陶土 + 浅杏 + 暖黄，透明度也压到 1/3
   （浅色底上色斑比深色底上显眼得多）。 */
.nebula {
  position: absolute;
  inset: -25%;
  background:
    radial-gradient(closest-side, rgba(212, 120, 92, 0.14), transparent) 12% 18% / 46% 52% no-repeat,
    radial-gradient(closest-side, rgba(232, 168, 124, 0.16), transparent) 82% 10% / 40% 44% no-repeat,
    radial-gradient(closest-side, rgba(224, 200, 150, 0.14), transparent) 68% 82% / 52% 48% no-repeat,
    radial-gradient(closest-side, rgba(212, 120, 92, 0.10), transparent) 6% 88% / 38% 40% no-repeat;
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
    radial-gradient(1.3px 1.3px at 23px 41px, rgba(45, 36, 32, 0.50), transparent 88%),
    radial-gradient(1.3px 1.3px at 148px 22px, rgba(90, 74, 62, 0.44), transparent 88%),
    radial-gradient(1.3px 1.3px at 89px 118px, rgba(45, 36, 32, 0.40), transparent 88%),
    radial-gradient(1.3px 1.3px at 187px 141px, rgba(45, 36, 32, 0.46), transparent 88%),
    radial-gradient(1.3px 1.3px at 56px 160px, rgba(150, 105, 70, 0.42), transparent 88%),
    radial-gradient(1.3px 1.3px at 12px 76px, rgba(45, 36, 32, 0.36), transparent 88%),
    radial-gradient(1.3px 1.3px at 121px 63px, rgba(45, 36, 32, 0.44), transparent 88%),
    radial-gradient(1.3px 1.3px at 198px 96px, rgba(90, 74, 62, 0.40), transparent 88%),
    radial-gradient(1.3px 1.3px at 74px 14px, rgba(45, 36, 32, 0.36), transparent 88%),
    radial-gradient(1.3px 1.3px at 163px 78px, rgba(120, 96, 80, 0.40), transparent 88%);
}

.stars.mid {
  --dur: 58s; --tx: -287px; --ty: -233px;
  background-size: 287px 233px;
  background-image:
    radial-gradient(1.6px 1.6px at 41px 88px, rgba(45, 36, 32, 0.58), transparent 88%),
    radial-gradient(1.6px 1.6px at 219px 34px, rgba(90, 74, 62, 0.54), transparent 88%),
    radial-gradient(1.6px 1.6px at 133px 176px, rgba(45, 36, 32, 0.50), transparent 88%),
    radial-gradient(1.6px 1.6px at 76px 209px, rgba(156, 108, 70, 0.50), transparent 88%),
    radial-gradient(1.6px 1.6px at 262px 148px, rgba(45, 36, 32, 0.54), transparent 88%),
    radial-gradient(1.6px 1.6px at 17px 20px, rgba(45, 36, 32, 0.46), transparent 88%),
    radial-gradient(1.6px 1.6px at 178px 106px, rgba(100, 86, 74, 0.52), transparent 88%),
    radial-gradient(1.6px 1.6px at 236px 196px, rgba(45, 36, 32, 0.44), transparent 88%);
}

.stars.near {
  --dur: 36s; --tx: -397px; --ty: -311px;
  background-size: 397px 311px;
  background-image:
    radial-gradient(2px 2px at 63px 122px, rgba(45, 36, 32, 0.68), transparent 90%),
    radial-gradient(2px 2px at 288px 47px, rgba(78, 66, 56, 0.62), transparent 90%),
    radial-gradient(1.8px 1.8px at 191px 254px, rgba(45, 36, 32, 0.60), transparent 90%),
    radial-gradient(1.8px 1.8px at 344px 189px, rgba(176, 112, 70, 0.58), transparent 90%),
    radial-gradient(1.6px 1.6px at 108px 33px, rgba(45, 36, 32, 0.56), transparent 90%),
    radial-gradient(1.6px 1.6px at 249px 132px, rgba(110, 96, 84, 0.56), transparent 90%),
    radial-gradient(1.8px 1.8px at 22px 200px, rgba(45, 36, 32, 0.58), transparent 90%);
}
/* 只让一层闪烁 —— 四层一起闪会像坏了，一层闪才像星星 */
.twinkle {
  animation: drift var(--dur) linear infinite, twinkle 4.6s ease-in-out infinite alternate;
}
@keyframes twinkle {
  from { opacity: 0.45; }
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
    radial-gradient(2.6px 2.6px at 118px 92px, rgba(45, 36, 32, 0.54), transparent 76%),
    radial-gradient(2.4px 2.4px at 402px 268px, rgba(90, 76, 64, 0.48), transparent 76%),
    radial-gradient(2.8px 2.8px at 297px 371px, rgba(196, 132, 90, 0.48), transparent 76%),
    radial-gradient(2.2px 2.2px at 63px 322px, rgba(45, 36, 32, 0.44), transparent 76%),
    radial-gradient(2.4px 2.4px at 465px 118px, rgba(110, 96, 84, 0.44), transparent 76%);
}

/* ── 提亮（深色版叫「压暗」）──
   深色版这里是拿深色把中央压下去，免得星点和正文抢亮度；**浅色底上要反过来** ——
   中央提亮成接近纯白，正文落在干净的纸面上，四边留给星点。
   范围与深色版一致（只覆盖正文所在的中间带），换的只是颜色方向。

   强度压得很低：气泡本身是实色的，正文不会坐到星点上，这层只负责把视线引到中间。
   再高就把中央那片星洗没了 —— 两层叠加的实际遮盖率是 1-(1-a)(1-b)，不是简单相加。 */
.scrim {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(105% 72% at 62% 50%, rgba(255, 253, 250, 0.18) 0%, rgba(255, 253, 250, 0.03) 100%),
    linear-gradient(180deg, rgba(255, 253, 250, 0.10), rgba(255, 253, 250, 0.04));
}

/* 尊重系统的"减少动态效果"：星空还在，但不再漂移/闪烁。
   `html:not(.motion-forced)` 是用户显式覆盖的出口（见 motion.ts 与 main.css）：
   用户按了"仍然显示动效"之后，这一条不再命中。 */
@media (prefers-reduced-motion: reduce) {
  html:not(.motion-forced) .nebula,
  html:not(.motion-forced) .stars,
  html:not(.motion-forced) .twinkle { animation: none !important; }
}
</style>
