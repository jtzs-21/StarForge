/**
 * 把文本写进剪贴板，返回是否成功。
 *
 * 为什么需要两条路径：`navigator.clipboard` **只在安全上下文里存在**，
 * 而"安全上下文"是 `https://` 或 `localhost/127.0.0.1`。这个项目的部署方式
 * 恰恰会踩到那条边：`python main.py` 起在 127.0.0.1，本机打开没问题，
 * 但**从局域网里另一台机器用 http://192.168.x.x 访问时**，那个 API 直接是
 * `undefined` —— 功能在这种用法下会彻底哑掉，而且只在别人的机器上复现。
 *
 * 所以先走标准 API，失败再退到 `execCommand('copy')`。后者已过时，
 * 但在上述环境里是唯一还能用的东西；两条都不行才如实返回 false，
 * 由调用方明确告诉用户"复制失败"，而不是默默什么都不发生。
 */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // 被权限策略拒了（或无头环境下文档没聚焦）——继续走兜底，不要在这里就放弃
  }

  try {
    const ta = document.createElement('textarea')
    ta.value = text
    // readonly 让它不会在 iOS 上弹键盘；移出视口则是为了避免页面跳动
    ta.setAttribute('readonly', '')
    ta.style.position = 'fixed'
    ta.style.top = '-1000px'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    // select() 之后再设一次区间：部分浏览器上 select() 对 textarea 不生效
    ta.setSelectionRange(0, ta.value.length)
    const ok = document.execCommand('copy')
    ta.remove()
    return ok
  } catch {
    return false
  }
}
