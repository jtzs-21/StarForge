import httpx
import trafilatura


def extract_text_from_html(html: str) -> str:
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()


def fetch_text(url: str, timeout: float = 15.0) -> str:
    #httpx.get 下载网页
    resp = httpx.get(
        url,
        timeout=timeout,
        #Mozilla/5.0：历史遗留。几乎所有浏览器都自称 Mozilla——因为早年只有 Mozilla 能看复杂网页，服务器只放行 Mozilla，后来所有浏览器为了不被拦都这么自称
        #Windows NT 10.0; Win64; x64：操作系统：Windows 10/11，64 位
        #AppleWebKit/537.36：渲染引擎：AppleWebKit（Chrome 的内核源于它）
        #KHTML, like Gecko：更早的历史：WebKit 源于 KHTML，又故意学 Gecko（Firefox 内核）——全是兼容性历史包袱
        #Chrome/126.0.0.0 Safari/537.36：具体的浏览器：Chrome 版本 126
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        },   #伪装成浏览器。很多网站会拒绝"没有浏览器身份"的请求（比如直接拒绝 Python 脚本），声明自己是浏览器能提高成功率
        follow_redirects=True,   #有些网址会跳转（如 http→https），这个参数让 httpx 自动跟着跳转
    )
    resp.raise_for_status()   #检查状态码,如果网页返回 404/403/500直接抛异常
    return extract_text_from_html(resp.text)
