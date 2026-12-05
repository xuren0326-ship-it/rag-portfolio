# Python 接口与依赖小例子

给每个项目使用独立虚拟环境，可减少依赖版本冲突。使用 python -m venv .venv 之后再安装项目依赖。

发 POST 请求可以用 requests.post(url, json={"query": "例子"}, timeout=5)。timeout 避免接口长时间没有响应。HTTP 校验通过后可用 response.json() 解析响应，遇到返回非 JSON 时需要处理解析异常。