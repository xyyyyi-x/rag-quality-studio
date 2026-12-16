# Docker 真实离线实测记录

日期：2026-12-16。此前开发机守护进程不可用；用户手动启动 Docker Desktop 后完成以下**真实容器实测**，不再是“仅提交 Dockerfile”。

## 环境与镜像

- Docker client/server `29.9.2`，API `1.56`，`desktop-linux`，Linux 容器，20 CPU，引擎可见约1.99GB内存。
- 构建命令：`docker build --progress=plain -t rag-quality-studio:v2-offline-test .`
- 镜像：`rag-quality-studio:v2-offline-test`，image ID `sha256:54b5ae26bd24ca22577ab595431aa713e6857ab0cb1d1920cfa4ac92ef5698fe`，大小约617MB（含 `[dev,web]` 测试/网页依赖，未做多阶段瘦身）。镜像仅本地，未推送到任何registry。
- `.dockerignore` 排除 `.env`、`.env.*`、`.git`、`.venv`、`.cache`、`runtime`等；构建上下文只复制明确需要的源码/配置/数据/报告/测试。容器内检查 `/app/.env` 不存在、`RQS_OFFLINE=1`、API key configured=NO。

## 实际命令与结果

```text
docker run --rm --entrypoint python rag-quality-studio:v2-offline-test -m pytest -q -o addopts=''
175 passed in 5.23s        (容器内退出码0)

docker run --rm rag-quality-studio:v2-offline-test      # 默认 python -m rag_quality_studio.cli check-config
root: /app
API key configured: NO (value hidden)
model: deepseek-flash; judge_model: deepseek-flash; offline: True
docs: 12; chunks: 62; eval cases: 60
answerable: 48; unanswerable: 12
exit 0
```

- 容器测试只走离线/ Fake transport，无真实API Key、无付费调用；验证的是Linux Python3.12环境中安装、CLI配置检查、离线单测/集成测试。
- 构建过程中真实发现并修复了两个容器化问题：①普通wheel安装把包放到site-packages导致项目`ROOT`解析到`/usr/local/lib/python3.12`，改为editable安装让源码根为`/app`；②测试需要已保存的`reports/`夹具，补齐只读报告复制。修正后以上命令通过。
- 边界：这是本地Linux容器离线测试，不是生产容器安全审计/K8s压测/公网部署；镜像以root运行且未做多阶段瘦身，不能宣称生产级加固。
