# Day 1 启动指南 — Adaptive AI Gateway MVP

## 第一步：Ollama 开放网络访问（必须）

打开 Ollama 设置界面，把 **"Expose Ollama to the network"** 开关打开。
开启后 Ollama 会监听 `0.0.0.0:11434`，Docker 容器才能访问到它。

**验证**（在 PowerShell 里执行）：
```powershell
curl http://localhost:11434/api/tags
```
能看到 JSON 里有你的模型列表就说明 OK。

---

## 第二步：填写 .env 里的 API 密钥

用文本编辑器打开 `.env`，填写你有的 API 密钥：

```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx   ← 必填，DeepSeek 平台获取
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx     ← 选填
ANTHROPIC_API_KEY=sk-ant-xxxxxxxx      ← 选填
```

没有的云端密钥先留 `your-xxx-api-key-here`，不影响本地模型运行。

---

## 第三步：把三个文件放到项目目录

确认以下结构：
```
C:\AI_Projects\Adaptive_AI_Gateway\CL\
├── docker-compose.yml
├── litellm_config.yaml
└── .env
```

---

## 第四步：在 WSL2 里启动服务

打开 WSL2 终端，执行：

```bash
# 进入项目目录（WSL2 访问 Windows 路径的方式）
cd /mnt/c/AI_Projects/Adaptive_AI_Gateway/CL

# 首次启动（会拉取镜像，需要一点时间）
docker compose up -d

# 查看启动状态
docker compose ps

# 实时查看 LiteLLM 日志（确认是否连上 Ollama）
docker compose logs -f litellm
```

---

## 第五步：验收检查

### ✅ 验收点 1：LiteLLM 能连上 Ollama

```bash
# 在 WSL2 里执行
curl http://localhost:4000/v1/models \
  -H "Authorization: Bearer sk-admin-gateway-2024"
```

返回的 JSON 里应该能看到 `local/qwen2.5-14b` 等模型名。

### ✅ 验收点 2：LiteLLM 能正常推理（本地模型）

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer sk-admin-gateway-2024" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local/qwen2.5-14b",
    "messages": [{"role": "user", "content": "你好，用一句话介绍你自己"}],
    "stream": false
  }'
```

### ✅ 验收点 3：Open WebUI 可以对话

浏览器打开 `http://localhost:3000`，注册账号，在模型选择下拉框里能看到
`local/qwen2.5-14b`、`cloud/deepseek-v3` 等，选一个发消息能正常回复。

### ✅ 验收点 4：LiteLLM 管理面板

浏览器打开 `http://localhost:4000/ui`，用主密钥 `sk-admin-gateway-2024` 登录，
能看到请求数量和 Token 消耗统计。

---

## 常见问题排查

### 问题：LiteLLM 连不上 Ollama（Connection refused）

原因：Ollama 没有开放网络，或 `host.docker.internal` 解析失败。

```bash
# 检查 Ollama 是否在监听 0.0.0.0
# 在 PowerShell 里执行：
netstat -an | findstr "11434"
# 应该看到 0.0.0.0:11434，而不是 127.0.0.1:11434
```

### 问题：镜像拉取慢

LiteLLM 和 Open WebUI 镜像都在 GitHub Container Registry（ghcr.io）。
如果拉取很慢，可以在 Docker Desktop 设置里配置镜像加速：
```
https://docker.mirrors.ustc.edu.cn
```

### 问题：Open WebUI 看不到模型

检查 Open WebUI 的环境变量是否正确：
```bash
docker compose exec open-webui env | grep OPENAI
```
应该看到 `OPENAI_API_BASE_URL=http://litellm:4000/v1`

### 停止所有服务

```bash
cd /mnt/c/AI_Projects/Adaptive_AI_Gateway/CL
docker compose down
```

---

## 完成 Day 1 后的状态

```
用户浏览器
    ↓ http://localhost:3000
Open WebUI（容器）
    ↓ http://litellm:4000/v1  [OpenAI 兼容格式]
LiteLLM Proxy（容器）
    ├── → http://host.docker.internal:11434  [Ollama, Windows 本机]
    ├── → https://api.deepseek.com
    └── → https://api.openai.com
```

Phase 1 铁三角打通！
