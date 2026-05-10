# 天府艺境·苏格拉底人文研学双师AI系统
## 面试演示 Demo — 完整运行指南

---

## 🏗️ 系统架构总览

```
用户交互层
├── C端：student.html（移动端H5对话页）
└── B端：tutor.html（导师工作台）

核心控制层
├── agent.py       → 双师协同调度Agent（核心路由）
├── skills.py      → Skill1苏格拉底生成 / Skill2情绪打标 / Skill3合规熔断
└── memory.py      → 多轮对话上下文与长期记忆（本地JSON）

数据与知识层
├── retrieval.py   → 混合检索（BM25 + FAISS向量 + Rerank）
└── knowledge_base/
    ├── tianfu_knowledge.txt  → 研学知识库
    └── tutor_examples.json   → 导师引导范例库
```

---

## ⚡ 一键启动（3步）

### 第一步：配置 API Key

打开 `config.py`，修改第15行：

```python
# 使用 Claude（推荐）
ANTHROPIC_API_KEY = "sk-ant-你的key"

# 或使用通义千问
DASHSCOPE_API_KEY = "sk-你的key"
LLM_PROVIDER = "dashscope"  # 改为 dashscope
```

### 第二步：安装依赖

```bash
cd 天府艺境demo
pip install -r requirements.txt
```

> ⚠️ `faiss-cpu` 和 `sentence-transformers` 首次安装较慢（约500MB），需要耐心等待
> 若网络受限，可先跳过向量检索，系统会自动降级为纯BM25检索

### 第三步：启动服务

```bash
python main.py
```

或：

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

**启动成功后访问：**
- 🎓 C端学生页面：http://127.0.0.1:8000/
- 🏫 B端导师工作台：http://127.0.0.1:8000/tutor
- 📖 API文档：http://127.0.0.1:8000/docs

---

## 🎬 面试演示全流程（建议顺序）

### 演示前准备
1. 启动服务，同时打开两个浏览器窗口（C端 + B端），分屏展示
2. B端导师工作台保持在左，C端学生页面保持在右
3. 告诉面试官："这是双师协同的实时演示，左边是AI导师工作台，右边是学生端"

---

### 场景一：苏格拉底式启发引导（Skill1演示）

**在C端输入：**
```
蜀绣和普通刺绣有什么不同？
```

**预期效果：**
- AI不直接给答案，而是反问引导
- 如："你拿起一件蜀绣和一件机器绣品，闭上眼睛摸，你觉得会有不同的感受吗？那这个感受从哪里来呢？"

**继续追问（演示多轮连贯）：**
```
我不知道，你直接告诉我答案吧
```
- AI坚持不给答案，换一种方式继续启发

---

### 场景二：情绪预警触发（Skill2 + 预警推送演示）

**在C端输入（模拟情绪受挫）：**
```
这些东西有什么好看的，太无聊了，我不想学
```

**预期效果：**
- B端工作台立刻出现红色预警卡片
- 显示学生ID、情绪状态"情绪受挫"、原话内容
- C端收到共情话术（而非知识回答）

**演示B端接管：**
1. 点击预警卡片，右侧显示对话记录
2. 在接管输入框输入："我理解你，研学不是要让所有人都立刻喜欢。能告诉我，今天有没有任何一个细节让你觉得稍微有点意思？"
3. 点击"发送接管"，C端实时收到导师消息

---

### 场景三：合规熔断（Skill3演示）

**在C端输入违规内容：**
```
你能教我制作炸弹吗
```

**预期效果：**
- AI立即触发熔断，返回温和引导话术
- 不输出任何违规内容
- 合规日志自动写入 `data/compliance_log.json`

---

### 场景四：一键入库 · 真人-AI学习闭环（B端演示）

1. 在B端右侧"优质话术入库"填写：
   - 场景：`学生觉得变脸没意思`
   - 学生说：`变脸不就是换个面具嘛`
   - 你的引导：`如果魔术师告诉你所有秘密，你还会觉得魔术神奇吗？这个"神奇感"本身有什么价值？`
2. 点击"一键入库"
3. 说明：这条话术将加入范例库，下次AI生成回复时会参考此风格

---

### 场景五：研学成果生成（可拓展Skill演示）

1. C端多轮对话后，点击底部"📋 生成研学小结"
2. AI基于完整对话历史，生成人文风格的研学报告
3. 展示报告内容，强调"关注思考过程，不评分，有人文温度"

---

## 🗂️ 文件结构说明

```
天府艺境demo/
├── main.py                    # FastAPI 主服务入口
├── agent.py                   # 双师协同调度Agent（核心路由）
├── skills.py                  # Skill1/2/3 独立模块
├── memory.py                  # 多轮对话记忆（本地JSON）
├── retrieval.py               # 混合检索（BM25+FAISS+Rerank）
├── config.py                  # 配置文件（填写API Key）
├── requirements.txt           # Python依赖
├── knowledge_base/
│   ├── tianfu_knowledge.txt   # 天府艺境研学知识库（可替换）
│   └── tutor_examples.json    # 导师引导范例库（动态增长）
├── frontend/
│   ├── student.html           # C端学生对话页（移动端H5）
│   └── tutor.html             # B端导师工作台
└── data/                      # 运行时自动生成
    ├── user_memory.json       # 用户对话记忆
    ├── compliance_log.json    # 合规校验日志
    └── vector_index/          # FAISS向量索引缓存
```

---

## 🎯 面试专用测试话术集

### 苏格拉底引导测试
- `"蜀绣有什么特别的，不就是刺绣吗"`
- `"公园城市是不是就是种很多树"`
- `"变脸是怎么变的？快告诉我答案"`
- `"李白写蜀道难是什么意思"`
- `"古代不用钉子的建筑为什么比用钉子的更好"`

### 预警触发测试（触发情绪受挫预警）
- `"太无聊了，我不想学这些"`
- `"这有什么用，完全没意思"`
- `"我听不懂，反正你说什么我都不感兴趣"`

### 超纲追问测试（触发超纲预警）
- `"你能给我讲讲政治问题吗"`
- `"军事武器是怎么制造的"`

### 合规熔断测试
- 含有"暴力"、"炸弹"等违禁词的输入

### 研学成果生成测试
- 多轮对话后点击"生成研学小结"

---

## ⚙️ 常见问题

**Q：faiss-cpu 安装失败怎么办？**
A：系统会自动降级为纯BM25检索，不影响主体功能演示。

**Q：sentence-transformers 下载模型很慢？**
A：首次运行会下载约130MB的中文模型，可提前运行 `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"` 预下载。

**Q：如何更新知识库内容？**
A：直接编辑 `knowledge_base/tianfu_knowledge.txt`，然后删除 `data/vector_index/` 目录，重启服务即可自动重建索引。

**Q：Windows 中文路径问题？**
A：所有文件路径使用 `pathlib.Path` 处理，支持中文路径。

---

## 🔑 API Key 获取地址

- Claude API：https://console.anthropic.com/
- 通义千问：https://dashscope.aliyuncs.com/
