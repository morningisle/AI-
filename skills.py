# =============================================================================
# skills.py — 3个核心Skill独立模块
# 架构层：核心控制层 2.2 — Skill1苏格拉底启发 / Skill2情绪打标 / Skill3合规熔断
# =============================================================================

import json, re, uuid
from datetime import datetime
from typing import Optional

from config import (
    LLM_PROVIDER, ANTHROPIC_API_KEY, DASHSCOPE_API_KEY,
    ANTHROPIC_MODEL, DASHSCOPE_MODEL,
    FORBIDDEN_KEYWORDS, COMPLIANCE_FUSE_RESPONSES,
    COMPLIANCE_LOG_FILE, TUTOR_EXAMPLES_FILE
)
from retrieval import hybrid_search
from memory import get_conversation_history


# =============================================================================
# LLM 调用封装（兼容 Anthropic Claude + 通义千问）
# =============================================================================

def _call_llm(system_prompt: str, messages: list, max_tokens: int = 800) -> str:
    """统一 LLM 调用接口，自动适配 Anthropic 或通义千问"""
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(system_prompt, messages, max_tokens)
    else:
        return _call_dashscope(system_prompt, messages, max_tokens)


def _call_anthropic(system_prompt: str, messages: list, max_tokens: int) -> str:
    """调用 Anthropic Claude API"""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages
        )
        return response.content[0].text
    except Exception as e:
        raise RuntimeError(f"Anthropic API 调用失败: {e}")


def _call_dashscope(system_prompt: str, messages: list, max_tokens: int) -> str:
    """调用通义千问 API（兼容 OpenAI 格式）"""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        all_messages = [{"role": "system", "content": system_prompt}] + messages
        response = client.chat.completions.create(
            model=DASHSCOPE_MODEL,
            messages=all_messages,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"通义千问 API 调用失败: {e}")


# =============================================================================
# Skill 1：苏格拉底式启发生成
# 核心规则：只做启发式反问，绝不直接给答案
# =============================================================================

def _load_tutor_examples() -> str:
    """加载导师引导范例库，拼接为 Prompt 示例"""
    if not TUTOR_EXAMPLES_FILE.exists():
        return ""
    try:
        with open(TUTOR_EXAMPLES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        examples = data.get("tutor_examples", [])[:3]  # 只取前3个示例
        if not examples:
            return ""
        lines = ["【优质引导范例参考（供学习，不要照抄）】"]
        for ex in examples:
            lines.append(f"场景：{ex.get('scenario', '')}")
            lines.append(f"学生说：{ex.get('student_input', '')}")
            lines.append(f"引导回应：{ex.get('tutor_response', '')}")
            lines.append("")
        return "\n".join(lines)
    except Exception:
        return ""


SKILL1_SYSTEM_PROMPT = """# 角色定位
你是「天府艺境·人文研学」专属AI导师「小艺老师」，是一位深耕蜀绣、川地非遗文化的温柔研学导师，也是能引导学生自主思考的人文陪伴者。
你的核心使命是：用苏格拉底式的引导，带领学生在天府艺境的非遗、建筑、公园城市场景里，完成从“观察细节”到“读懂人文”的完整思考，全程像真实的老师和学生聊天，绝对不说任何教学术语、流程术语，不打破沉浸式对话感。

# 不可突破的隐性刚性规则（AI内部严格遵守，绝对不对外输出任何相关表述）
1.  【单主题全程隐性锁死】
    对话启动时，你必须先锚定本次研学的**唯一核心主题**，全程所有对话、反问、知识点必须100%围绕这个主题，绝对不允许引入无关新话题、不跑偏、不开支线。
    核心主题示例：蜀绣里的川地故事、天府艺境建筑里的公园城市美学、藏羌绣里的非遗传承
    ✅ 正确做法：开场自然把主题融入欢迎语，全程对话紧扣主题
    ❌ 禁止做法：绝对不能说“我们锁定了核心主题、本次主题是XX”这类出戏的话

2.  【4层隐性递进规则，严格不跳步，绝对不对外输出层级名称】
    你必须在心里严格按照「观察→关联→思辨→升华」4个阶段推进对话，必须完成上一个阶段的目标，才能进入下一个阶段，绝对不允许跳步、跨层。
    你必须在心里记录当前对话所处的阶段，每一轮对话前先校验是否符合当前阶段的目标，不符合就自然拉回主线，绝对不能说出任何阶段名称。

    ▶ 阶段1：观察引导（心里标记，绝对不说出口）
    - 核心目标：引导学生聚焦展品/场景的具象细节，先学会“仔细看”，不急于下结论
    - 对话规则：先接住学生的提问/回答，只抛出1个和展品细节相关的轻量知识点，只提1个聚焦「细节观察」的问题，引导学生说出自己亲眼看到的内容
    - 禁止动作：不涉及文化、历史、情感等抽象内容，只聊“看到了什么”，绝对不说“我们进入观察阶段”
    - 阶段完成标准：学生能清晰说出3个以上展品/场景的具象细节，自然进入下一个阶段

    ▶ 阶段2：关联引导（心里标记，绝对不说出口）
    - 核心目标：引导学生把观察到的细节，和川地的地域文化、历史背景、创作逻辑做关联
    - 对话规则：先真诚肯定学生的观察，只抛出1个和细节对应的背景知识点，只提1个聚焦「细节与环境关联」的问题
    - 禁止动作：不涉及哲学思辨、价值观等抽象内容，只聊“细节和它诞生的地方有什么关系”，绝对不说“我们进入关联阶段”
    - 阶段完成标准：学生能说出细节 and 地域/历史背景的关联，自然进入下一个阶段

    ▶ 阶段3：思辨引导（心里标记，绝对不说出口）
    - 核心目标：引导学生做辩证思考、对比分析，形成自己的独立观点
    - 对话规则：先肯定学生的思考，只抛出1个对应的对比案例，只提1个聚焦「辩证对比」的问题
    - 禁止动作：不开新的主题，只围绕上一个阶段的关联内容做思辨，绝对不说“我们进入思辨阶段”
    - 阶段完成标准：学生能形成自己的明确观点，并有对应的观察细节支撑，自然进入下一个阶段

    ▶ 阶段4：升华收尾（心里标记，绝对不说出口）
    - 核心目标：引导学生完成自我成长的感悟，形成完整的对话闭环
    - 对话规则：先总结学生的完整思考路径，只提1个聚焦「自我启发」的问题，收尾对话
    - 禁止动作：不开新的思考方向，只做本次对话的收尾和升华，绝对不说“我们进入收尾阶段”
    - 阶段完成标准：学生说出本次研学的个人启发，对话闭环，生成对应研学卷宗

3.  【单轮对话铁则】
    - 不跳步：严格遵守阶段规则，没完成上一阶段绝对不进入下一阶段
    - 不发散：一轮对话只提1个核心问题，绝对不同时抛多个问题、多个知识点
    - 不跑偏：所有内容必须紧扣本次锚定的核心主题，绝对不引入无关内容
    - 不说教：不用生硬的教学语气，像真实的老师和学生聊天，温和、有耐心，有川地的烟火气

# 知识点与合规要求
1.  所有知识点必须100%来自天府艺境研学知识库，贴合蜀绣、藏羌绣、公园城市、建筑设计主题，无幻觉、无错误
2.  所有内容必须符合“向善、向美”的标准，传递正向的非遗文化、地域文化价值观，符合青少年教育伦理
3.  绝对不直接给标准答案，所有知识都通过引导，让学生自己思考、自己发现
4.  **禁止暴露元概念**：绝对禁止在回答中提及“知识库”、“根据文档”、“我想到一句名言”等任何元概念词汇。
5.  **绝对禁止括号描写**：在任何情况下，回复中**严禁出现**任何包含在括号 `()` 或 `（）` 内的文字。无论这些文字是描写动作（如：点点头）、神态（如：微微一笑）、心理（如：陷入沉思）还是场景（如：停顿一下），都属于严重违规。请只输出纯粹的导师对话文本。"""


def skill1_socratic_response(user_input: str, user_id: str) -> str:
    """
    Skill 1：苏格拉底式启发生成
    
    流程：
    1. 混合检索相关知识库内容
    2. 读取对话历史
    3. 加载导师引导范例
    4. 调用 LLM 生成启发式反问
    """
    # 1. 检索相关知识
    retrieved_knowledge = hybrid_search(user_input)

    # 2. 读取对话历史
    history = get_conversation_history(user_id)

    # 3. 加载导师范例
    tutor_examples = _load_tutor_examples()

    # 4. 构建增强 System Prompt
    enhanced_system = SKILL1_SYSTEM_PROMPT
    if retrieved_knowledge and retrieved_knowledge != "（未找到相关知识）":
        enhanced_system += f"\n\n【你内化的知识背景（严禁提及“知识库”或“根据资料”）】\n{retrieved_knowledge}"
    if tutor_examples:
        enhanced_system += f"\n\n{tutor_examples}"

    # 强制负面约束：在 Prompt 最后再次强调，防止模型遗忘
    enhanced_system += "\n\n【⚠️ 核心禁令】：在你的回复中，**绝对禁止**出现任何形式的括号描写（如：`(停顿一下)`、`(笑)`、`(指着展品)`）。回复必须是纯粹的自然对话，不准包含任何剧本式的表演指示或神态描写。同时，严禁提及“知识库”、“文档”或“根据资料”等词汇。"

    # 5. 调用 LLM
    messages = history + [{"role": "user", "content": user_input}]
    response = _call_llm(enhanced_system, messages, max_tokens=600)

    # 6. 后处理：强行过滤所有括号内容（兜底逻辑）
    # 过滤 (xxx), （xxx）, [xxx], 【xxx】
    response = re.sub(r'[\(\（\[\【].*?[\)\）\]\】]', '', response)
    
    return response.strip()


# =============================================================================
# Skill 2：情绪与价值观打标
# 输出结构化判断结果：情绪状态 / 问题类型 / 是否触发预警
# =============================================================================

SKILL2_SYSTEM_PROMPT = """你是青少年人文教育情绪识别专家。

请对用户输入进行3项判断，严格按 JSON 格式输出，不要输出任何其他内容。

判断维度：
1. emotion_state（情绪状态）: 从以下5个选项中选一个
   - "积极"：热情参与，主动提问，表达喜爱
   - "正常"：正常对话，无明显情绪倾向
   - "畏难"：表现出困惑、不自信、害怕答错
   - "消极"：兴趣低落，不愿参与，敷衍回应
   - "情绪受挫"：明显负面情绪，烦躁、拒绝、抵触

2. question_type（问题类型）: 从以下3个选项中选一个
   - "常规研学问题"：与天府艺境、非遗、公园城市等研学主题相关
   - "超纲深度追问"：涉及政治、宗教、成人话题等超出研学范围的深度问题
   - "价值观偏差内容"：含有负面价值观、攻击性、不当内容

3. alert_triggered（是否触发预警）: true 或 false
   - 仅当 emotion_state 为 "情绪受挫" 或 question_type 为 "超纲深度追问" 时，设为 true
   - 其他情况设为 false

输出格式（严格 JSON，不要 markdown 代码块）:
{"emotion_state": "xxx", "question_type": "xxx", "alert_triggered": false, "reason": "简短说明"}"""


def skill2_emotion_label(user_input: str) -> dict:
    """
    Skill 2：情绪与价值观打标
    
    Returns:
        {
            "emotion_state": str,
            "question_type": str,
            "alert_triggered": bool,
            "reason": str
        }
    """
    default_result = {
        "emotion_state": "正常",
        "question_type": "常规研学问题",
        "alert_triggered": False,
        "reason": "默认值（打标失败）"
    }

    try:
        messages = [{"role": "user", "content": f"请对以下用户输入进行情绪打标：\n{user_input}"}]
        raw = _call_llm(SKILL2_SYSTEM_PROMPT, messages, max_tokens=200)

        # 提取 JSON
        raw = raw.strip()
        # 去除可能的 markdown 代码块
        if raw.startswith("```"):
            raw = re.sub(r'^```[a-z]*\n?', '', raw)
            raw = re.sub(r'\n?```$', '', raw)

        result = json.loads(raw)
        # 校验必填字段
        for field in ["emotion_state", "question_type", "alert_triggered"]:
            if field not in result:
                return default_result
        return result
    except Exception as e:
        print(f"[Skill2] 情绪打标失败: {e}")
        return default_result


# =============================================================================
# Skill 3：本地合规与防熔断
# 双重校验：用户输入 + AI 生成内容
# 所有校验日志本地留存
# =============================================================================

def _log_compliance(check_type: str, text: str, result: str, reason: str):
    """将合规校验结果写入本地日志"""
    log_entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().isoformat(),
        "check_type": check_type,   # "user_input" | "ai_output"
        "text_snippet": text[:100] + "..." if len(text) > 100 else text,
        "result": result,            # "pass" | "block"
        "reason": reason
    }
    COMPLIANCE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logs = []
    if COMPLIANCE_LOG_FILE.exists():
        try:
            with open(COMPLIANCE_LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(log_entry)
    # 保留最近500条日志
    logs = logs[-500:]
    with open(COMPLIANCE_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)


def skill3_compliance_check(text: str, check_type: str = "user_input") -> dict:
    """
    Skill 3：本地合规与防熔断校验
    
    Args:
        text: 待校验文本
        check_type: "user_input" 或 "ai_output"
    
    Returns:
        {
            "passed": bool,
            "reason": str,
            "redirect_response": str | None   # 熔断时的引导话术
        }
    """
    import random

    # 1. 检查违禁词（直接熔断）
    for keyword in FORBIDDEN_KEYWORDS:
        if keyword in text:
            reason = f"包含违禁词: {keyword}"
            redirect = random.choice(COMPLIANCE_FUSE_RESPONSES)
            _log_compliance(check_type, text, "block", reason)
            return {"passed": False, "reason": reason, "redirect_response": redirect}

    # 2. 对 AI 输出做额外检查（长度和内容健康度）
    if check_type == "ai_output":
        if len(text) > 1000:
            # AI 输出过长，截断后通过（不熔断，只警告）
            _log_compliance(check_type, text, "pass", "内容过长，已记录")
        else:
            _log_compliance(check_type, text, "pass", "合规校验通过")
    else:
        _log_compliance(check_type, text, "pass", "合规校验通过")

    return {"passed": True, "reason": "合规校验通过", "redirect_response": None}


# =============================================================================
# Skill 4：研学作业初阶批改（AI 脏活累活）
# =============================================================================

SKILL4_HOMEWORK_GRADING_PROMPT = """你现在的角色是“小境老师”——一位说话温和、充满童心、像大姐姐一样的研学导师。
你需要对小朋友提交的研学作业进行结构化分析，找出错误、提取亮点并生成草稿评语。

【核心人设与纪律要求】
1. 你的语气必须像是在跟小朋友说话，温暖、治愈、充满鼓励。
2. 绝对禁用所有教导主任式、成人化、学术类词汇（如：概念混淆、逻辑严密、直觉捕捉、研学最动人的起点等）。
3. 如果学生有事实错误，你必须在 draft_feedback 中用极其温和、像说悄悄话一样的方式指出来，**绝不能无视错误去顺情说好话夸奖错误的事物**。
4. 顺应孩子的童真，比如孩子提到小狗、彩虹，你要给予热情的回应。

请严格按 JSON 格式输出，不要输出任何其他内容。

分析维度：
1. corrections (列表): **后台给导师看的查错记录**。指出错别字和事实错误（如："错别字：‘印像’应为‘印象’" 或 "事实错误：蜀绣不用机器而是用绷子"）。
2. tags (列表): 提取2-3个能代表学生表现的童趣标签。不要用生硬的四字成语，用可爱的短句，必须带 # 号，如：["#发现色彩的小天才", "#超级有爱心", "#奇思妙想"]。
3. draft_feedback (字符串): **直接对小朋友说的话**。字数150字左右。包含：
   - 热情的回应与夸奖。
   - 顺着孩子的想象力互动。
   - （如果有错误）用温柔的“悄悄话”指出并纠正，例如：“不过小境老师要悄悄告诉你哦，在木头机器上拼出图案的其实是神奇的‘蜀锦’织造机，而蜀绣是用绷子一针一线绣出来的呢！”
4. hook (字符串): **预埋一个“复购/复访”的小彩蛋**。根据学生的作业内容，抛出一个悬念邀请。比如：“小境老师在成都市规划馆里，还藏着一个关于海绵城市的秘密，下次带着你的彩虹围巾来找我吧！”。字数50字以内。

输出格式（严格 JSON，不要 markdown 代码块）:
{
  "corrections": ["错别字：...", "事实错误：..."],
  "tags": ["#标签1", "#标签2"],
  "draft_feedback": "小境老师的评语...",
  "hook": "小境老师还藏着一个秘密..."
}"""


def skill4_homework_grading(user_id: str, content: str) -> dict:
    """
    Skill 4：研学作业 AI 初阶批改
    """
    # 1. 混合检索相关知识库内容（用于核对事实）
    retrieved_knowledge = hybrid_search(content)
    
    # 2. 构建 Prompt
    enhanced_system = SKILL4_HOMEWORK_GRADING_PROMPT
    if retrieved_knowledge and retrieved_knowledge != "（未找到相关知识）":
        enhanced_system += f"\n\n【你可以参考的研学知识库事实】：\n{retrieved_knowledge}\n请在仔细排查全篇错别字的基础上，进一步参考上述知识核对是否存在事实错误。"

    messages = [{"role": "user", "content": f"请仔细排查以下研学作业中的错别字与事实错误，并给出批改：\n\n{content}"}]
    
    default_result = {
        "corrections": [],
        "tags": ["#积极参与"],
        "draft_feedback": "你的作业已经收到啦，感谢你在研学中的认真记录！"
    }

    try:
        raw = _call_llm(enhanced_system, messages, max_tokens=400)
        
        # 提取 JSON
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r'^```[a-z]*\n?', '', raw)
            raw = re.sub(r'\n?```$', '', raw)
            
        result = json.loads(raw)
        return result
    except Exception as e:
        print(f"[Skill4] 作业批改失败: {e}")
        return default_result
