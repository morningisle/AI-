# =============================================================================
# agent.py — 双师协同调度Agent（核心路由）
# 架构层：核心控制层 2.1 — 双师协同调度Agent
# 职责：所有 C 端请求的唯一入口，并行触发3个Skill，按结果做路由决策
# =============================================================================

import asyncio
import json
import random
import uuid
from datetime import datetime
from typing import Optional

from config import (
    ALERT_EMOTION_STATES, ALERT_QUESTION_TYPES,
    MILD_FRUSTRATION_KEYWORDS, SEVERE_FRUSTRATION_KEYWORDS,
    MILD_EMPATHY_RESPONSES, SEVERE_EMPATHY_RESPONSES
)
from memory import (
    append_message, append_alert, get_user_memory,
    get_all_users_with_alerts, mark_alert_handled,
    add_homework
)
from skills import skill1_socratic_response, skill2_emotion_label, skill3_compliance_check, skill4_homework_grading

# 全局预警队列（B端导师工作台实时读取）
_pending_alerts: list = []
_alert_lock = asyncio.Lock()


async def _get_alerts() -> list:
    """获取当前所有待处理预警（B端导师工作台轮询此接口）"""
    async with _alert_lock:
        return list(_pending_alerts)


async def _add_alert(alert: dict):
    """添加预警到队列（线程安全）"""
    async with _alert_lock:
        _pending_alerts.append(alert)
        # 保留最近50条预警
        if len(_pending_alerts) > 50:
            _pending_alerts.pop(0)


async def process_student_message(user_id: str, user_input: str) -> dict:
    """
    双师协同调度Agent — 核心路由主函数
    
    固定执行流程：
    1. 读取用户多轮对话上下文记忆
    2. 并行触发 Skill2（情绪打标）和 Skill3（合规校验）
    3. 按结果做路由决策：
       a. 合规不通过 → Skill3 熔断，返回合规引导话术
       b. 情绪受挫/超纲追问 → 推送预警到 B 端，返回共情话术
       c. 常规研学对话 → 调用 Skill1 生成启发式反问
    4. 写入对话记忆
    
    Args:
        user_id: 用户唯一标识
        user_input: 用户输入文本
    
    Returns:
        {
            "reply": str,           # 返回给 C 端的回复
            "route": str,           # 路由决策 ("compliance_block" | "alert_empathy" | "socratic")
            "emotion": dict,        # Skill2 打标结果
            "alert_triggered": bool # 是否触发预警
        }
    """
    # Step 1: 写入用户消息到记忆
    append_message(user_id, "user", user_input)

    # Step 2: 并行执行 Skill2 + Skill3（不阻塞，同时运行）
    loop = asyncio.get_event_loop()

    skill2_future = loop.run_in_executor(None, skill2_emotion_label, user_input)
    skill3_future = loop.run_in_executor(None, skill3_compliance_check, user_input, "user_input")

    emotion_result, compliance_result = await asyncio.gather(skill2_future, skill3_future)

    # =========================================================
    # 路由决策 1：合规校验不通过 → 熔断拦截
    # =========================================================
    if not compliance_result["passed"]:
        redirect_response = compliance_result["redirect_response"]
        append_message(user_id, "assistant", redirect_response, emotion=emotion_result)
        return {
            "reply": redirect_response,
            "route": "compliance_block",
            "emotion": emotion_result,
            "alert_triggered": False
        }

    # =========================================================
    # 路由决策 2：分级情绪安抚（畏难/抵触）
    # =========================================================
    # 检查显式关键词匹配
    is_severe_frustration = any(k in user_input for k in SEVERE_FRUSTRATION_KEYWORDS)
    is_mild_frustration = any(k in user_input for k in MILD_FRUSTRATION_KEYWORDS)
    
    emotion_state = emotion_result.get("emotion_state", "正常")
    alert_triggered = emotion_result.get("alert_triggered", False)

    # 综合判定是否触发预警
    should_alert = (
        is_severe_frustration or 
        is_mild_frustration or 
        emotion_state in ALERT_EMOTION_STATES or
        alert_triggered
    )

    if should_alert:
        # 构建预警数据包
        alert_id = str(uuid.uuid4())[:12]
        alert_package = {
            "id": alert_id,
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "emotion_state": "严重抵触" if is_severe_frustration else emotion_state,
            "question_type": emotion_result.get("question_type", "常规研学问题"),
            "user_input": user_input,
            "handled": False
        }

        # 推送预警到B端
        await _add_alert(alert_package)
        append_alert(user_id, alert_package)

        # 分级选择共情话术
        if is_severe_frustration:
            empathy_reply = random.choice(SEVERE_EMPATHY_RESPONSES)
        elif is_mild_frustration:
            empathy_reply = random.choice(MILD_EMPATHY_RESPONSES)
        else:
            # LLM 判定的常规情绪受挫
            empathy_reply = random.choice(MILD_EMPATHY_RESPONSES)

        append_message(user_id, "assistant", empathy_reply, emotion=emotion_result)

        return {
            "reply": empathy_reply,
            "route": "alert_empathy",
            "emotion": emotion_result,
            "alert_triggered": True
        }

    # =========================================================
    # 路由决策 3：常规研学对话 → Skill1 苏格拉底式启发
    # =========================================================
    skill1_future = loop.run_in_executor(None, skill1_socratic_response, user_input, user_id)
    ai_reply = await skill1_future

    # 对 AI 生成内容做二次合规校验
    ai_compliance = await loop.run_in_executor(
        None, skill3_compliance_check, ai_reply, "ai_output"
    )
    if not ai_compliance["passed"]:
        ai_reply = ai_compliance["redirect_response"]

    append_message(user_id, "assistant", ai_reply, emotion=emotion_result)

    return {
        "reply": ai_reply,
        "route": "socratic",
        "emotion": emotion_result,
        "alert_triggered": False
    }


async def tutor_takeover(user_id: str, tutor_message: str, alert_id: Optional[str] = None) -> dict:
    """
    B 端导师人工接管
    
    导师发送的内容直接返回给 C 端，同时写入对话记忆
    如果提供了 alert_id，标记该预警为已处理
    """
    # 写入导师消息（role="tutor"）
    append_message(user_id, "tutor", tutor_message)

    # 标记预警为已处理
    if alert_id:
        mark_alert_handled(user_id, alert_id)
        # 同时从内存队列移除
        async with _alert_lock:
            for alert in _pending_alerts:
                if alert.get("id") == alert_id:
                    alert["handled"] = True
                    break

    return {
        "reply": tutor_message,
        "user_id": user_id,
        "route": "tutor_takeover",
        "timestamp": datetime.now().isoformat()
    }


async def get_pending_alerts() -> list:
    """获取所有待处理预警列表（B端工作台轮询）"""
    return await _get_alerts()


async def get_alert_conversation(user_id: str) -> dict:
    """获取指定用户的完整对话记录（B端查看用）"""
    from memory import get_all_conversations
    conversations = get_all_conversations(user_id)
    return {
        "user_id": user_id,
        "conversations": conversations,
        "total": len(conversations)
    }


# =============================================================================
# 可拓展业务 Skill — 研学成果产出（2.3）
# 基于完整对话历史，生成纯文本人文风格研学小结
# =============================================================================

SUMMARY_SYSTEM_PROMPT = """你是天府艺境人文研学卷宗撰写助手。

# 研学卷宗生成规则
1.  卷宗必须严格对应本次对话的4个思考阶段，是学生思考过程的真实沉淀，不是流水账。
2.  固定结构：
    - 【研学印记】：提炼学生在本次研学中的关键观察，贴合天府艺境场景。
    - 【思考火花】：记录学生的关键观点和AI引导的核心知识背景，体现思考过程。
    - 【辩证感悟】：总结学生在对比思辨中的独立见解。
    - 【成长收获】：总结学生从“寻求答案”到“主动思考”的成长变化。
    - 【延伸小问题】：紧扣本次研学主题，提出1个可延伸探究的问题。
3.  必须100%紧扣本次对话的核心主题，不发散、不套话，每一句话都有学生的真实思考支撑。
4.  语言风格：专业、有温度，结构名称要温柔有温度，不用生硬的教学术语，同时保持学生视角，不生硬、不说教。"""


async def generate_study_summary(user_id: str) -> str:
    """
    可拓展业务Skill — 研学成果产出
    基于用户完整对话历史，生成人文风格研学小结
    """
    from memory import get_all_conversations
    from skills import _call_llm

    conversations = get_all_conversations(user_id)
    if not conversations:
        return "暂无对话记录，无法生成研学小结。请先和伴学助手聊一聊天府艺境的探索感受吧！"

    # 构建对话摘要文本
    conv_text = ""
    for msg in conversations:
        role_name = {
            "user": "【学生】",
            "assistant": "【AI伴学】",
            "tutor": "【导师】"
        }.get(msg["role"], "【未知】")
        conv_text += f"{role_name}: {msg['content']}\n"

    messages = [{"role": "user", "content": f"请基于以下对话记录生成研学小结：\n\n{conv_text}"}]

    loop = asyncio.get_event_loop()
    summary = await loop.run_in_executor(
        None,
        lambda: _call_llm(SUMMARY_SYSTEM_PROMPT, messages, max_tokens=800)
    )
    return summary


# =============================================================================
# 作业批改业务逻辑
# =============================================================================

async def process_homework_submission(user_id: str, content: str) -> dict:
    """
    处理学生提交的作业
    1. 调用 Skill4 进行 AI 初阶批改
    2. 存入 memory 的 homeworks 列表，等待导师确认
    """
    loop = asyncio.get_event_loop()
    
    # 1. 调用 AI 初阶批改
    grading_result = await loop.run_in_executor(
        None, skill4_homework_grading, user_id, content
    )
    
    # 2. 存入本地记忆
    hw_id = await loop.run_in_executor(
        None, add_homework, user_id, content, grading_result
    )
    
    return {
        "success": True,
        "hw_id": hw_id,
        "grading_result": grading_result,
        "message": "作业已提交，等待导师最终确认"
    }
