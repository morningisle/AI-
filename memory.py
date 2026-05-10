# =============================================================================
# memory.py — 多轮对话上下文与长期记忆模块
# 架构层：核心控制层 2.4 — 多轮对话上下文与长期记忆
# 存储方式：本地 JSON 文件，按用户 ID 隔离，支持 10+ 轮连贯记忆
# =============================================================================

import json
import os
import threading
from datetime import datetime
from typing import Optional
from config import MEMORY_FILE, MAX_HISTORY_TURNS

# 线程锁，防止并发写入冲突
_lock = threading.Lock()


def _load_all() -> dict:
    """加载全量内存文件"""
    if not MEMORY_FILE.exists():
        MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        return {}
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {}


def _save_all(data: dict):
    """保存全量内存文件（线程安全）"""
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_user_memory(user_id: str) -> dict:
    """
    读取指定用户的完整记忆对象
    
    返回结构：
    {
      "user_id": str,
      "conversations": [
        {
          "role": "user"|"assistant"|"tutor",
          "content": str,
          "timestamp": str,
          "emotion": {          # Skill2 打标结果（可选）
            "state": str,       # 情绪状态
            "question_type": str,
            "alert_triggered": bool
          }
        }
      ],
      "alert_history": [...],   # 历史预警记录
      "created_at": str,
      "last_active": str
    }
    """
    with _lock:
        all_data = _load_all()
        if user_id not in all_data:
            all_data[user_id] = {
                "user_id": user_id,
                "conversations": [],
                "alert_history": [],
                "homeworks": [],
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat()
            }
            _save_all(all_data)
        return all_data[user_id]


def append_message(user_id: str, role: str, content: str,
                   emotion: Optional[dict] = None):
    """
    追加一条消息到用户对话历史
    
    Args:
        user_id: 用户唯一标识
        role: "user" | "assistant" | "tutor"（导师人工接管）
        content: 消息内容
        emotion: Skill2 情绪打标结果（可选）
    """
    with _lock:
        all_data = _load_all()
        if user_id not in all_data:
            all_data[user_id] = {
                "user_id": user_id,
                "conversations": [],
                "alert_history": [],
                "homeworks": [],
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat()
            }
        
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        if emotion:
            msg["emotion"] = emotion
        
        all_data[user_id]["conversations"].append(msg)
        all_data[user_id]["last_active"] = datetime.now().isoformat()
        
        # 保持不超过 MAX_HISTORY_TURNS * 2 条记录（用户+助手各算1条）
        max_msgs = MAX_HISTORY_TURNS * 2
        if len(all_data[user_id]["conversations"]) > max_msgs:
            # 保留最新的 max_msgs 条
            all_data[user_id]["conversations"] = \
                all_data[user_id]["conversations"][-max_msgs:]
        
        _save_all(all_data)


def append_alert(user_id: str, alert: dict):
    """
    追加一条预警记录到用户的预警历史
    
    Args:
        user_id: 用户唯一标识
        alert: 预警信息字典
    """
    with _lock:
        all_data = _load_all()
        if user_id not in all_data:
            return
        all_data[user_id]["alert_history"].append(alert)
        all_data[user_id]["last_active"] = datetime.now().isoformat()
        _save_all(all_data)


def get_conversation_history(user_id: str, last_n: int = MAX_HISTORY_TURNS) -> list:
    """
    获取用户最近 N 轮对话历史，用于 LLM 上下文构造
    
    返回格式（OpenAI/Anthropic 兼容）：
    [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """
    mem = get_user_memory(user_id)
    conversations = mem.get("conversations", [])
    
    # 只取最近 N 轮，每轮 = 用户+助手各1条
    recent = conversations[-(last_n * 2):]
    
    # 转换为 LLM 标准格式（tutor 角色映射为 assistant）
    result = []
    for msg in recent:
        role = msg["role"]
        if role == "tutor":
            role = "assistant"
        result.append({
            "role": role,
            "content": msg["content"]
        })
    return result


def get_all_users_with_alerts() -> list:
    """
    获取所有有未处理预警的用户列表（用于 B 端导师工作台）
    
    返回：[{user_id, latest_alert, conversation_snippet, ...}]
    """
    with _lock:
        all_data = _load_all()
    
    result = []
    for user_id, mem in all_data.items():
        alerts = mem.get("alert_history", [])
        # 找未处理的预警
        unhandled = [a for a in alerts if not a.get("handled", False)]
        if unhandled:
            latest_alert = unhandled[-1]
            # 获取对话片段
            conversations = mem.get("conversations", [])
            snippet = conversations[-4:] if len(conversations) >= 4 else conversations
            result.append({
                "user_id": user_id,
                "latest_alert": latest_alert,
                "conversation_snippet": snippet,
                "total_alerts": len(unhandled),
                "last_active": mem.get("last_active", "")
            })
    
    # 按最后活跃时间倒序
    result.sort(key=lambda x: x.get("last_active", ""), reverse=True)
    return result


def mark_alert_handled(user_id: str, alert_id: str):
    """标记某个预警为已处理"""
    with _lock:
        all_data = _load_all()
        if user_id in all_data:
            for alert in all_data[user_id].get("alert_history", []):
                if alert.get("id") == alert_id:
                    alert["handled"] = True
                    alert["handled_at"] = datetime.now().isoformat()
            _save_all(all_data)


def get_all_conversations(user_id: str) -> list:
    """获取某用户的完整对话历史（用于研学成果生成）"""
    mem = get_user_memory(user_id)
    return mem.get("conversations", [])


def list_all_user_ids() -> list:
    """列出所有用户ID"""
    with _lock:
        all_data = _load_all()
    return list(all_data.keys())


def add_homework(user_id: str, content: str, grading_result: dict) -> str:
    """添加一条新的作业记录"""
    import uuid
    hw_id = f"hw_{str(uuid.uuid4())[:8]}"
    with _lock:
        all_data = _load_all()
        if user_id not in all_data:
            all_data[user_id] = {
                "user_id": user_id,
                "conversations": [],
                "alert_history": [],
                "homeworks": [],
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat()
            }
        
        if "homeworks" not in all_data[user_id]:
            all_data[user_id]["homeworks"] = []
            
        hw_record = {
            "id": hw_id,
            "user_id": user_id,
            "content": content,
            "grading_result": grading_result,
            "status": "pending",  # pending: 待批改, confirmed: 已批改
            "submitted_at": datetime.now().isoformat(),
            "tutor_feedback": None,
            "offline_memory": None
        }
        all_data[user_id]["homeworks"].append(hw_record)
        all_data[user_id]["last_active"] = datetime.now().isoformat()
        _save_all(all_data)
        
    return hw_id


def get_pending_homeworks() -> list:
    """获取所有待导师批改的作业"""
    with _lock:
        all_data = _load_all()
        
    pending = []
    for user_id, mem in all_data.items():
        for hw in mem.get("homeworks", []):
            if hw.get("status") == "pending":
                pending.append(hw)
                
    # 按照提交时间倒序
    pending.sort(key=lambda x: x.get("submitted_at", ""), reverse=True)
    return pending


def get_confirmed_homeworks() -> list:
    """获取所有已批改的作业历史"""
    with _lock:
        all_data = _load_all()
        
    confirmed = []
    for user_id, mem in all_data.items():
        for hw in mem.get("homeworks", []):
            if hw.get("status") == "confirmed":
                confirmed.append(hw)
                
    # 按照批改时间倒序
    confirmed.sort(key=lambda x: x.get("confirmed_at", ""), reverse=True)
    return confirmed


def confirm_homework(user_id: str, hw_id: str, final_tags: list, draft_feedback: str, offline_memory: str) -> dict:
    """导师确认批改作业"""
    with _lock:
        all_data = _load_all()
        if user_id in all_data:
            for hw in all_data[user_id].get("homeworks", []):
                if hw.get("id") == hw_id:
                    hw["status"] = "confirmed"
                    hw["grading_result"]["tags"] = final_tags
                    hw["grading_result"]["draft_feedback"] = draft_feedback
                    hw["offline_memory"] = offline_memory
                    hw["confirmed_at"] = datetime.now().isoformat()
                    _save_all(all_data)
                    return hw
    raise ValueError(f"Homework {hw_id} not found for user {user_id}")
