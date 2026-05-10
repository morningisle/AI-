# =============================================================================
# main.py — FastAPI 后端主服务
# 天府艺境·苏格拉底人文研学双师AI系统
# 运行方式：uvicorn main:app --host 127.0.0.1 --port 8000
# =============================================================================

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import SERVER_HOST, SERVER_PORT, TUTOR_EXAMPLES_FILE
from retrieval import initialize_retrieval
from agent import (
    process_student_message,
    tutor_takeover,
    get_pending_alerts,
    get_alert_conversation,
    generate_study_summary,
    process_homework_submission
)
from memory import (
    list_all_user_ids, get_user_memory,
    get_pending_homeworks, confirm_homework
)

# =============================================================================
# FastAPI 初始化
# =============================================================================

app = FastAPI(
    title="天府艺境·苏格拉底人文研学双师AI系统",
    description="苏格拉底式启发引导 + 双师协同预警 + 真人-AI学习闭环",
    version="1.0.0"
)

# 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载前端静态文件
FRONTEND_DIR = Path(__file__).parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

ASSETS_DIR = Path(__file__).parent / "assets"
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


# =============================================================================
# 请求/响应模型
# =============================================================================

class StudentChatRequest(BaseModel):
    user_id: str
    message: str


class TutorTakeoverRequest(BaseModel):
    user_id: str
    message: str
    alert_id: Optional[str] = None


class AddTutorExampleRequest(BaseModel):
    scenario: str
    student_input: str
    tutor_response: str
    tags: list = []


class HomeworkSubmitRequest(BaseModel):
    user_id: str
    content: str


class HomeworkConfirmRequest(BaseModel):
    user_id: str
    final_tags: list = []
    draft_feedback: str
    offline_memory: str
    hook: str = ""


# =============================================================================
# C 端 API — 学生对话接口
# =============================================================================

@app.post("/api/student/chat")
async def student_chat(req: StudentChatRequest):
    """
    C 端学生对话接口
    请求经过双师协同调度Agent处理，返回启发式引导回复
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        result = await process_student_message(req.user_id, req.message.strip())
        return {
            "success": True,
            "reply": result["reply"],
            "route": result["route"],
            "emotion": result["emotion"],
            "alert_triggered": result["alert_triggered"],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理请求失败: {str(e)}")


@app.get("/api/student/history/{user_id}")
async def get_student_history(user_id: str):
    """获取学生对话历史"""
    try:
        mem = get_user_memory(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "conversations": mem.get("conversations", []),
            "total": len(mem.get("conversations", []))
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/student/summary/{user_id}")
async def get_study_summary(user_id: str):
    """生成研学成果小结（可拓展业务Skill）"""
    try:
        summary = await generate_study_summary(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "summary": summary,
            "generated_at": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成小结失败: {str(e)}")


@app.post("/api/student/homework")
async def submit_homework(req: HomeworkSubmitRequest):
    """C端提交研学作业"""
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="作业内容不能为空")
    try:
        result = await process_homework_submission(req.user_id, req.content.strip())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# B 端 API — 导师工作台接口
# =============================================================================

@app.get("/api/tutor/alerts")
async def get_alerts():
    """
    B 端导师工作台 — 实时预警看板
    前端每5秒轮询一次，获取最新预警列表
    """
    try:
        alerts = await get_pending_alerts()
        return {
            "success": True,
            "alerts": alerts,
            "total": len(alerts),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tutor/conversation/{user_id}")
async def get_tutor_conversation(user_id: str):
    """B 端查看指定学生的完整对话记录"""
    try:
        result = await get_alert_conversation(user_id)
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tutor/takeover")
async def tutor_send_message(req: TutorTakeoverRequest):
    """
    B 端导师人工接管
    导师发送的内容直接写入 C 端对话记忆
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        result = await tutor_takeover(req.user_id, req.message.strip(), req.alert_id)
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tutor/users")
async def get_all_users():
    """获取所有用户列表（B端工作台用）"""
    try:
        user_ids = list_all_user_ids()
        return {"success": True, "users": user_ids}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tutor/add_example")
async def add_tutor_example(req: AddTutorExampleRequest):
    """
    B 端一键入库 — 导师优质引导话术存入范例库
    形成真人-AI学习闭环，优化 Skill1 的 Prompt
    """
    try:
        examples_data = {"tutor_examples": [], "last_updated": "", "total_count": 0}
        if TUTOR_EXAMPLES_FILE.exists():
            with open(TUTOR_EXAMPLES_FILE, "r", encoding="utf-8") as f:
                examples_data = json.load(f)

        new_example = {
            "id": f"ex_{str(uuid.uuid4())[:6]}",
            "scenario": req.scenario,
            "student_input": req.student_input,
            "tutor_response": req.tutor_response,
            "tags": req.tags,
            "added_by": "导师入库",
            "added_at": datetime.now().isoformat()
        }

        examples_data["tutor_examples"].append(new_example)
        examples_data["last_updated"] = datetime.now().isoformat()
        examples_data["total_count"] = len(examples_data["tutor_examples"])

        with open(TUTOR_EXAMPLES_FILE, "w", encoding="utf-8") as f:
            json.dump(examples_data, f, ensure_ascii=False, indent=2)

        return {
            "success": True,
            "message": "引导话术已成功入库，将用于优化AI伴学效果",
            "example_id": new_example["id"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tutor/examples")
async def get_tutor_examples():
    """获取导师引导范例库"""
    try:
        if not TUTOR_EXAMPLES_FILE.exists():
            return {"success": True, "examples": [], "total": 0}
        with open(TUTOR_EXAMPLES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"success": True, "examples": data.get("tutor_examples", []), "total": data.get("total_count", 0)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tutor/homeworks/pending")
async def get_pending_homeworks_api():
    """B端获取待批改的作业列表"""
    try:
        from memory import get_pending_homeworks
        hws = get_pending_homeworks()
        return {"success": True, "homeworks": hws}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/tutor/homeworks/history")
async def get_confirmed_homeworks_api():
    """B端获取已批改的作业历史列表"""
    try:
        from memory import get_confirmed_homeworks
        hws = get_confirmed_homeworks()
        return {"success": True, "homeworks": hws}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tutor/homework/{hw_id}/confirm")
async def confirm_homework_api(hw_id: str, req: HomeworkConfirmRequest):
    """B端导师确认批改并追加线下记忆"""
    try:
        from memory import confirm_homework, append_message
        hw = confirm_homework(
            req.user_id, 
            hw_id, 
            req.final_tags, 
            req.draft_feedback, 
            req.offline_memory
        )
        
        # 将生成的研报推送到学生的对话记录中
        import json
        report_data = {
            "type": "poster",
            "tags": req.final_tags,
            "feedback": req.draft_feedback,
            "memory": req.offline_memory,
            "hook": req.hook
        }
        report_msg = f"__REPORT_DATA__:{json.dumps(report_data, ensure_ascii=False)}"
        
        # 用 tutor 角色写入，前端会显示不同的气泡样式
        append_message(req.user_id, "tutor", report_msg)
        
        return {"success": True, "message": "作业批改完成", "homework": hw}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# 前端页面路由
# =============================================================================

@app.get("/")
async def serve_student_page():
    """C 端学生对话页面"""
    page = FRONTEND_DIR / "student.html"
    if page.exists():
        return FileResponse(str(page))
    return JSONResponse({"message": "请确保 frontend/student.html 存在"})


@app.get("/tutor")
async def serve_tutor_page():
    """B 端导师工作台页面"""
    page = FRONTEND_DIR / "tutor.html"
    if page.exists():
        return FileResponse(str(page))
    return JSONResponse({"message": "请确保 frontend/tutor.html 存在"})


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "ok",
        "service": "天府艺境双师AI系统",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }


# =============================================================================
# 启动事件
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """服务启动时初始化检索模块"""
    import asyncio
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, initialize_retrieval)
    print("=" * 60)
    print("  天府艺境·苏格拉底人文研学双师AI系统 已启动")
    print(f"  C端学生页面: http://{SERVER_HOST}:{SERVER_PORT}/")
    print(f"  B端导师工作台: http://{SERVER_HOST}:{SERVER_PORT}/tutor")
    print(f"  API文档: http://{SERVER_HOST}:{SERVER_PORT}/docs")
    print("=" * 60)


# =============================================================================
# 直接运行入口
# =============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        reload=False,
        log_level="info"
    )
