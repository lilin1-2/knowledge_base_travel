import asyncio
import time

from fastapi import FastAPI, BackgroundTasks

app = FastAPI()


# 邮件
# def write_email(email: str, content: str):
#     while True:
#         time.sleep(1)
#         print(f"正在给朋友{email}发邮件:{content}...")
async def write_email(email: str, content: str):
    while True:
        await asyncio.sleep(1)
        print(f"正在给朋友{email}发邮件:{content}...")


@app.get("/send/{email}")
async def send_email(email: str, bg_tasks: BackgroundTasks):
    print(f"开始调用接口...")
    asyncio.create_task(write_email(email,"新年快乐..."))
    # bg_tasks.add_task(write_email, email, "新年快乐...")
    # time.sleep(5)
    await asyncio.sleep(5)
    print(f"返回结果给用户:您的邮件正在发送中...")
    return {"message": "接口调用成功"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
