from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

webApp = FastAPI()

# cors
webApp.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],#允许哪些来源的网页访问当前前后端资源
    allow_credentials=True,#表示是否允许跨域请求携带凭证
    allow_methods=["*"],#表示允许哪些 HTTP 请求方法
    allow_headers=["*"],#表示允许前端请求时携带哪些 HTTP 请求头
)

@webApp.get("/api/data")#创建一个处理 HTTP GET 请求的接口
def get_data():
    print("backend...")
    return {"data":"hello web app ..."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(webApp, host="127.0.0.1", port=8002)
