from fastapi import FastAPI
from pydantic import BaseModel
from starlette.responses import RedirectResponse, FileResponse

webApp = FastAPI()


# 对象
class Item(BaseModel):
    name: str
    price: float
    is_offer: bool = False


# 上传下载
@webApp.get("/download/excel")
async def download_excel():
    print("开始下载excel文件...")
    excel_path = "f:/尚硅谷攻略.xlsx"
    return FileResponse(
        path = excel_path,
        filename="攻略.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

# 重定向
@webApp.get("/pay/{money}")
async def payMoney(money: float):
    print(f"用户已经支付金额:{money}...")
    return RedirectResponse(url="/action", status_code=307)


@webApp.get("/action")
async def action():
    print("重定向跳入action活动页面...")
    return "这是一个活动页面..."


# post对象
@webApp.post("/items")
def create_item(item: Item):
    print(f"Item is post 复杂参数：{item}")
    return item


# rest
@webApp.get("/item/{item_id}")
def item(item_id: int, a: str, b: str):
    print(f"rest风格路径传参：{item_id} :{a}:{b}...")
    return {"data": f"hello item_id {item_id}:{a}:{b} ..."}


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(webApp, host="0.0.0.0", port=8002)
