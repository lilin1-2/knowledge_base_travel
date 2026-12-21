"""
async def a():
    print("a...")
    return 2

def b():
    print("b...")
    return 1

b = b()
print(b)
print(type(b))

a  = a()
print(a)
print(type(a))
"""

import asyncio

async def hello():
    print("你好")

asyncio.run(hello())

print("******************************************************")

async def get_data():
    print("开始获取数据")
    return "数据获取成功"

async def main():
    result = await get_data()
    print(result)

asyncio.run(main())

print("******************************************************")
print("异步执行")
async def task1():
    print("任务1：开始")
    await asyncio.sleep(2)
    print("任务1：结束")

async def task2():
    print("任务2：开始")
    await asyncio.sleep(1)
    print("任务2：结束")

async def main():
    await task1()
    await task2()

asyncio.run(main())

print("********************************************************")
print("同步执行")


async def task3():
    print("任务3：开始")
    await asyncio.sleep(2)
    print("任务3：结束")


async def task4():
    print("任务4：开始")
    await asyncio.sleep(1)
    print("任务4：结束")


async def main():
    await asyncio.gather(
        task3(),
        task4(),
    )

asyncio.run(main())

































