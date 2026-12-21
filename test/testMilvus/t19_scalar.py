"""
t19：标量检索（手敲练习，内容自己填）

目标
    不走向量，直接按字段过滤把数据捞出来 —— 这是以后「只在某个设备手册里搜」的实现方式。

运行
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/t19_scalar.py

两个练法（都敲一遍）
    1. 按原文模糊查：filter='text like "%某关键词%"'
    2. 按 metadata 精确/模糊查：filter='metadata["source"] like "%xxx%"'

完成判据
    1. 两种 filter 都能查到数据，且能说出「为什么这种查法不需要向量」
    2. 你能造出一个查不到的例子（比如 like 一个原文里根本没有的词），确认它是返回空列表而不是报错

容易踩的坑
    - like 的 % 通配符写在字符串里，f-string 拼的时候注意引号嵌套
    - metadata 是 JSON 字段，语法是 metadata["key"]，中括号加双引号
    - 标量过滤常常和向量检索组合用（先 filter 缩小范围，再向量排序）
    - 老师的样例用的是 metadata["source"] like "%sample%"（因为数据来自 sample.docx），
      你插的是 chunks.json 里没有 source 字段，要换成你实际写进 metadata 的键
"""
